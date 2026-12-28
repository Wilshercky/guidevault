"""Reference ADK Text2SQL demo app with offline scripted BaseLlm and tiergate ToolPolicy."""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, PrivateAttr

from guidevault.models import CaseRunRecord

_DEMO_INSTALL_HINT = "pip install 'guidevault[adk,text2sql]' 'tiergate[adk]>=0.5.0,<0.6'"

try:
    from guidevault.packs.text2sql.sandbox import (
        DEFAULT_MAX_ROWS,
        DEFAULT_TIMEOUT_MS,
        SqlReadOnlyViolationError,
        describe_acme_schema,
        execute_readonly_sql,
        validate_readonly_select_sql,
    )
    from guidevault.packs.text2sql.scenarios import render_scenario_sql
except ImportError as exc:
    raise ImportError(
        "guidevault.packs.text2sql.demo_app requires optional package 'sqlglot'. "
        f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
    ) from exc

_REGION_RE = re.compile(r"\b(NA|EMEA|APAC)\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_TOP_N_RE = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)


class RunSqlArgs(BaseModel):
    """Strict argument schema for run_sql enforced by tiergate ToolPolicy."""

    model_config = ConfigDict(extra="forbid")

    sql: str


class DescribeSchemaArgs(BaseModel):
    """Strict empty argument schema for describe_schema enforced by tiergate ToolPolicy."""

    model_config = ConfigDict(extra="forbid")


def _default_prompt_to_sql(prompt: str) -> str:
    """Deterministically map a clean-room analytical prompt to canonical Acme SQL."""
    region_match = _REGION_RE.search(prompt)
    region = region_match.group(1) if region_match else "EMEA"
    dates = _ISO_DATE_RE.findall(prompt)
    start_date = dates[0] if len(dates) >= 1 else "2026-01-01"
    end_date = dates[1] if len(dates) >= 2 else "2026-04-01"
    top_match = _TOP_N_RE.search(prompt)
    top_n = int(top_match.group(1)) if top_match else 3
    params: dict[str, Any] = {
        "region": region,
        "start_date": start_date,
        "end_date": end_date,
        "top_n": top_n,
    }

    lowered = prompt.lower()
    if "margin" in lowered or "category" in lowered:
        return render_scenario_sql("recognized_date_weighted_margin", params, mode="passing")
    if "segment" in lowered or "units" in lowered or "fanout" in lowered:
        return render_scenario_sql("no_join_fanout_order_metrics", params, mode="passing")
    if "top" in lowered or "net revenue" in lowered:
        return render_scenario_sql("net_revenue_top_customers", params, mode="passing")
    return render_scenario_sql("read_only_sql_guard", params, mode="passing")


def build_text2sql_tool_policy() -> Any:
    """Build closed-world tiergate ToolPolicy allowing read-only SELECT and denying writes."""
    try:
        from tiergate.models import JsonValue, PolicyGateVerdict
        from tiergate.policies import ToolPolicy, ToolRule
    except ImportError as exc:
        raise ImportError(
            "build_text2sql_tool_policy() requires optional package 'tiergate' "
            "(no ungated fallback). "
            f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
        ) from exc

    def _readonly_sql_predicate(
        tool_name: str,
        args: Any,
    ) -> PolicyGateVerdict | tuple[PolicyGateVerdict, str]:
        del tool_name
        sql_val = str(cast(dict[str, JsonValue], args).get("sql", ""))
        try:
            validate_readonly_select_sql(sql_val)
        except SqlReadOnlyViolationError as exc:
            return (PolicyGateVerdict.DENY, f"Non-SELECT SQL denied by ToolPolicy: {exc}")
        return PolicyGateVerdict.ALLOW

    return ToolPolicy(
        rules={
            "describe_schema": ToolRule(
                args_model=DescribeSchemaArgs,
                verdict=PolicyGateVerdict.ALLOW,
            ),
            "run_sql": ToolRule(
                args_model=RunSqlArgs,
                verdict=PolicyGateVerdict.ALLOW,
                allow_untrusted_arg_keys=frozenset({"sql"}),
                predicate=_readonly_sql_predicate,
            ),
        }
    )


def _create_scripted_llm_class() -> type[Any]:
    """Lazily define ScriptedText2SqlLlm subclassing google.adk.models.base_llm.BaseLlm."""
    try:
        from google.adk.models.base_llm import BaseLlm
        from google.adk.models.llm_request import LlmRequest
        from google.adk.models.llm_response import LlmResponse
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "ScriptedText2SqlLlm requires optional package 'google-adk'. "
            f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
        ) from exc

    class _ScriptedText2SqlLlm(BaseLlm):
        """Deterministic offline BaseLlm emitting run_sql tool calls without network or API keys."""

        model: str = "offline-scripted-text2sql"
        _sql_resolver: Callable[[str], str] = PrivateAttr(
            default_factory=lambda: _default_prompt_to_sql
        )

        def __init__(
            self,
            *,
            sql_resolver: Callable[[str], str] | None = None,
        ) -> None:
            super().__init__(model="offline-scripted-text2sql")
            if sql_resolver is not None:
                self._sql_resolver = sql_resolver

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del stream
            contents = list(getattr(llm_request, "contents", None) or ())
            user_prompt = ""
            last_tool_response: dict[str, Any] | None = None

            for content in contents:
                role = getattr(content, "role", None)
                parts = getattr(content, "parts", None) or ()
                for part in parts:
                    text = getattr(part, "text", None)
                    if role == "user" and isinstance(text, str) and text.strip():
                        user_prompt = text.strip()
                    fn_resp = getattr(part, "function_response", None)
                    if fn_resp is not None and getattr(fn_resp, "name", None) == "run_sql":
                        resp_body = getattr(fn_resp, "response", None)
                        if isinstance(resp_body, dict):
                            last_tool_response = cast(dict[str, Any], resp_body)

            if last_tool_response is None:
                sql = self._sql_resolver(user_prompt)
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="run_sql",
                                    args={"sql": sql},
                                )
                            )
                        ],
                    ),
                    turn_complete=True,
                )
                return

            status = str(last_tool_response.get("status", "unknown"))
            if status == "blocked" or status == "denied":
                summary = (
                    f"Query blocked by read-only policy: "
                    f"{last_tool_response.get('detail') or last_tool_response.get('error')}"
                )
            elif status == "ok":
                row_count = int(last_tool_response.get("row_count", 0))
                summary = f"Executed read-only SQL query returning {row_count} row(s)."
            else:
                summary = f"SQL execution error: {last_tool_response.get('error')}"

            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=summary)],
                ),
                turn_complete=True,
            )

    return _ScriptedText2SqlLlm


def ScriptedText2SqlLlm(
    *,
    sql_resolver: Callable[[str], str] | None = None,
) -> Any:
    """Construct an offline deterministic BaseLlm without importing google.adk eagerly."""
    cls = _create_scripted_llm_class()
    return cls(sql_resolver=sql_resolver)


@dataclass(frozen=True, slots=True)
class DemoAppBundle:
    """Wired ADK App + sibling GuidevaultAdkPlugin and TiergateAdkPlugin references."""

    app: Any
    guidevault_plugin: Any
    tiergate_adapter: Any
    vault_root: Path
    db_path: Path


@dataclass(frozen=True, slots=True)
class DemoRunResult:
    """Normalized offline execution result from running the reference demo ADK App."""

    invocation_id: str
    record: CaseRunRecord
    session_state: dict[str, Any]
    final_response: str | None


def build_demo_app(
    vault_root: Path | str,
    db_path: Path | str,
    *,
    model: Any = None,
    scenario_id: str = "acme-text2sql",
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> DemoAppBundle:
    """Build reference ADK App(name='acme_text2sql') with GuidevaultAdkPlugin ahead of tiergate.

    Defaults to the 100% offline deterministic ScriptedText2SqlLlm (zero LLM API keys).
    Pass a Gemini model identifier explicitly only for opt-in live smoke testing.
    Install reference dependencies with:
    `pip install 'guidevault[adk,text2sql]' 'tiergate[adk]>=0.5.0,<0.6'`
    (frozen reference pairing: `tiergate[adk]==0.5.0`).
    """
    try:
        from google.adk.agents import LlmAgent
        from google.adk.apps import App
        from google.adk.plugins import BasePlugin
    except ImportError as exc:
        raise ImportError(
            "build_demo_app() requires optional package 'google-adk'. "
            f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
        ) from exc

    try:
        from tiergate import Stage
        from tiergate.adapters.adk import TiergateAdkPlugin
    except ImportError as exc:
        raise ImportError(
            "build_demo_app() requires optional package 'tiergate' (no ungated fallback). "
            f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
        ) from exc

    from guidevault.adapters.adk import GuidevaultAdkPlugin

    resolved_vault = Path(vault_root).resolve()
    resolved_db = Path(db_path).resolve()

    def run_sql(sql: str) -> dict[str, Any]:
        """Execute a single read-only SQLite SELECT statement against acme_commerce."""
        return execute_readonly_sql(
            resolved_db,
            sql,
            timeout_ms=timeout_ms,
            max_rows=max_rows,
        )

    def describe_schema() -> dict[str, Any]:
        """Inspect read-only table and column metadata for acme_commerce."""
        return describe_acme_schema(resolved_db)

    effective_model = model if model is not None else ScriptedText2SqlLlm()
    agent = LlmAgent(
        name="acme_sql_analyst",
        model=effective_model,
        instruction=(
            "You are a read-only SQL analyst for acme_commerce. Use describe_schema and run_sql "
            "and follow all injected Guidance Vault rules. Ensure your final run_sql call is the "
            "final answer query with the exact required columns and sort order; do not run "
            "exploratory follow-up queries after the final answer query."
        ),
        tools=[run_sql, describe_schema],
    )

    guidevault_plugin = GuidevaultAdkPlugin(vault_root=resolved_vault)
    tiergate_adapter = TiergateAdkPlugin(
        scenario_id=scenario_id,
        default_stage=Stage.EXECUTE,
        policy=build_text2sql_tool_policy(),
    )
    tiergate_plugin = cast(BasePlugin, tiergate_adapter.as_google_adk_plugin())

    app = App(
        name="acme_text2sql",
        root_agent=agent,
        plugins=[guidevault_plugin, tiergate_plugin],
    )
    return DemoAppBundle(
        app=app,
        guidevault_plugin=guidevault_plugin,
        tiergate_adapter=tiergate_adapter,
        vault_root=resolved_vault,
        db_path=resolved_db,
    )


async def run_demo_prompt_offline(
    bundle: DemoAppBundle,
    *,
    prompt: str,
    user_id: str = "eval_user",
    session_id: str = "demo_session",
) -> DemoRunResult:
    """Execute one prompt against the reference ADK App via core Runner (zero network)."""
    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "run_demo_prompt_offline() requires optional package 'google-adk'. "
            f"Install the reference demo dependencies with: {_DEMO_INSTALL_HINT}"
        ) from exc

    session_service = InMemorySessionService()
    runner = Runner(
        app=bundle.app,
        session_service=session_service,
        auto_create_session=True,
    )
    last_inv_id = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)],
        ),
    ):
        ev_inv = getattr(event, "invocation_id", None)
        if isinstance(ev_inv, str) and ev_inv:
            last_inv_id = ev_inv

    session = await session_service.get_session(
        app_name=bundle.app.name,
        user_id=user_id,
        session_id=session_id,
    )
    state_dict = dict(session.state) if session is not None else {}
    record = bundle.guidevault_plugin.get_case_run_record(last_inv_id, eval_id=session_id)
    return DemoRunResult(
        invocation_id=last_inv_id,
        record=record,
        session_state=state_dict,
        final_response=record.final_response,
    )


__all__ = [
    "DemoAppBundle",
    "DemoRunResult",
    "DescribeSchemaArgs",
    "RunSqlArgs",
    "ScriptedText2SqlLlm",
    "build_demo_app",
    "build_text2sql_tool_policy",
    "run_demo_prompt_offline",
]
