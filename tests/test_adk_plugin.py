"""Offline ADK integration tests for GuidevaultAdkPlugin ahead of tiergate."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

import pytest

from tests._optional_deps import has_google_adk, has_tiergate

if not (has_google_adk() and has_tiergate()):
    pytest.skip(
        "requires optional extra guidevault[adk] and dev companion tiergate",
        allow_module_level=True,
    )

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import PrivateAttr
from tiergate import Stage
from tiergate.adapters.adk import TiergateAdkPlugin
from tiergate.policies import ToolPolicy

from guidevault.adk_plugin import GuidevaultAdkPlugin
from guidevault.errors import TamperOrUnapprovedError
from guidevault.models import ApprovalAction
from guidevault.retriever import GUIDANCE_BLOCK_END, GUIDANCE_BLOCK_START
from guidevault.vault import append_approval, init_vault, load_guidance_cards


def _empty_requests() -> list[LlmRequest]:
    return []


class _OfflineFakeLlm(BaseLlm):
    """Deterministic offline BaseLlm recording received LlmRequests without network."""

    model: str = "offline-fake-model"
    _seen_requests: list[LlmRequest] = PrivateAttr(default_factory=_empty_requests)
    _response_text: str = PrivateAttr(default="OK")
    _delay_seconds: float = PrivateAttr(default=0.0)

    def __init__(
        self,
        *,
        response_text: str = "OK",
        delay_seconds: float = 0.0,
    ) -> None:
        super().__init__(model="offline-fake-model")
        self._response_text = response_text
        self._delay_seconds = delay_seconds

    @property
    def seen_requests(self) -> list[LlmRequest]:
        return self._seen_requests

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        self._seen_requests.append(llm_request)
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=self._response_text)],
            ),
            turn_complete=True,
        )


class _DownstreamSpyPlugin(BasePlugin):
    """Downstream sibling plugin verifying GuidevaultAdkPlugin returns None and propagates."""

    def __init__(self) -> None:
        super().__init__(name="downstream_spy")
        self.seen_system_instructions: list[str] = []

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        del callback_context
        config: Any = getattr(llm_request, "config", None)
        sys_inst_raw: Any = (
            getattr(config, "system_instruction", None) if config is not None else None
        )
        sys_inst = str(sys_inst_raw) if sys_inst_raw is not None else ""
        self.seen_system_instructions.append(sys_inst)
        return None


def _setup_approved_vault(tmp_path: Path) -> tuple[Path, Path]:
    vault = init_vault(tmp_path / "vault")
    card_path = vault / "guidance" / "net_revenue.md"
    card_path.write_text(
        "---\n"
        "id: card_net_revenue\n"
        "title: Exclude refunds from net revenue\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "  - refunds\n"
        "status: active\n"
        "priority: policy\n"
        "---\n"
        "Always exclude refunded orders when computing net revenue.\n",
        encoding="utf-8",
    )
    card = load_guidance_cards(vault)[0]
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_reviewer",
        action=ApprovalAction.APPROVE,
        note="approved",
    )
    return vault, card_path


async def test_adk_app_sibling_plugins_inject_guidance_and_keep_session_state_empty(
    tmp_path: Path,
) -> None:
    vault, _ = _setup_approved_vault(tmp_path)
    fake_llm = _OfflineFakeLlm(response_text="Computed net revenue excluding refunds.")
    agent_callback_called = False

    def _agent_before_model(
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        nonlocal agent_callback_called
        del callback_context, llm_request
        agent_callback_called = True
        return None

    agent = LlmAgent(
        name="analytics_agent",
        model=fake_llm,
        instruction="Answer commerce analytics questions.",
        before_model_callback=_agent_before_model,
    )
    guidevault_plugin = GuidevaultAdkPlugin(vault_root=vault)
    spy_plugin = _DownstreamSpyPlugin()
    tiergate_adapter = TiergateAdkPlugin(
        scenario_id="guidevault-m1-test",
        default_stage=Stage.EXECUTE,
        policy=ToolPolicy(rules={}),
    )
    tiergate_plugin = cast(BasePlugin, tiergate_adapter.as_google_adk_plugin())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        app = App(
            name="guidevault_demo_app",
            root_agent=agent,
            plugins=[guidevault_plugin, spy_plugin, tiergate_plugin],
        )
        session_service = InMemorySessionService()
        runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert deprecations == []

    events = [
        ev
        async for ev in runner.run_async(
            user_id="user_1",
            session_id="sess_1",
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="How should we compute net revenue?")],
            ),
        )
    ]

    assert len(events) >= 1
    assert agent_callback_called is True
    assert len(fake_llm.seen_requests) == 1

    # Downstream sibling plugin AND LLM both received the injected [GUIDEVAULT_GUIDANCE] block.
    assert len(spy_plugin.seen_system_instructions) == 1
    injected = spy_plugin.seen_system_instructions[0]
    assert GUIDANCE_BLOCK_START in injected
    assert GUIDANCE_BLOCK_END in injected
    assert "card_net_revenue" in injected
    assert "Always exclude refunded orders" in injected

    # Verify zero session.state mutation
    session = await session_service.get_session(
        app_name="guidevault_demo_app",
        user_id="user_1",
        session_id="sess_1",
    )
    assert session is not None
    assert session.state == {}

    # Trace buffered under invocation_id and downstream tiergate completed run summary
    assert tiergate_adapter.last_summary is not None
    assert len(tiergate_adapter.last_summary.trace.stages) == 1
    invocation_ids = guidevault_plugin.list_invocation_ids()
    assert len(invocation_ids) == 1
    inv_id = invocation_ids[0]
    trace_events = guidevault_plugin.get_trace_events(inv_id)
    assert len(trace_events) >= 1
    injected_refs = guidevault_plugin.get_injected_cards(inv_id)
    assert [ref.card_id for ref in injected_refs] == ["card_net_revenue"]

    case_record = guidevault_plugin.get_case_run_record(inv_id, eval_id="eval_m1")
    assert case_record.eval_id == "eval_m1"
    assert case_record.invocation_id == inv_id
    assert case_record.session_state_mutated is False
    assert case_record.final_response == "Computed net revenue excluding refunds."
    assert len(guidevault_plugin.pop_trace(inv_id)) >= 1
    assert guidevault_plugin.get_trace_events(inv_id) == ()


async def test_adk_plugin_fails_closed_before_model_on_tampered_active_card(
    tmp_path: Path,
) -> None:
    vault, card_path = _setup_approved_vault(tmp_path)
    # Tamper with active card on disk after approval
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nUnapproved tampered instruction.\n",
        encoding="utf-8",
    )

    fake_llm = _OfflineFakeLlm(response_text="Should never run")
    agent = LlmAgent(name="analytics_agent", model=fake_llm, instruction="Base.")
    guidevault_plugin = GuidevaultAdkPlugin(vault_root=vault)
    app = App(name="tamper_test_app", root_agent=agent, plugins=[guidevault_plugin])
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    with pytest.raises((TamperOrUnapprovedError, RuntimeError)) as exc_info:
        async for _ in runner.run_async(
            user_id="user_1",
            session_id="sess_tamper",
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="Compute net revenue")],
            ),
        ):
            pass

    assert "TAMPER_OR_UNAPPROVED" in str(exc_info.value)
    # Model was NEVER called!
    assert fake_llm.seen_requests == []


async def test_adk_plugin_concurrent_traces_isolated_and_secrets_redacted(
    tmp_path: Path,
) -> None:
    vault, _ = _setup_approved_vault(tmp_path)
    fake_secret = "AI" + "za" + ("B" * 35)
    fake_llm = _OfflineFakeLlm(
        response_text=f"Answer mentioning secret {fake_secret} safely redacted.",
        delay_seconds=0.02,
    )
    agent = LlmAgent(name="analytics_agent", model=fake_llm, instruction="Base.")
    guidevault_plugin = GuidevaultAdkPlugin(vault_root=vault)
    app = App(name="concurrent_app", root_agent=agent, plugins=[guidevault_plugin])
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    async def _run_one(session_id: str, prompt: str) -> str:
        inv_id = ""
        async for ev in runner.run_async(
            user_id="user_concurrent",
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=prompt)]),
        ):
            inv_id = ev.invocation_id
        return inv_id

    inv_a, inv_b = await asyncio.gather(
        _run_one("sess_a", "Compute net revenue for region EMEA"),
        _run_one("sess_b", "Compute net revenue for region APAC"),
    )
    assert inv_a != inv_b

    trace_a = guidevault_plugin.get_trace_events(inv_a)
    trace_b = guidevault_plugin.get_trace_events(inv_b)
    assert len(trace_a) >= 1
    assert len(trace_b) >= 1
    assert all(ev.invocation_id == inv_a for ev in trace_a)
    assert all(ev.invocation_id == inv_b for ev in trace_b)

    # Secrets must be redacted in buffered trace records
    all_texts = [text for ev in (*trace_a, *trace_b) for text in ev.text_parts]
    assert any("[REDACTED]" in text for text in all_texts)
    assert all(fake_secret not in text for text in all_texts)

    # Zero session.state mutation for both sessions
    for sess_id in ("sess_a", "sess_b"):
        sess = await session_service.get_session(
            app_name="concurrent_app",
            user_id="user_concurrent",
            session_id=sess_id,
        )
        assert sess is not None
        assert sess.state == {}


def test_adk_plugin_direct_callback_redacts_dict_secrets(tmp_path: Path) -> None:
    vault, _ = _setup_approved_vault(tmp_path)
    plugin = GuidevaultAdkPlugin(vault_root=vault)
    fake_sk = "sk" + "-" + ("Z" * 24)
    sample: dict[str, Any] = {
        "api_key": "super_secret_val",
        "nested": {"note": f"bearer {fake_sk}", "ok": 42},
    }
    redacted = plugin.sanitize_value(sample)
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"]["ok"] == 42
    assert fake_sk not in str(redacted["nested"]["note"])


async def test_adk_plugin_respects_applies_to_and_fails_closed_on_revoked_card(
    tmp_path: Path,
) -> None:
    vault, _ = _setup_approved_vault(tmp_path)
    other_card = vault / "guidance" / "other_agent.md"
    other_card.write_text(
        "---\n"
        "id: card_support_only\n"
        "title: Support revenue note\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "status: active\n"
        'applies_to: "support_agent"\n'
        "priority: policy\n"
        "---\n"
        "Only for support_agent.\n",
        encoding="utf-8",
    )
    support = next(c for c in load_guidance_cards(vault) if c.id == "card_support_only")
    append_approval(
        vault,
        card_id=support.id,
        spec_hash=support.spec_hash,
        approved_by="sme_reviewer",
        action=ApprovalAction.APPROVE,
        note="approved",
    )

    fake_llm = _OfflineFakeLlm(response_text="Done")
    agent = LlmAgent(name="analytics_agent", model=fake_llm, instruction="Base.")
    plugin = GuidevaultAdkPlugin(vault_root=vault)
    app = App(name="applies_to_app", root_agent=agent, plugins=[plugin])
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    async for _ in runner.run_async(
        user_id="u1",
        session_id="s1",
        new_message=types.Content(role="user", parts=[types.Part.from_text(text="revenue")]),
    ):
        pass

    inv_id = plugin.list_invocation_ids()[0]
    assert [ref.card_id for ref in plugin.get_injected_cards(inv_id)] == ["card_net_revenue"]

    # Revoke active card -> fail closed before model runs
    append_approval(
        vault,
        card_id=support.id,
        spec_hash=support.spec_hash,
        approved_by="sme_reviewer",
        action=ApprovalAction.REVOKE,
        note="revoked",
    )
    prior_calls = len(fake_llm.seen_requests)
    with pytest.raises((TamperOrUnapprovedError, RuntimeError)) as exc_info:
        async for _ in runner.run_async(
            user_id="u1",
            session_id="s2",
            new_message=types.Content(role="user", parts=[types.Part.from_text(text="revenue")]),
        ):
            pass
    assert "TAMPER_OR_UNAPPROVED" in str(exc_info.value)
    assert len(fake_llm.seen_requests) == prior_calls


async def test_b3_bounded_fifo_trace_retention_close_and_mutation_isolation(
    tmp_path: Path,
) -> None:
    from google.adk.events import Event

    vault, _ = _setup_approved_vault(tmp_path)
    plugin = GuidevaultAdkPlugin(
        vault_root=vault,
        max_invocations=2,
        max_events_per_invocation=2,
    )

    class _DummyCtx:
        def __init__(self, invocation_id: str) -> None:
            self.invocation_id = invocation_id

    def _make_tool_event(inv_id: str, event_id: str, tag: str) -> Event:
        return Event(
            invocation_id=inv_id,
            id=event_id,
            author="analytics_agent",
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="run_query",
                            args={"nested": {"tag": tag}},
                        )
                    )
                ],
            ),
        )

    # Emit 3 events for inv_1 -> FIFO cap of 2 keeps evt_2 and evt_3
    for idx in (1, 2, 3):
        await plugin.on_event_callback(
            invocation_context=cast(Any, _DummyCtx("inv_1")),
            event=_make_tool_event("inv_1", f"evt_{idx}", f"tag_{idx}"),
        )
    inv1_events = plugin.get_trace_events("inv_1")
    assert [ev.event_id for ev in inv1_events] == ["evt_2", "evt_3"]

    # Mutating returned nested tool argument dict MUST NOT mutate stored trace
    inv1_events[0].tool_calls[0]["args"]["nested"]["tag"] = "CORRUPTED"
    refetched = plugin.get_trace_events("inv_1")
    assert refetched[0].tool_calls[0]["args"]["nested"]["tag"] == "tag_2"

    record = plugin.get_case_run_record("inv_1")
    record.tool_calls[0]["args"]["nested"]["tag"] = "CORRUPTED_2"
    assert plugin.get_trace_events("inv_1")[0].tool_calls[0]["args"]["nested"]["tag"] == "tag_2"

    # Emit inv_2 and inv_3 -> max_invocations=2 evicts inv_1 (FIFO)
    await plugin.on_event_callback(
        invocation_context=cast(Any, _DummyCtx("inv_2")),
        event=_make_tool_event("inv_2", "evt_a", "a"),
    )
    await plugin.on_event_callback(
        invocation_context=cast(Any, _DummyCtx("inv_3")),
        event=_make_tool_event("inv_3", "evt_b", "b"),
    )
    assert plugin.list_invocation_ids() == ("inv_2", "inv_3")
    assert plugin.get_trace_events("inv_1") == ()

    # close() clears all retained buffers
    await plugin.close()
    assert plugin.list_invocation_ids() == ()
    assert plugin.get_trace_events("inv_2") == ()
    assert plugin.get_trace_events("inv_3") == ()


def test_n1_guidevault_package_imports_without_google_adk() -> None:
    import subprocess
    import sys

    code = (
        "import importlib.abc, sys\n"
        "class _BlockAdk(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'google.adk' or fullname.startswith('google.adk.'):\n"
        "            raise ModuleNotFoundError('google.adk blocked in test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockAdk())\n"
        "import guidevault\n"
        "assert 'google.adk' not in sys.modules\n"
        "assert guidevault.GuidanceCard is not None\n"
        "assert guidevault.lint_vault is not None\n"
        "assert guidevault.retrieve_guidance is not None\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


async def test_m6_adk_plugin_premarked_prompt_preserves_legacy_v01x_behavior_and_shared_buffer(
    tmp_path: Path,
) -> None:
    from guidevault.runtime import BoundedTraceBuffer

    vault, _ = _setup_approved_vault(tmp_path)
    plugin = GuidevaultAdkPlugin(vault_root=vault)

    # Shared bounded trace buffer from guidevault.runtime
    assert isinstance(getattr(plugin, "_buffer", None), BoundedTraceBuffer)

    # Legacy v0.1.x marker-present behavior on a fresh invocation:
    # skips duplicate instruction appending while continuing to record matching references.
    premarked_instruction = (
        f"Base instruction.\n\n{GUIDANCE_BLOCK_START}\n- preexisting\n{GUIDANCE_BLOCK_END}"
    )
    llm_request = LlmRequest(
        model="offline-fake-model",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part.from_text(text="How should we compute net revenue?")],
            )
        ],
        config=types.GenerateContentConfig(system_instruction=premarked_instruction),
    )

    class _DummyCallbackCtx:
        invocation_id = "inv_adk_premarked_fresh"
        agent_name = "analytics_agent"
        user_content = None

    ret = await plugin.before_model_callback(
        callback_context=cast(Any, _DummyCallbackCtx()),
        llm_request=llm_request,
    )
    assert ret is None
    assert llm_request.config is not None
    sys_inst_raw: Any = getattr(llm_request.config, "system_instruction", None)
    assert str(sys_inst_raw) == premarked_instruction
    assert [ref.card_id for ref in plugin.get_injected_cards("inv_adk_premarked_fresh")] == [
        "card_net_revenue"
    ]


async def test_r1_b6_adk_plugin_key_and_value_redaction_and_zero_pii_lint_violations(
    tmp_path: Path,
) -> None:
    import json
    from types import SimpleNamespace

    from guidevault.lint import lint_vault

    vault, _ = _setup_approved_vault(tmp_path)
    plugin = GuidevaultAdkPlugin(vault_root=vault)
    state_payload: dict[str, Any] = {"a@example.org": 1, "b@example.org": 2}
    part = SimpleNamespace(function_call=SimpleNamespace(name="n", args=state_payload))
    inv_ctx = SimpleNamespace(
        invocation_id="i",
        session=SimpleNamespace(state=state_payload),
    )
    ev = SimpleNamespace(content=SimpleNamespace(parts=[part]))
    await plugin.on_event_callback(invocation_context=cast(Any, inv_ctx), event=cast(Any, ev))

    saved_path = plugin.save_trace("i", audit_events=[state_payload])
    saved_json = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved_json["events"][0]["tool_calls"][0]["args"] == {
        "[REDACTED]": 1,
        "[REDACTED]_2": 2,
    }
    assert saved_json["audit_events"] == [{"[REDACTED]": 1, "[REDACTED]_2": 2}]
    assert saved_json["session_state_keys"] == ["[REDACTED]", "[REDACTED]_2"]

    lint_report = lint_vault(vault)
    assert lint_report.ok, lint_report.violations
    assert not any("pii-email" in v.message for v in lint_report.violations), lint_report.violations
