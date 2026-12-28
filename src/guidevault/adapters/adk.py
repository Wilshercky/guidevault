"""Google ADK adapter: sibling BasePlugin and core ADK Runner evaluator driver."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import importlib
import threading
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from guidevault.errors import EvalRuntimeError, GuidevaultError, TraceNotFoundError
from guidevault.models import (
    CaseRunRecord,
    ChecksSpec,
    InjectedCardRef,
    InvocationTrace,
    SanitizedTraceEvent,
)
from guidevault.retriever import (
    DEFAULT_CHAR_BUDGET,
    DEFAULT_TOP_K,
    GUIDANCE_BLOCK_START,
    retrieve_guidance,
)
from guidevault.trace import (
    sanitize_trace_text,
    sanitize_trace_value,
    save_invocation_trace,
)
from guidevault.vault import load_verified_active_cards

_ADK_INSTALL_HINT = "pip install 'guidevault[adk]'"

try:
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.apps import App
    from google.adk.events import Event
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins import BasePlugin
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types as genai_types
except ImportError as exc:
    raise ImportError(
        "guidevault Google ADK integration requires optional extra 'adk' ('google-adk'). "
        f"Install it with: {_ADK_INSTALL_HINT}"
    ) from exc

DEFAULT_MAX_INVOCATIONS = 1000
DEFAULT_MAX_EVENTS_PER_INVOCATION = 500


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    parts = getattr(content, "parts", None)
    if not parts:
        return ""
    texts: list[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return "\n".join(texts)


def _extract_query_from_request(
    llm_request: LlmRequest,
    callback_context: CallbackContext,
) -> str:
    contents = cast(Sequence[Any], getattr(llm_request, "contents", None) or ())
    user_texts: list[str] = []
    for content in contents:
        role = getattr(content, "role", None)
        if role == "user":
            extracted = _extract_content_text(content)
            if extracted:
                user_texts.append(extracted)
    if user_texts:
        return user_texts[-1]

    ctx_user_content = getattr(callback_context, "user_content", None)
    return _extract_content_text(ctx_user_content)


def _system_instruction_already_contains_guidance(llm_request: LlmRequest) -> bool:
    config: Any = getattr(llm_request, "config", None)
    sys_inst: Any = getattr(config, "system_instruction", None) if config is not None else None
    if sys_inst is None:
        return False
    return GUIDANCE_BLOCK_START in str(sys_inst)


class GuidevaultAdkPlugin(BasePlugin):
    """Sibling ADK BasePlugin registered ahead of frozen tiergate via App(plugins=[...]).

    - `before_model_callback`: enforces fail-closed SHA-256 verification before model execution,
      retrieves matching active Guidance Cards deterministically, injects them via
      `llm_request.append_instructions(...)` wrapped in
      `[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]`, and returns `None` so downstream plugins
      (including `tiergate`) proceed normally.
    - `on_event_callback`: buffers sanitized trace records keyed by `invocation_id`
      (concurrent-safe) and returns `None`, with zero `session.state` mutation.
    """

    def __init__(
        self,
        vault_root: Path | str,
        *,
        name: str = "guidevault",
        top_k: int = DEFAULT_TOP_K,
        char_budget: int = DEFAULT_CHAR_BUDGET,
        extra_denylist: Sequence[str] = (),
        max_invocations: int = DEFAULT_MAX_INVOCATIONS,
        max_events_per_invocation: int = DEFAULT_MAX_EVENTS_PER_INVOCATION,
    ) -> None:
        if max_invocations < 1:
            raise ValueError("max_invocations must be >= 1.")
        if max_events_per_invocation < 1:
            raise ValueError("max_events_per_invocation must be >= 1.")
        super().__init__(name=name)
        self._vault_root = Path(vault_root)
        self._top_k = top_k
        self._char_budget = char_budget
        self._max_invocations = max_invocations
        self._max_events_per_invocation = max_events_per_invocation
        self._extra_denylist: tuple[str, ...] = tuple(
            term.strip() for term in extra_denylist if term.strip()
        )
        self._lock = threading.Lock()
        self._invocation_order: OrderedDict[str, None] = OrderedDict()
        self._traces: dict[str, deque[SanitizedTraceEvent]] = {}
        self._injected_cards: dict[str, list[InjectedCardRef]] = {}
        self._missing_card_ids: dict[str, tuple[str, ...]] = {}
        self._guidance_blocks: dict[str, str] = {}
        self._agent_names: dict[str, str] = {}
        self._user_prompts: dict[str, str] = {}
        self._session_state_empty: dict[str, bool | None] = {}
        self._session_state_keys: dict[str, tuple[str, ...]] = {}

    def _register_invocation_locked(self, invocation_id: str) -> None:
        """Track invocation_id in FIFO insertion order and evict oldest if over capacity."""
        if invocation_id not in self._invocation_order:
            self._invocation_order[invocation_id] = None
            while len(self._invocation_order) > self._max_invocations:
                evicted_id, _ = self._invocation_order.popitem(last=False)
                self._traces.pop(evicted_id, None)
                self._injected_cards.pop(evicted_id, None)
                self._missing_card_ids.pop(evicted_id, None)
                self._guidance_blocks.pop(evicted_id, None)
                self._agent_names.pop(evicted_id, None)
                self._user_prompts.pop(evicted_id, None)
                self._session_state_empty.pop(evicted_id, None)
                self._session_state_keys.pop(evicted_id, None)

    def sanitize_text(self, text: str) -> str:
        """Redact secrets, tokens, home paths, PII, and configured denylist terms."""
        return sanitize_trace_text(text, extra_denylist=self._extra_denylist)

    def sanitize_value(self, value: Any, *, _depth: int = 0) -> Any:
        """Recursively sanitize nested payloads for trace storage."""
        return sanitize_trace_value(value, extra_denylist=self._extra_denylist, _depth=_depth)

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Fail-closed SHA-256 gate + deterministic Guidance Card injection."""
        # Fail closed BEFORE model runs if any status: active card is unapproved/revoked/tampered.
        verified_active = load_verified_active_cards(self._vault_root)

        query = _extract_query_from_request(llm_request, callback_context)
        agent_name_raw = getattr(callback_context, "agent_name", None)
        target = agent_name_raw if isinstance(agent_name_raw, str) and agent_name_raw else None

        result = retrieve_guidance(
            verified_active,
            query=query,
            target=target,
            top_k=self._top_k,
            char_budget=self._char_budget,
        )

        invocation_id = str(getattr(callback_context, "invocation_id", ""))
        if result.formatted_block and not _system_instruction_already_contains_guidance(
            llm_request
        ):
            llm_request.append_instructions([result.formatted_block])

        if invocation_id:
            sanitized_prompt = self.sanitize_text(query)
            sanitized_block = self.sanitize_text(result.formatted_block)
            new_refs = [
                InjectedCardRef(card_id=match.card.id, spec_hash=match.card.spec_hash)
                for match in result.matches
            ]
            matched_ids = {ref.card_id for ref in new_refs}
            missing_ids = tuple(
                sorted(card.id for card in verified_active if card.id not in matched_ids)
            )
            with self._lock:
                self._register_invocation_locked(invocation_id)
                self._user_prompts.setdefault(invocation_id, sanitized_prompt)
                if target:
                    self._agent_names.setdefault(invocation_id, self.sanitize_text(target))
                if sanitized_block:
                    self._guidance_blocks.setdefault(invocation_id, sanitized_block)
                existing = self._injected_cards.setdefault(invocation_id, [])
                existing_keys = {(ref.card_id, ref.spec_hash) for ref in existing}
                for ref in new_refs:
                    key = (ref.card_id, ref.spec_hash)
                    if key not in existing_keys:
                        existing.append(ref)
                        existing_keys.add(key)
                all_matched_ids = {ref.card_id for ref in existing}
                self._missing_card_ids[invocation_id] = tuple(
                    sorted(cid for cid in missing_ids if cid not in all_matched_ids)
                )

        return None

    async def on_event_callback(
        self,
        *,
        invocation_context: InvocationContext,
        event: Event,
    ) -> Event | None:
        """Buffer sanitized read-only trace records keyed by invocation_id."""
        invocation_id = str(invocation_context.invocation_id)
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []

        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if parts:
            for part in parts:
                text = getattr(part, "text", None)
                if isinstance(text, str) and text:
                    text_parts.append(self.sanitize_text(text))

                fn_call = getattr(part, "function_call", None)
                if fn_call is not None:
                    tool_calls.append(
                        {
                            "name": str(getattr(fn_call, "name", "")),
                            "args": self.sanitize_value(getattr(fn_call, "args", None) or {}),
                        }
                    )

                fn_resp = getattr(part, "function_response", None)
                if fn_resp is not None:
                    tool_responses.append(
                        {
                            "name": str(getattr(fn_resp, "name", "")),
                            "response": self.sanitize_value(
                                getattr(fn_resp, "response", None) or {}
                            ),
                        }
                    )

        is_final_fn = getattr(event, "is_final_response", None)
        is_final = bool(is_final_fn()) if callable(is_final_fn) else False
        raw_timestamp = getattr(event, "timestamp", 0.0)
        timestamp = float(raw_timestamp) if isinstance(raw_timestamp, (int, float)) else 0.0

        trace_event = SanitizedTraceEvent(
            invocation_id=invocation_id,
            event_id=str(getattr(event, "id", "")),
            author=str(getattr(event, "author", "")),
            timestamp=timestamp,
            text_parts=tuple(text_parts),
            tool_calls=tuple(copy.deepcopy(tool_calls)),
            tool_responses=tuple(copy.deepcopy(tool_responses)),
            is_final_response=is_final,
        )

        # Read-only inspection of session.state without mutating it.
        session = getattr(invocation_context, "session", None)
        raw_state = getattr(session, "state", None) if session is not None else None
        observed_keys: tuple[str, ...] = ()
        observed_state_empty: bool | None = None
        if isinstance(raw_state, Mapping):
            typed_state = cast(Mapping[Any, Any], raw_state)
            if len(typed_state) > 0:
                observed_state_empty = False
                observed_keys = tuple(sorted(self.sanitize_text(str(k)) for k in typed_state))
            else:
                observed_state_empty = True

        with self._lock:
            self._register_invocation_locked(invocation_id)
            bucket = self._traces.get(invocation_id)
            if bucket is None:
                bucket = deque[SanitizedTraceEvent](maxlen=self._max_events_per_invocation)
                self._traces[invocation_id] = bucket
            bucket.append(trace_event)
            if observed_state_empty is not None:
                prev_empty = self._session_state_empty.get(invocation_id)
                if prev_empty is None:
                    self._session_state_empty[invocation_id] = observed_state_empty
                else:
                    self._session_state_empty[invocation_id] = prev_empty and observed_state_empty
            if observed_keys:
                prev_keys = set(self._session_state_keys.get(invocation_id, ()))
                prev_keys.update(observed_keys)
                self._session_state_keys[invocation_id] = tuple(sorted(prev_keys))

        return None

    async def close(self) -> None:
        """Release all buffered trace state on runner/plugin shutdown."""
        with self._lock:
            self._invocation_order.clear()
            self._traces.clear()
            self._injected_cards.clear()
            self._missing_card_ids.clear()
            self._guidance_blocks.clear()
            self._agent_names.clear()
            self._user_prompts.clear()
            self._session_state_empty.clear()
            self._session_state_keys.clear()

    def list_invocation_ids(self) -> tuple[str, ...]:
        """Return retained invocation IDs in FIFO insertion order."""
        with self._lock:
            return tuple(self._invocation_order.keys())

    def get_trace_events(self, invocation_id: str) -> tuple[SanitizedTraceEvent, ...]:
        """Return defensive copies of buffered sanitized trace events for invocation_id."""
        with self._lock:
            events = list(self._traces.get(invocation_id, ()))
        return tuple(ev.model_copy(deep=True) for ev in events)

    def get_injected_cards(self, invocation_id: str) -> tuple[InjectedCardRef, ...]:
        """Return Guidance Card references injected during a specific invocation_id."""
        with self._lock:
            refs = list(self._injected_cards.get(invocation_id, ()))
        return tuple(ref.model_copy(deep=True) for ref in refs)

    def pop_trace(self, invocation_id: str) -> tuple[SanitizedTraceEvent, ...]:
        """Remove and return defensive copies of buffered trace records for invocation_id."""
        with self._lock:
            self._invocation_order.pop(invocation_id, None)
            events = list(self._traces.pop(invocation_id, ()))
            self._injected_cards.pop(invocation_id, None)
            self._missing_card_ids.pop(invocation_id, None)
            self._guidance_blocks.pop(invocation_id, None)
            self._agent_names.pop(invocation_id, None)
            self._user_prompts.pop(invocation_id, None)
            self._session_state_empty.pop(invocation_id, None)
            self._session_state_keys.pop(invocation_id, None)
        return tuple(ev.model_copy(deep=True) for ev in events)

    def get_case_run_record(
        self,
        invocation_id: str,
        *,
        eval_id: str = "",
    ) -> CaseRunRecord:
        """Build a normalized CaseRunRecord with defensive copies of buffered trace data."""
        with self._lock:
            events = tuple(ev.model_copy(deep=True) for ev in self._traces.get(invocation_id, ()))
            injected = tuple(
                ref.model_copy(deep=True) for ref in self._injected_cards.get(invocation_id, ())
            )
            prompt = self._user_prompts.get(invocation_id, "")
            state_empty = self._session_state_empty.get(invocation_id)
            state_keys = self._session_state_keys.get(invocation_id, ())

        tool_calls = tuple(copy.deepcopy(call) for ev in events for call in ev.tool_calls)
        tool_responses = tuple(copy.deepcopy(resp) for ev in events for resp in ev.tool_responses)
        final_texts = [
            "\n".join(ev.text_parts) for ev in events if ev.is_final_response and ev.text_parts
        ]
        final_response = final_texts[-1] if final_texts else None

        return CaseRunRecord(
            eval_id=eval_id or invocation_id,
            invocation_id=invocation_id,
            user_prompt=prompt,
            injected_cards=injected,
            tool_calls=tool_calls,
            tool_responses=tool_responses,
            final_response=final_response,
            session_state_empty=state_empty,
            session_state_keys=state_keys,
            session_state_mutated=state_empty is False,
        )

    def build_invocation_trace(
        self,
        invocation_id: str,
        *,
        domain: str = "general",
        audit_events: Sequence[Any] = (),
        defect_summary: str = "",
    ) -> InvocationTrace:
        """Build a sanitized InvocationTrace from buffered runtime state for invocation_id."""
        with self._lock:
            if invocation_id not in self._invocation_order:
                raise TraceNotFoundError(
                    f"Invocation {invocation_id!r} has not been observed by GuidevaultAdkPlugin."
                )
            events = tuple(ev.model_copy(deep=True) for ev in self._traces.get(invocation_id, ()))
            injected = tuple(
                ref.model_copy(deep=True) for ref in self._injected_cards.get(invocation_id, ())
            )
            missing = self._missing_card_ids.get(invocation_id, ())
            guidance_block = self._guidance_blocks.get(invocation_id, "")
            agent_name = self._agent_names.get(invocation_id, "")
            prompt = self._user_prompts.get(invocation_id, "")
            state_empty = self._session_state_empty.get(invocation_id)
            state_keys = self._session_state_keys.get(invocation_id, ())

        normalized_audits: list[dict[str, Any]] = []
        for item in audit_events:
            if hasattr(item, "model_dump"):
                dumped = item.model_dump(mode="json")
            elif isinstance(item, Mapping):
                dumped = dict(cast(Mapping[str, Any], item))
            else:
                dumped = {"detail": str(item)}
            normalized_audits.append(cast(dict[str, Any], self.sanitize_value(dumped)))

        final_texts = [
            "\n".join(ev.text_parts) for ev in events if ev.is_final_response and ev.text_parts
        ]
        final_response = final_texts[-1] if final_texts else None

        return InvocationTrace(
            invocation_id=invocation_id,
            user_prompt=prompt,
            agent_name=agent_name,
            domain=domain,
            matched_cards=injected,
            missing_card_ids=missing,
            guidance_block=guidance_block,
            events=events,
            audit_events=tuple(normalized_audits),
            session_state_empty=state_empty,
            session_state_keys=state_keys,
            defect_summary=self.sanitize_text(defect_summary),
            final_response=final_response,
            recorded_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def save_trace(
        self,
        invocation_id: str,
        *,
        domain: str = "general",
        audit_events: Sequence[Any] = (),
        defect_summary: str = "",
    ) -> Path:
        """Persist buffered sanitized trace for invocation_id to vault state/traces/."""
        trace = self.build_invocation_trace(
            invocation_id,
            domain=domain,
            audit_events=audit_events,
            defect_summary=defect_summary,
        )
        return save_invocation_trace(
            self._vault_root,
            trace,
            extra_denylist=self._extra_denylist,
        )


def _load_adk_app(app_spec: str) -> Any:
    """Lazily load <pkg.mod:attr> and verify it resolves to a google.adk.apps.App."""
    if ":" not in app_spec:
        raise EvalRuntimeError(
            f"Invalid --app specifier {app_spec!r}: expected '<module.path>:<attr>'."
        )
    mod_name, attr_path = app_spec.split(":", maxsplit=1)
    mod_name = mod_name.strip()
    attr_path = attr_path.strip()
    if not mod_name or not attr_path:
        raise EvalRuntimeError(
            f"Invalid --app specifier {app_spec!r}: module and attribute must be non-empty."
        )

    try:
        obj: Any = importlib.import_module(mod_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
    except (GuidevaultError, asyncio.CancelledError):
        raise
    except Exception as exc:
        raise EvalRuntimeError(f"Unable to load ADK app {app_spec!r}: {exc}") from exc

    if callable(obj):
        try:
            obj = obj()
        except GuidevaultError:
            raise
        except Exception as exc:
            raise EvalRuntimeError(f"ADK app factory {app_spec!r} failed: {exc}") from exc

    if not isinstance(obj, App):
        raise EvalRuntimeError(
            f"--app {app_spec!r} resolved to {type(obj).__name__}, expected google.adk.apps.App."
        )
    return obj


async def _run_adk_app_cases_async(
    app: Any,
    checks_list: Sequence[ChecksSpec],
) -> dict[str, CaseRunRecord]:
    """Execute compiled cases against a core ADK App via Runner(app=app) (zero adk[eval])."""
    gv_plugins = [
        p for p in (getattr(app, "plugins", None) or ()) if isinstance(p, GuidevaultAdkPlugin)
    ]
    gv_plugin: GuidevaultAdkPlugin | None = gv_plugins[0] if gv_plugins else None
    all_plugins = tuple(getattr(app, "plugins", None) or ())

    records: dict[str, CaseRunRecord] = {}
    for checks in checks_list:
        for case in checks.cases:
            session_service = InMemorySessionService()
            runner = Runner(
                app=app,
                session_service=session_service,
                auto_create_session=True,
            )
            session_id = f"eval_{case.eval_id}"
            user_id = "eval_user"

            tool_calls: list[dict[str, Any]] = []
            tool_responses: list[dict[str, Any]] = []
            final_texts: list[str] = []
            last_inv_id = f"{case.eval_id}__1"

            try:
                async for event in runner.run_async(
                    user_id=user_id,
                    session_id=session_id,
                    new_message=genai_types.Content(
                        role="user",
                        parts=[genai_types.Part.from_text(text=case.user_prompt)],
                    ),
                ):
                    ev_inv_id = getattr(event, "invocation_id", None)
                    if isinstance(ev_inv_id, str) and ev_inv_id:
                        last_inv_id = ev_inv_id

                    content = getattr(event, "content", None)
                    parts = getattr(content, "parts", None) if content is not None else None
                    text_parts: list[str] = []
                    if parts:
                        for part in parts:
                            text = getattr(part, "text", None)
                            if isinstance(text, str) and text:
                                text_parts.append(sanitize_trace_text(text))
                            fn_call = getattr(part, "function_call", None)
                            if fn_call is not None:
                                tool_calls.append(
                                    {
                                        "name": str(getattr(fn_call, "name", "")),
                                        "args": sanitize_trace_value(
                                            getattr(fn_call, "args", None) or {}
                                        ),
                                    }
                                )
                            fn_resp = getattr(part, "function_response", None)
                            if fn_resp is not None:
                                tool_responses.append(
                                    {
                                        "name": str(getattr(fn_resp, "name", "")),
                                        "response": sanitize_trace_value(
                                            getattr(fn_resp, "response", None) or {}
                                        ),
                                    }
                                )

                    is_final_fn = getattr(event, "is_final_response", None)
                    if callable(is_final_fn) and bool(is_final_fn()) and text_parts:
                        final_texts.append("\n".join(text_parts))
            except (GuidevaultError, asyncio.CancelledError):
                raise
            except Exception as exc:
                raise EvalRuntimeError(
                    f"ADK Runner execution failed for eval_id {case.eval_id!r}: {exc}"
                ) from exc

            # Explicitly observe session.state after execution (honest tri-state)
            session = await session_service.get_session(
                app_name=app.name,
                user_id=user_id,
                session_id=session_id,
            )
            observed_state_empty: bool | None = None
            observed_keys: tuple[str, ...] = ()
            if session is not None:
                raw_state: Any = getattr(session, "state", None)
                if isinstance(raw_state, Mapping):
                    typed_state = cast(Mapping[Any, Any], raw_state)
                    observed_state_empty = len(typed_state) == 0
                    observed_keys = tuple(sorted(sanitize_trace_text(str(k)) for k in typed_state))

            injected_cards: tuple[InjectedCardRef, ...] = ()
            if gv_plugin is not None:
                injected_cards = gv_plugin.get_injected_cards(last_inv_id)
                plugin_rec = gv_plugin.get_case_run_record(last_inv_id, eval_id=case.eval_id)
                if plugin_rec.session_state_empty is False:
                    observed_state_empty = False
                    merged_keys = set(observed_keys) | set(plugin_rec.session_state_keys)
                    observed_keys = tuple(sorted(merged_keys))

            audit_events: list[dict[str, Any]] = []
            for plugin in all_plugins:
                raw_audits = getattr(plugin, "audit_events", None)
                if not raw_audits:
                    continue
                for item in raw_audits:
                    if hasattr(item, "model_dump"):
                        dumped = cast(dict[str, Any], item.model_dump(mode="json"))
                    elif isinstance(item, Mapping):
                        dumped = dict(cast(Mapping[str, Any], item))
                    else:
                        continue
                    item_inv = dumped.get("invocation_id")
                    if item_inv in (None, "", last_inv_id):
                        audit_events.append(cast(dict[str, Any], sanitize_trace_value(dumped)))

            final_response = final_texts[-1] if final_texts else None
            records[case.eval_id] = CaseRunRecord(
                eval_id=case.eval_id,
                invocation_id=last_inv_id,
                params=dict(case.params),
                user_prompt=case.user_prompt,
                injected_cards=injected_cards,
                tool_calls=tuple(tool_calls),
                tool_responses=tuple(tool_responses),
                final_response=final_response,
                audit_events=tuple(audit_events),
                session_state_empty=observed_state_empty,
                session_state_keys=observed_keys,
                session_state_mutated=observed_state_empty is False,
            )

    return records


def run_adk_app_eval(
    app_spec: str,
    checks_list: Sequence[ChecksSpec],
) -> dict[str, CaseRunRecord]:
    """Run all compiled cases against <pkg.mod:app> via core ADK Runner."""
    app = _load_adk_app(app_spec)
    coro = _run_adk_app_cases_async(app, checks_list)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # Already inside a running event loop: execute cleanly in a dedicated thread.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


__all__ = [
    "DEFAULT_MAX_EVENTS_PER_INVOCATION",
    "DEFAULT_MAX_INVOCATIONS",
    "GuidevaultAdkPlugin",
    "run_adk_app_eval",
]
