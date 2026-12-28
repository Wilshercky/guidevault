"""Core framework-agnostic Guidance Runtime, InvocationRecorder, and shared trace buffer."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, cast

from guidevault.errors import PathFenceViolationError, TraceNotFoundError
from guidevault.models import (
    CaseRunRecord,
    GuidanceCard,
    InjectedCardRef,
    InvocationTrace,
    SanitizedTraceEvent,
    validate_safe_identifier,
)
from guidevault.retriever import (
    DEFAULT_CHAR_BUDGET,
    DEFAULT_TOP_K,
    GUIDANCE_BLOCK_START,
    RetrievalResult,
    retrieve_guidance,
)
from guidevault.trace import (
    sanitize_trace_text,
    save_invocation_trace,
)
from guidevault.vault import load_verified_active_cards

DEFAULT_MAX_INVOCATIONS = 1000
DEFAULT_MAX_EVENTS_PER_INVOCATION = 500

_REDACTED = "[REDACTED]"
_MAX_SANITIZE_DEPTH = 64
_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "authorization",
    "credential",
    "private_key",
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(sub in lowered for sub in _SENSITIVE_KEY_SUBSTRINGS)


def sanitize_mapping_keys(
    keys: Iterable[Any],
    *,
    extra_denylist: Sequence[str] = (),
) -> tuple[str, ...]:
    """Sanitize mapping keys with deterministic _2/_3 collision disambiguation."""
    allocated: list[str] = []
    seen: set[str] = set()
    for raw_key in keys:
        sanitized_base = sanitize_trace_text(str(raw_key), extra_denylist=extra_denylist)
        final_key = sanitized_base
        suffix = 2
        while final_key in seen:
            final_key = f"{sanitized_base}_{suffix}"
            suffix += 1
        seen.add(final_key)
        allocated.append(final_key)
    return tuple(sorted(allocated))


def sanitize_mapping_value(
    value: Any,
    *,
    extra_denylist: Sequence[str] = (),
    _depth: int = 0,
) -> Any:
    """Recursively redact BOTH mapping keys (with _2/_3 collision suffix) and values."""
    if _depth >= _MAX_SANITIZE_DEPTH:
        return _REDACTED
    if isinstance(value, str):
        return sanitize_trace_text(value, extra_denylist=extra_denylist)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        typed_mapping = cast(Mapping[Any, Any], value)
        out_dict: dict[str, Any] = {}
        for raw_key, raw_val in typed_mapping.items():
            raw_key_str = str(raw_key)
            sanitized_base = sanitize_trace_text(raw_key_str, extra_denylist=extra_denylist)
            final_key = sanitized_base
            suffix = 2
            while final_key in out_dict:
                final_key = f"{sanitized_base}_{suffix}"
                suffix += 1
            if _is_sensitive_key(raw_key_str) or _is_sensitive_key(sanitized_base):
                out_dict[final_key] = _REDACTED
            else:
                out_dict[final_key] = sanitize_mapping_value(
                    raw_val,
                    extra_denylist=extra_denylist,
                    _depth=_depth + 1,
                )
        return out_dict
    if isinstance(value, (list, tuple)):
        typed_seq = cast(Sequence[Any], value)
        return [
            sanitize_mapping_value(item, extra_denylist=extra_denylist, _depth=_depth + 1)
            for item in typed_seq
        ]
    return sanitize_trace_text(str(value), extra_denylist=extra_denylist)


def _validate_raw_invocation_id(invocation_id: str) -> str:
    """Enforce exact raw-input equality against validate_safe_identifier."""
    if not isinstance(invocation_id, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise PathFenceViolationError("Path fence violation: invocation_id must be a string.")
    try:
        validated = validate_safe_identifier(invocation_id, "invocation_id")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc
    if invocation_id != validated:
        raise PathFenceViolationError(
            "Path fence violation: invocation_id must not contain leading or trailing whitespace."
        )
    return validated


def _normalize_audit_event_dict(
    event: Any,
    *,
    invocation_id: str,
    extra_denylist: Sequence[str] = (),
    stamp_invocation_id: bool = True,
) -> dict[str, Any]:
    """Normalize, validate invocation_id, and key+value sanitize an audit event."""
    if hasattr(event, "model_dump") and callable(event.model_dump):
        raw_dumped: Any = event.model_dump(mode="json")
        raw_dict = (
            dict(cast(Mapping[Any, Any], raw_dumped))
            if isinstance(raw_dumped, Mapping)
            else {"detail": str(raw_dumped)}
        )
    elif isinstance(event, Mapping):
        raw_dict = dict(cast(Mapping[Any, Any], event))
    else:
        raw_dict = {"detail": str(event)}

    ev_inv = raw_dict.get("invocation_id")
    if ev_inv not in (None, "", invocation_id):
        raise ValueError(
            f"AuditEvent belongs to invocation_id {ev_inv!r}, expected {invocation_id!r}."
        )

    sanitized = cast(
        dict[str, Any],
        sanitize_mapping_value(raw_dict, extra_denylist=extra_denylist),
    )
    if stamp_invocation_id and sanitized.get("invocation_id") in (None, ""):
        sanitized["invocation_id"] = invocation_id
    return sanitized


class BoundedTraceBuffer:
    """Thread-safe bounded FIFO per-invocation trace store shared by core runtime & adapters."""

    def __init__(
        self,
        *,
        max_invocations: int = DEFAULT_MAX_INVOCATIONS,
        max_events_per_invocation: int = DEFAULT_MAX_EVENTS_PER_INVOCATION,
    ) -> None:
        if max_invocations < 1:
            raise ValueError("max_invocations must be >= 1.")
        if max_events_per_invocation < 1:
            raise ValueError("max_events_per_invocation must be >= 1.")
        self._max_invocations = max_invocations
        self._max_events_per_invocation = max_events_per_invocation
        self._lock = threading.Lock()
        self._next_token = 0
        self._invocation_order: OrderedDict[str, None] = OrderedDict()
        self._tokens: dict[str, int] = {}
        self._traces: dict[str, deque[SanitizedTraceEvent]] = {}
        self._injected_cards: dict[str, list[InjectedCardRef]] = {}
        self._missing_card_ids: dict[str, tuple[str, ...]] = {}
        self._guidance_blocks: dict[str, str] = {}
        self._agent_names: dict[str, str] = {}
        self._user_prompts: dict[str, str] = {}
        self._domains: dict[str, str] = {}
        self._eval_ids: dict[str, str | None] = {}
        self._params: dict[str, dict[str, Any]] = {}
        self._audit_events: dict[str, deque[dict[str, Any]]] = {}
        self._session_state_empty: dict[str, bool | None] = {}
        self._session_state_keys: dict[str, tuple[str, ...]] = {}

    def _evict_entry_locked(self, evicted_id: str) -> None:
        self._tokens.pop(evicted_id, None)
        self._traces.pop(evicted_id, None)
        self._injected_cards.pop(evicted_id, None)
        self._missing_card_ids.pop(evicted_id, None)
        self._guidance_blocks.pop(evicted_id, None)
        self._agent_names.pop(evicted_id, None)
        self._user_prompts.pop(evicted_id, None)
        self._domains.pop(evicted_id, None)
        self._eval_ids.pop(evicted_id, None)
        self._params.pop(evicted_id, None)
        self._audit_events.pop(evicted_id, None)
        self._session_state_empty.pop(evicted_id, None)
        self._session_state_keys.pop(evicted_id, None)

    def _register_invocation_locked(self, invocation_id: str) -> int:
        if invocation_id not in self._invocation_order:
            self._next_token += 1
            token = self._next_token
            self._invocation_order[invocation_id] = None
            self._tokens[invocation_id] = token
            while len(self._invocation_order) > self._max_invocations:
                evicted_id, _ = self._invocation_order.popitem(last=False)
                self._evict_entry_locked(evicted_id)
            return token
        return self._tokens[invocation_id]

    def _require_retained_locked(
        self,
        invocation_id: str,
        owner_name: str,
        *,
        expected_token: int | None = None,
    ) -> None:
        if invocation_id not in self._invocation_order:
            raise TraceNotFoundError(
                f"Invocation {invocation_id!r} is not retained in {owner_name}."
            )
        if expected_token is not None and self._tokens.get(invocation_id) != expected_token:
            raise TraceNotFoundError(
                f"Invocation {invocation_id!r} registration was evicted or replaced in "
                f"{owner_name}."
            )

    def assert_retained(
        self,
        invocation_id: str,
        *,
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> None:
        """Verify invocation_id (and optional registration token) is currently retained."""
        with self._lock:
            self._require_retained_locked(
                invocation_id,
                owner_name,
                expected_token=expected_token,
            )

    def register_invocation(
        self,
        invocation_id: str,
        *,
        allow_existing: bool = True,
        user_prompt: str = "",
        agent_name: str = "",
        domain: str = "general",
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> int:
        """Register an invocation in FIFO order and return its unique registration token."""
        with self._lock:
            if invocation_id in self._invocation_order:
                if not allow_existing:
                    raise ValueError(
                        f"Invocation {invocation_id!r} already exists in the retained buffer."
                    )
                return self._tokens[invocation_id]
            token = self._register_invocation_locked(invocation_id)
            if user_prompt:
                self._user_prompts[invocation_id] = user_prompt
            if agent_name:
                self._agent_names[invocation_id] = agent_name
            self._domains[invocation_id] = domain
            self._eval_ids[invocation_id] = eval_id
            if params is not None:
                self._params[invocation_id] = copy.deepcopy(dict(params))
            return token

    def generate_unique_invocation_id(self) -> str:
        """Generate a unique safe invocation_id not currently retained in the buffer."""
        with self._lock:
            while True:
                candidate = f"inv_{uuid.uuid4().hex[:16]}"
                if candidate not in self._invocation_order:
                    return candidate

    def contains(self, invocation_id: str) -> bool:
        """Return True if invocation_id is currently retained in the buffer."""
        with self._lock:
            return invocation_id in self._invocation_order

    def record_prompt_state(
        self,
        invocation_id: str,
        *,
        user_prompt: str = "",
        agent_name: str = "",
        injected_cards: Sequence[InjectedCardRef] = (),
        guidance_block: str = "",
        verified_active_ids: Sequence[str] | None = None,
        require_present: bool = False,
        expected_token: int | None = None,
        overwrite_empty_prompt: bool = True,
        owner_name: str = "GuidanceRuntime",
    ) -> None:
        """Record prompt, agent_name, injected card refs, missing card IDs, and guidance block."""
        with self._lock:
            if require_present:
                self._require_retained_locked(
                    invocation_id,
                    owner_name,
                    expected_token=expected_token,
                )
            else:
                self._register_invocation_locked(invocation_id)

            if overwrite_empty_prompt:
                if user_prompt and not self._user_prompts.get(invocation_id):
                    self._user_prompts[invocation_id] = user_prompt
            else:
                self._user_prompts.setdefault(invocation_id, user_prompt)

            if agent_name and not self._agent_names.get(invocation_id):
                self._agent_names[invocation_id] = agent_name

            if guidance_block and not self._guidance_blocks.get(invocation_id):
                self._guidance_blocks[invocation_id] = guidance_block

            existing = self._injected_cards.setdefault(invocation_id, [])
            if injected_cards:
                existing_keys = {(ref.card_id, ref.spec_hash) for ref in existing}
                for ref in injected_cards:
                    key = (ref.card_id, ref.spec_hash)
                    if key not in existing_keys:
                        existing.append(ref.model_copy(deep=True))
                        existing_keys.add(key)

            if verified_active_ids is not None:
                all_matched_ids = {ref.card_id for ref in existing}
                self._missing_card_ids[invocation_id] = tuple(
                    sorted(cid for cid in verified_active_ids if cid not in all_matched_ids)
                )

    def append_event(
        self,
        invocation_id: str,
        event: SanitizedTraceEvent,
        *,
        observed_state_empty: bool | None = None,
        observed_keys: tuple[str, ...] = (),
        require_present: bool = False,
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> None:
        """Append a sanitized trace event and optional read-only session state observation."""
        copied_event = event.model_copy(deep=True)
        with self._lock:
            if require_present:
                self._require_retained_locked(
                    invocation_id,
                    owner_name,
                    expected_token=expected_token,
                )
            else:
                self._register_invocation_locked(invocation_id)
            bucket = self._traces.get(invocation_id)
            if bucket is None:
                bucket = deque[SanitizedTraceEvent](maxlen=self._max_events_per_invocation)
                self._traces[invocation_id] = bucket
            bucket.append(copied_event)
            self._merge_session_state_locked(invocation_id, observed_state_empty, observed_keys)

    def _merge_session_state_locked(
        self,
        invocation_id: str,
        observed_state_empty: bool | None,
        observed_keys: tuple[str, ...],
    ) -> None:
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

    def record_session_state(
        self,
        invocation_id: str,
        *,
        observed_state_empty: bool | None,
        observed_keys: tuple[str, ...],
        require_present: bool = True,
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> None:
        """Record a read-only session state snapshot for an invocation."""
        with self._lock:
            if require_present:
                self._require_retained_locked(
                    invocation_id,
                    owner_name,
                    expected_token=expected_token,
                )
            else:
                self._register_invocation_locked(invocation_id)
            self._merge_session_state_locked(invocation_id, observed_state_empty, observed_keys)

    def append_audit_event(
        self,
        invocation_id: str,
        audit_event: dict[str, Any],
        *,
        require_present: bool = True,
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> None:
        """Buffer a defensively copied sanitized audit event (bounded FIFO)."""
        copied = copy.deepcopy(audit_event)
        with self._lock:
            if require_present:
                self._require_retained_locked(
                    invocation_id,
                    owner_name,
                    expected_token=expected_token,
                )
            else:
                self._register_invocation_locked(invocation_id)
            bucket = self._audit_events.get(invocation_id)
            if bucket is None:
                bucket = deque[dict[str, Any]](maxlen=self._max_events_per_invocation)
                self._audit_events[invocation_id] = bucket
            bucket.append(copied)

    def clear(self) -> None:
        """Release all retained invocation buffers in memory."""
        with self._lock:
            self._invocation_order.clear()
            self._tokens.clear()
            self._traces.clear()
            self._injected_cards.clear()
            self._missing_card_ids.clear()
            self._guidance_blocks.clear()
            self._agent_names.clear()
            self._user_prompts.clear()
            self._domains.clear()
            self._eval_ids.clear()
            self._params.clear()
            self._audit_events.clear()
            self._session_state_empty.clear()
            self._session_state_keys.clear()

    def list_invocation_ids(self) -> tuple[str, ...]:
        """Return retained invocation IDs in FIFO insertion order."""
        with self._lock:
            return tuple(self._invocation_order.keys())

    def get_trace_events(
        self,
        invocation_id: str,
        *,
        require_present: bool = False,
        owner_name: str = "GuidanceRuntime",
    ) -> tuple[SanitizedTraceEvent, ...]:
        """Return defensive copies of buffered sanitized trace events."""
        with self._lock:
            if require_present:
                self._require_retained_locked(invocation_id, owner_name)
            events = list(self._traces.get(invocation_id, ()))
        return tuple(ev.model_copy(deep=True) for ev in events)

    def get_injected_cards(
        self,
        invocation_id: str,
        *,
        require_present: bool = False,
        owner_name: str = "GuidanceRuntime",
    ) -> tuple[InjectedCardRef, ...]:
        """Return defensive copies of injected Guidance Card references."""
        with self._lock:
            if require_present:
                self._require_retained_locked(invocation_id, owner_name)
            refs = list(self._injected_cards.get(invocation_id, ()))
        return tuple(ref.model_copy(deep=True) for ref in refs)

    def pop_trace(
        self,
        invocation_id: str,
        *,
        require_present: bool = False,
        owner_name: str = "GuidanceRuntime",
    ) -> tuple[SanitizedTraceEvent, ...]:
        """Remove and return defensive copies of buffered trace events for invocation_id."""
        with self._lock:
            if require_present:
                self._require_retained_locked(invocation_id, owner_name)
            self._invocation_order.pop(invocation_id, None)
            events = list(self._traces.pop(invocation_id, ()))
            self._evict_entry_locked(invocation_id)
        return tuple(ev.model_copy(deep=True) for ev in events)

    def build_case_run_record(
        self,
        invocation_id: str,
        *,
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
        require_present: bool = False,
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> CaseRunRecord:
        """Build a frozen event-derived CaseRunRecord with defensive copies."""
        with self._lock:
            if require_present:
                self._require_retained_locked(
                    invocation_id,
                    owner_name,
                    expected_token=expected_token,
                )
            events = tuple(ev.model_copy(deep=True) for ev in self._traces.get(invocation_id, ()))
            injected = tuple(
                ref.model_copy(deep=True) for ref in self._injected_cards.get(invocation_id, ())
            )
            prompt = self._user_prompts.get(invocation_id, "")
            stored_eval_id = self._eval_ids.get(invocation_id)
            stored_params = copy.deepcopy(self._params.get(invocation_id, {}))
            audits = tuple(copy.deepcopy(ev) for ev in self._audit_events.get(invocation_id, ()))
            state_empty = self._session_state_empty.get(invocation_id)
            state_keys = self._session_state_keys.get(invocation_id, ())

        tool_calls = tuple(copy.deepcopy(call) for ev in events for call in ev.tool_calls)
        tool_responses = tuple(copy.deepcopy(resp) for ev in events for resp in ev.tool_responses)
        final_texts = [
            "\n".join(ev.text_parts) for ev in events if ev.is_final_response and ev.text_parts
        ]
        final_response = final_texts[-1] if final_texts else None
        effective_eval_id = eval_id or stored_eval_id or invocation_id
        effective_params = copy.deepcopy(dict(params)) if params is not None else stored_params

        return CaseRunRecord(
            eval_id=effective_eval_id,
            invocation_id=invocation_id,
            params=effective_params,
            user_prompt=prompt,
            injected_cards=injected,
            tool_calls=tool_calls,
            tool_responses=tool_responses,
            final_response=final_response,
            audit_events=audits,
            session_state_empty=state_empty,
            session_state_keys=state_keys,
            session_state_mutated=state_empty is False,
        )

    def build_invocation_trace(
        self,
        invocation_id: str,
        *,
        domain: str | None = None,
        extra_audit_events: Sequence[dict[str, Any]] = (),
        defect_summary: str = "",
        expected_token: int | None = None,
        owner_name: str = "GuidanceRuntime",
    ) -> InvocationTrace:
        """Build a frozen InvocationTrace from buffered runtime state."""
        with self._lock:
            self._require_retained_locked(
                invocation_id,
                owner_name,
                expected_token=expected_token,
            )
            events = tuple(ev.model_copy(deep=True) for ev in self._traces.get(invocation_id, ()))
            injected = tuple(
                ref.model_copy(deep=True) for ref in self._injected_cards.get(invocation_id, ())
            )
            missing = self._missing_card_ids.get(invocation_id, ())
            guidance_block = self._guidance_blocks.get(invocation_id, "")
            agent_name = self._agent_names.get(invocation_id, "")
            prompt = self._user_prompts.get(invocation_id, "")
            stored_domain = self._domains.get(invocation_id, "general")
            buffered_audits = [
                copy.deepcopy(ev) for ev in self._audit_events.get(invocation_id, ())
            ]
            state_empty = self._session_state_empty.get(invocation_id)
            state_keys = self._session_state_keys.get(invocation_id, ())

        merged_audits = tuple([*buffered_audits, *(copy.deepcopy(e) for e in extra_audit_events)])
        final_texts = [
            "\n".join(ev.text_parts) for ev in events if ev.is_final_response and ev.text_parts
        ]
        final_response = final_texts[-1] if final_texts else None
        effective_domain = domain if domain is not None else stored_domain

        return InvocationTrace(
            invocation_id=invocation_id,
            user_prompt=prompt,
            agent_name=agent_name,
            domain=effective_domain,
            matched_cards=injected,
            missing_card_ids=missing,
            guidance_block=guidance_block,
            events=events,
            audit_events=merged_audits,
            session_state_empty=state_empty,
            session_state_keys=state_keys,
            defect_summary=defect_summary,
            final_response=final_response,
            recorded_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )


class InvocationRecorder:
    """Sync and async context manager recording sanitized events for a single invocation."""

    def __init__(
        self,
        runtime: GuidanceRuntime,
        buffer: BoundedTraceBuffer,
        invocation_id: str,
        *,
        registration_token: int,
        user_prompt: str = "",
        agent_name: str = "",
        domain: str = "general",
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        self._runtime = runtime
        self._buffer = buffer
        self._invocation_id = invocation_id
        self._token = registration_token
        self._user_prompt = user_prompt
        self._agent_name = agent_name
        self._domain = domain
        self._eval_id = eval_id
        self._params: dict[str, Any] = copy.deepcopy(dict(params)) if params is not None else {}
        self._closed = False
        self._state_lock = threading.Lock()

    @property
    def invocation_id(self) -> str:
        return self._invocation_id

    @property
    def runtime(self) -> GuidanceRuntime:
        return self._runtime

    @property
    def registration_token(self) -> int:
        return self._token

    @property
    def is_closed(self) -> bool:
        with self._state_lock:
            return self._closed

    def _ensure_writable(self) -> None:
        if self.is_closed:
            raise RuntimeError(
                f"InvocationRecorder {self._invocation_id!r} is closed; "
                "writes are rejected after context exit."
            )

    def _mark_closed(self) -> None:
        with self._state_lock:
            self._closed = True

    def __enter__(self) -> InvocationRecorder:
        self._ensure_writable()
        self._buffer.assert_retained(self._invocation_id, expected_token=self._token)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc, tb
        self._mark_closed()
        if exc_type is None:
            self._buffer.assert_retained(self._invocation_id, expected_token=self._token)

    async def __aenter__(self) -> InvocationRecorder:
        self._ensure_writable()
        self._buffer.assert_retained(self._invocation_id, expected_token=self._token)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc, tb
        self._mark_closed()
        if exc_type is None:
            self._buffer.assert_retained(self._invocation_id, expected_token=self._token)

    def inject_system_prompt(
        self,
        base_prompt: str,
        query: str | None = None,
        *,
        target: str | None = None,
        top_k: int | None = None,
        char_budget: int | None = None,
    ) -> str:
        """Verify active cards, inject guidance idempotently, and return prompt string."""
        self._ensure_writable()
        effective_query = query if query is not None else self._user_prompt
        effective_target = target if target is not None else (self._agent_name or None)
        injected_prompt, _ = self._runtime.inject_system_prompt(
            base_prompt,
            effective_query,
            target=effective_target,
            top_k=top_k,
            char_budget=char_budget,
            recorder=self,
        )
        return injected_prompt

    def record_tool_call(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
        *,
        author: str = "model",
        event_id: str = "",
    ) -> None:
        """Append a sanitized tool call event without mutating caller args."""
        self._ensure_writable()
        sanitized_args = cast(
            dict[str, Any],
            self._runtime.sanitize_value(dict(args) if args is not None else {}),
        )
        event = SanitizedTraceEvent(
            invocation_id=self._invocation_id,
            event_id=self._runtime.sanitize_text(event_id),
            author=self._runtime.sanitize_text(author),
            timestamp=time.time(),
            tool_calls=({"name": self._runtime.sanitize_text(name), "args": sanitized_args},),
        )
        self._buffer.append_event(
            self._invocation_id,
            event,
            require_present=True,
            expected_token=self._token,
        )

    def record_tool_result(
        self,
        name: str,
        response: Any = None,
        *,
        is_error: bool = False,
        author: str = "tool",
        event_id: str = "",
    ) -> None:
        """Append a sanitized tool result event preserving is_error without mutating caller data."""
        self._ensure_writable()
        normalized_response: Any
        if response is None:
            normalized_response = {"is_error": True} if is_error else {}
        elif isinstance(response, Mapping):
            sanitized_map = cast(dict[str, Any], self._runtime.sanitize_value(response))
            if is_error:
                sanitized_map["is_error"] = True
            normalized_response = sanitized_map
        else:
            sanitized_val = self._runtime.sanitize_value(response)
            normalized_response = (
                {"value": sanitized_val, "is_error": True} if is_error else sanitized_val
            )

        event = SanitizedTraceEvent(
            invocation_id=self._invocation_id,
            event_id=self._runtime.sanitize_text(event_id),
            author=self._runtime.sanitize_text(author),
            timestamp=time.time(),
            tool_responses=(
                {
                    "name": self._runtime.sanitize_text(name),
                    "response": normalized_response,
                },
            ),
        )
        self._buffer.append_event(
            self._invocation_id,
            event,
            require_present=True,
            expected_token=self._token,
        )

    def record_tool_error(
        self,
        name: str,
        error: BaseException | str,
        *,
        author: str = "tool",
        event_id: str = "",
    ) -> None:
        """Append a sanitized tool error event."""
        self._ensure_writable()
        error_type = type(error).__name__ if isinstance(error, BaseException) else "Error"
        event = SanitizedTraceEvent(
            invocation_id=self._invocation_id,
            event_id=self._runtime.sanitize_text(event_id),
            author=self._runtime.sanitize_text(author),
            timestamp=time.time(),
            tool_responses=(
                {
                    "name": self._runtime.sanitize_text(name),
                    "response": {
                        "status": "error",
                        "error": self._runtime.sanitize_text(str(error)),
                        "error_type": self._runtime.sanitize_text(error_type),
                    },
                },
            ),
        )
        self._buffer.append_event(
            self._invocation_id,
            event,
            require_present=True,
            expected_token=self._token,
        )

    def record_audit_event(self, event: Any) -> None:
        """Normalize, validate invocation_id, sanitize keys & values, and buffer audit event."""
        self._ensure_writable()
        normalized = _normalize_audit_event_dict(
            event,
            invocation_id=self._invocation_id,
            extra_denylist=self._runtime.extra_denylist,
            stamp_invocation_id=True,
        )
        self._buffer.append_audit_event(
            self._invocation_id,
            normalized,
            require_present=True,
            expected_token=self._token,
        )

    def record_final_response(
        self,
        text: str,
        *,
        author: str = "model",
        event_id: str = "",
    ) -> None:
        """Append a sanitized final response trace event."""
        self._ensure_writable()
        event = SanitizedTraceEvent(
            invocation_id=self._invocation_id,
            event_id=self._runtime.sanitize_text(event_id),
            author=self._runtime.sanitize_text(author),
            timestamp=time.time(),
            text_parts=(self._runtime.sanitize_text(text),),
            is_final_response=True,
        )
        self._buffer.append_event(
            self._invocation_id,
            event,
            require_present=True,
            expected_token=self._token,
        )

    def record_session_state(self, state: Mapping[Any, Any] | None) -> None:
        """Perform read-only inspection of session state without ever writing to state."""
        self._ensure_writable()
        if state is None:
            self._buffer.record_session_state(
                self._invocation_id,
                observed_state_empty=None,
                observed_keys=(),
                require_present=True,
                expected_token=self._token,
            )
            return
        if len(state) == 0:
            self._buffer.record_session_state(
                self._invocation_id,
                observed_state_empty=True,
                observed_keys=(),
                require_present=True,
                expected_token=self._token,
            )
            return
        sanitized_keys = sanitize_mapping_keys(
            state.keys(),
            extra_denylist=self._runtime.extra_denylist,
        )
        self._buffer.record_session_state(
            self._invocation_id,
            observed_state_empty=False,
            observed_keys=sanitized_keys,
            require_present=True,
            expected_token=self._token,
        )

    def to_case_record(
        self,
        *,
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> CaseRunRecord:
        """Project buffered events into a frozen CaseRunRecord (allowed post-exit)."""
        effective_eval_id = eval_id or self._eval_id or self._invocation_id
        effective_params: Mapping[str, Any] = params if params is not None else self._params
        return self._buffer.build_case_run_record(
            self._invocation_id,
            eval_id=effective_eval_id,
            params=effective_params,
            require_present=True,
            expected_token=self._token,
        )

    def to_invocation_trace(
        self,
        *,
        domain: str | None = None,
        audit_events: Sequence[Any] = (),
        defect_summary: str = "",
    ) -> InvocationTrace:
        """Build a frozen InvocationTrace from buffered runtime state (allowed post-exit)."""
        effective_domain = (
            self._runtime.sanitize_text(domain) if domain is not None else self._domain
        )
        normalized_audits = tuple(
            _normalize_audit_event_dict(
                item,
                invocation_id=self._invocation_id,
                extra_denylist=self._runtime.extra_denylist,
                stamp_invocation_id=True,
            )
            for item in audit_events
        )
        return self._buffer.build_invocation_trace(
            self._invocation_id,
            domain=effective_domain,
            extra_audit_events=normalized_audits,
            defect_summary=self._runtime.sanitize_text(defect_summary),
            expected_token=self._token,
        )

    def save_trace(
        self,
        *,
        domain: str | None = None,
        audit_events: Sequence[Any] = (),
        defect_summary: str = "",
    ) -> Path:
        """Persist sanitized InvocationTrace to state/traces/<invocation_id>.json."""
        trace = self.to_invocation_trace(
            domain=domain,
            audit_events=audit_events,
            defect_summary=defect_summary,
        )
        return save_invocation_trace(
            self._runtime.vault_root,
            trace,
            extra_denylist=self._runtime.extra_denylist,
        )


class GuidanceRuntime:
    """Framework-agnostic Guidance Runtime with per-call SHA-256 verification and trace capture."""

    def __init__(
        self,
        vault_root: Path | str,
        *,
        top_k: int = DEFAULT_TOP_K,
        char_budget: int = DEFAULT_CHAR_BUDGET,
        extra_denylist: Sequence[str] = (),
        max_invocations: int = DEFAULT_MAX_INVOCATIONS,
        max_events_per_invocation: int = DEFAULT_MAX_EVENTS_PER_INVOCATION,
    ) -> None:
        if top_k < 0:
            raise ValueError("top_k must be >= 0.")
        if char_budget < 0:
            raise ValueError("char_budget must be >= 0.")
        if max_invocations < 1:
            raise ValueError("max_invocations must be >= 1.")
        if max_events_per_invocation < 1:
            raise ValueError("max_events_per_invocation must be >= 1.")

        self._vault_root = Path(vault_root)
        self._top_k = top_k
        self._char_budget = char_budget
        self._extra_denylist: tuple[str, ...] = tuple(
            term.strip() for term in extra_denylist if term.strip()
        )
        self._buffer = BoundedTraceBuffer(
            max_invocations=max_invocations,
            max_events_per_invocation=max_events_per_invocation,
        )

    @property
    def vault_root(self) -> Path:
        return self._vault_root

    @property
    def extra_denylist(self) -> tuple[str, ...]:
        return self._extra_denylist

    def sanitize_text(self, text: str) -> str:
        """Redact secrets, tokens, home paths, PII, and configured denylist terms."""
        return sanitize_trace_text(text, extra_denylist=self._extra_denylist)

    def sanitize_value(self, value: Any, *, _depth: int = 0) -> Any:
        """Recursively sanitize nested payloads (both mapping keys and values)."""
        return sanitize_mapping_value(
            value,
            extra_denylist=self._extra_denylist,
            _depth=_depth,
        )

    def verify_active_cards(self) -> tuple[GuidanceCard, ...]:
        """Run per-call fail-closed SHA-256 verification over all status: active cards."""
        return load_verified_active_cards(self._vault_root)

    def retrieve(
        self,
        query: str,
        *,
        target: str | None = None,
        top_k: int | None = None,
        char_budget: int | None = None,
    ) -> RetrievalResult:
        """Verify active cards on every call and run deterministic lexical/BM25-lite retrieval."""
        verified_active = load_verified_active_cards(self._vault_root)
        return retrieve_guidance(
            verified_active,
            query=query,
            target=target,
            top_k=self._top_k if top_k is None else top_k,
            char_budget=self._char_budget if char_budget is None else char_budget,
        )

    def inject_system_prompt(
        self,
        base_prompt: str,
        query: str,
        *,
        target: str | None = None,
        top_k: int | None = None,
        char_budget: int | None = None,
        recorder: InvocationRecorder | None = None,
    ) -> tuple[str, RetrievalResult]:
        """Verify active cards, retrieve guidance, and inject idempotently into base_prompt."""
        if recorder is not None:
            if recorder.runtime is not self:
                raise ValueError("recorder does not belong to this GuidanceRuntime instance.")
            if recorder.is_closed:
                raise RuntimeError(
                    f"InvocationRecorder {recorder.invocation_id!r} is closed; "
                    "writes are rejected after context exit."
                )

        # Always verify active cards FIRST even if base_prompt already contains guidance markers.
        verified_active = load_verified_active_cards(self._vault_root)
        result = retrieve_guidance(
            verified_active,
            query=query,
            target=target,
            top_k=self._top_k if top_k is None else top_k,
            char_budget=self._char_budget if char_budget is None else char_budget,
        )

        sanitized_prompt = self.sanitize_text(query) if query else ""
        sanitized_target = self.sanitize_text(target) if target else ""
        verified_ids = tuple(card.id for card in verified_active)

        # Premarked prompt: return unchanged without recording newly claimed injected_cards.
        if GUIDANCE_BLOCK_START in base_prompt:
            if recorder is not None:
                self._buffer.record_prompt_state(
                    recorder.invocation_id,
                    user_prompt=sanitized_prompt,
                    agent_name=sanitized_target,
                    injected_cards=(),
                    guidance_block="",
                    verified_active_ids=None,
                    require_present=True,
                    expected_token=recorder.registration_token,
                    overwrite_empty_prompt=True,
                )
            return base_prompt, result

        # Zero-match / zero-budget retrieval: no injected cards, update missing_card_ids.
        if not result.formatted_block:
            if recorder is not None:
                self._buffer.record_prompt_state(
                    recorder.invocation_id,
                    user_prompt=sanitized_prompt,
                    agent_name=sanitized_target,
                    injected_cards=(),
                    guidance_block="",
                    verified_active_ids=verified_ids,
                    require_present=True,
                    expected_token=recorder.registration_token,
                    overwrite_empty_prompt=True,
                )
            return base_prompt, result

        injected_prompt = (
            result.formatted_block
            if not base_prompt
            else f"{base_prompt}\n\n{result.formatted_block}"
        )
        if recorder is not None:
            new_refs = tuple(
                InjectedCardRef(card_id=match.card.id, spec_hash=match.card.spec_hash)
                for match in result.matches
            )
            self._buffer.record_prompt_state(
                recorder.invocation_id,
                user_prompt=sanitized_prompt,
                agent_name=sanitized_target,
                injected_cards=new_refs,
                guidance_block=self.sanitize_text(result.formatted_block),
                verified_active_ids=verified_ids,
                require_present=True,
                expected_token=recorder.registration_token,
                overwrite_empty_prompt=True,
            )

        return injected_prompt, result

    def record(
        self,
        invocation_id: str | None = None,
        *,
        user_prompt: str = "",
        agent_name: str = "",
        domain: str = "general",
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> InvocationRecorder:
        """Register a new invocation and return a sync/async InvocationRecorder."""
        resolved_id = (
            _validate_raw_invocation_id(invocation_id)
            if invocation_id is not None
            else self._buffer.generate_unique_invocation_id()
        )
        sanitized_prompt = self.sanitize_text(user_prompt) if user_prompt else ""
        sanitized_agent = self.sanitize_text(agent_name) if agent_name else ""
        sanitized_domain = self.sanitize_text(domain) if domain else "general"
        copied_params = copy.deepcopy(dict(params)) if params is not None else {}

        token = self._buffer.register_invocation(
            resolved_id,
            allow_existing=False,
            user_prompt=sanitized_prompt,
            agent_name=sanitized_agent,
            domain=sanitized_domain,
            eval_id=eval_id,
            params=copied_params,
        )
        return InvocationRecorder(
            self,
            self._buffer,
            resolved_id,
            registration_token=token,
            user_prompt=user_prompt,
            agent_name=agent_name,
            domain=sanitized_domain,
            eval_id=eval_id,
            params=copied_params,
        )

    def clear(self) -> None:
        """Synchronously clear all retained invocation buffers in memory."""
        self._buffer.clear()

    def list_invocation_ids(self) -> tuple[str, ...]:
        """Return retained invocation IDs in FIFO insertion order."""
        return self._buffer.list_invocation_ids()

    def get_trace_events(self, invocation_id: str) -> tuple[SanitizedTraceEvent, ...]:
        """Return defensive copies of buffered sanitized trace events for invocation_id."""
        return self._buffer.get_trace_events(invocation_id, require_present=True)

    def get_injected_cards(self, invocation_id: str) -> tuple[InjectedCardRef, ...]:
        """Return defensive copies of injected Guidance Card references for invocation_id."""
        return self._buffer.get_injected_cards(invocation_id, require_present=True)

    def pop_trace(self, invocation_id: str) -> tuple[SanitizedTraceEvent, ...]:
        """Remove and return defensive copies of buffered trace events for invocation_id."""
        return self._buffer.pop_trace(invocation_id, require_present=True)

    def get_case_run_record(
        self,
        invocation_id: str,
        *,
        eval_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> CaseRunRecord:
        """Build a normalized frozen CaseRunRecord with defensive copies."""
        return self._buffer.build_case_run_record(
            invocation_id,
            eval_id=eval_id,
            params=params,
            require_present=True,
        )

    def build_invocation_trace(
        self,
        invocation_id: str,
        *,
        domain: str | None = None,
        audit_events: Sequence[Any] = (),
        defect_summary: str = "",
    ) -> InvocationTrace:
        """Build a frozen InvocationTrace from buffered runtime state."""
        normalized_audits = tuple(
            _normalize_audit_event_dict(
                item,
                invocation_id=invocation_id,
                extra_denylist=self._extra_denylist,
                stamp_invocation_id=True,
            )
            for item in audit_events
        )
        effective_domain = self.sanitize_text(domain) if domain is not None else None
        return self._buffer.build_invocation_trace(
            invocation_id,
            domain=effective_domain,
            extra_audit_events=normalized_audits,
            defect_summary=self.sanitize_text(defect_summary),
        )

    def save_trace(
        self,
        invocation_id: str,
        *,
        domain: str | None = None,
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


__all__ = [
    "DEFAULT_MAX_EVENTS_PER_INVOCATION",
    "DEFAULT_MAX_INVOCATIONS",
    "BoundedTraceBuffer",
    "GuidanceRuntime",
    "InvocationRecorder",
    "sanitize_mapping_keys",
    "sanitize_mapping_value",
]
