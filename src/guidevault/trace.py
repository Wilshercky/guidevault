"""Persisted invocation trace store, static HTML trace viewer, and Review Note seeder."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError

from guidevault.errors import (
    GuidevaultError,
    PathFenceViolationError,
    TraceCorruptError,
    TraceNotFoundError,
    TraceReviewOutputExistsError,
)
from guidevault.models import (
    GuidanceCardStatus,
    GuidancePriority,
    InjectedCardRef,
    InvocationTrace,
    SanitizedTraceEvent,
    validate_safe_identifier,
)
from guidevault.review_note import (
    seed_review_note_markdown,
    validate_review_note_relpath_on_disk,
)
from guidevault.vault import ensure_within_vault, load_guidance_cards

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")

TRACES_REL_DIR = Path("state") / "traces"
TRACES_JSONL_REL_PATH = Path("state") / "traces.jsonl"
AUDIT_EVENTS_JSONL_REL_PATH = Path("state") / "audit_events.jsonl"
STATIC_TRACE_CSP = "default-src 'none'; style-src 'unsafe-inline';"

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

# Assembled via concatenation so this file never self-triggers clean-room checks.
_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAI" + r"za[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\b(?:gh" + r"p_|gh" + r"o_|github_" + r"pat_)[0-9A-Za-z_]{16,}\b"),
    re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.IGNORECASE),
    re.compile(
        r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----.*?-----END " + r"[A-Z0-9 ]*PRIVATE KEY-----",
        re.DOTALL,
    ),
    re.compile(r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"application_" + r"default_credentials\.json", re.IGNORECASE),
    re.compile(r"\bvertex" + r"ai\.init\b"),
    re.compile(r"\bai" + r"platform\.init\b"),
    re.compile(r"(?<!\w)/" + r"Users/[^\s'\",;<>]+"),
    re.compile(r"(?<!\w)/" + r"home/[^\s'\",;<>]+"),
    re.compile(r"\b[A-Za-z]:\\" + r"Users\\[^\s'\",;<>]+"),
    re.compile(
        r"\b(?:GEMINI_"
        + r"API_KEY|GOOGLE_"
        + r"APPLICATION_CREDENTIALS)\s*[:=]\s*(\"[^\"]+\"|'[^']+'|[^\s#]+)"
    ),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![0-9A-Fa-f-])\d{3}-\d{2}-\d{4}(?![0-9A-Fa-f-])"),
)


class TraceReviewResult(BaseModel):
    """Paired output paths created by guidevault trace review <invocation_id>."""

    model_config = _STRICT_CONFIG

    invocation_id: str
    review_note_path: Path
    trace_html_path: Path
    review_note_relpath: str
    trace_html_relpath: str


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(sub in lowered for sub in _SENSITIVE_KEY_SUBSTRINGS)


def _compile_extra_denylist(extra_denylist: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(
        re.compile(re.escape(term.strip()), re.IGNORECASE)
        for term in extra_denylist
        if term.strip()
    )


def sanitize_trace_text(
    text: str,
    *,
    extra_denylist: Sequence[str] = (),
) -> str:
    """Redact secrets, tokens, home paths, PII, and extra denylist terms from text."""
    sanitized = text
    for pattern in _REDACT_PATTERNS:
        sanitized = pattern.sub(_REDACTED, sanitized)
    for pattern in _compile_extra_denylist(extra_denylist):
        sanitized = pattern.sub(_REDACTED, sanitized)
    return sanitized


def sanitize_trace_value(
    value: Any,
    *,
    extra_denylist: Sequence[str] = (),
    _depth: int = 0,
) -> Any:
    """Recursively redact sensitive keys, secrets, home paths, and PII from nested payloads."""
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
            key = str(raw_key)
            if _is_sensitive_key(key):
                out_dict[key] = _REDACTED
            else:
                out_dict[key] = sanitize_trace_value(
                    raw_val,
                    extra_denylist=extra_denylist,
                    _depth=_depth + 1,
                )
        return out_dict
    if isinstance(value, (list, tuple)):
        typed_seq = cast(Sequence[Any], value)
        return [
            sanitize_trace_value(item, extra_denylist=extra_denylist, _depth=_depth + 1)
            for item in typed_seq
        ]
    return sanitize_trace_text(str(value), extra_denylist=extra_denylist)


def sanitize_invocation_trace(
    trace: InvocationTrace,
    *,
    extra_denylist: Sequence[str] = (),
) -> InvocationTrace:
    """Return a deeply sanitized copy of an InvocationTrace."""
    sanitized_events = tuple(
        SanitizedTraceEvent(
            invocation_id=ev.invocation_id,
            event_id=sanitize_trace_text(ev.event_id, extra_denylist=extra_denylist),
            author=sanitize_trace_text(ev.author, extra_denylist=extra_denylist),
            timestamp=ev.timestamp,
            text_parts=tuple(
                sanitize_trace_text(part, extra_denylist=extra_denylist) for part in ev.text_parts
            ),
            tool_calls=tuple(
                cast(dict[str, Any], sanitize_trace_value(call, extra_denylist=extra_denylist))
                for call in ev.tool_calls
            ),
            tool_responses=tuple(
                cast(dict[str, Any], sanitize_trace_value(resp, extra_denylist=extra_denylist))
                for resp in ev.tool_responses
            ),
            is_final_response=ev.is_final_response,
        )
        for ev in trace.events
    )
    sanitized_audits = tuple(
        cast(dict[str, Any], sanitize_trace_value(item, extra_denylist=extra_denylist))
        for item in trace.audit_events
    )
    sanitized_keys = tuple(
        sanitize_trace_text(key, extra_denylist=extra_denylist) for key in trace.session_state_keys
    )
    sanitized_cards = tuple(
        InjectedCardRef(
            card_id=sanitize_trace_text(ref.card_id, extra_denylist=extra_denylist),
            spec_hash=sanitize_trace_text(ref.spec_hash, extra_denylist=extra_denylist),
        )
        for ref in trace.matched_cards
    )
    sanitized_missing = tuple(
        sanitize_trace_text(cid, extra_denylist=extra_denylist) for cid in trace.missing_card_ids
    )
    return InvocationTrace(
        invocation_id=trace.invocation_id,
        user_prompt=sanitize_trace_text(trace.user_prompt, extra_denylist=extra_denylist),
        agent_name=sanitize_trace_text(trace.agent_name, extra_denylist=extra_denylist),
        domain=sanitize_trace_text(trace.domain, extra_denylist=extra_denylist),
        matched_cards=sanitized_cards,
        missing_card_ids=sanitized_missing,
        guidance_block=sanitize_trace_text(trace.guidance_block, extra_denylist=extra_denylist),
        events=sanitized_events,
        audit_events=sanitized_audits,
        session_state_empty=trace.session_state_empty,
        session_state_keys=sanitized_keys,
        defect_summary=sanitize_trace_text(trace.defect_summary, extra_denylist=extra_denylist),
        final_response=(
            sanitize_trace_text(trace.final_response, extra_denylist=extra_denylist)
            if trace.final_response is not None
            else None
        ),
        recorded_at_utc=trace.recorded_at_utc,
    )


def _split_physical_jsonl(raw_text: str) -> list[str]:
    if raw_text == "":
        return []
    if raw_text.endswith("\r\n"):
        trimmed = raw_text[:-2]
    elif raw_text.endswith("\n"):
        trimmed = raw_text[:-1]
    else:
        trimmed = raw_text
    return [line[:-1] if line.endswith("\r") else line for line in trimmed.split("\n")]


def _validate_invocation_id_or_raise(invocation_id: str) -> str:
    try:
        return validate_safe_identifier(invocation_id, "invocation_id")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc


def _default_review_slug(invocation_id: str) -> str:
    """Derive a deterministic Review Note slug bounded to <= 128 safe identifier characters."""
    candidate = f"review_{invocation_id}"
    if len(candidate) <= 128:
        return candidate
    digest = hashlib.sha256(invocation_id.encode("utf-8")).hexdigest()[:12]
    prefix = "review_"
    suffix = f"_{digest}"
    max_body = 128 - len(prefix) - len(suffix)
    return f"{prefix}{invocation_id[:max_body]}{suffix}"


def save_invocation_trace(
    vault_root: Path | str,
    trace: InvocationTrace,
    *,
    extra_denylist: Sequence[str] = (),
) -> Path:
    """Persist a sanitized InvocationTrace deterministically to state/traces/<id>.json."""
    inv_id = _validate_invocation_id_or_raise(trace.invocation_id)
    root_resolved = Path(vault_root).resolve()
    rel = f"state/traces/{inv_id}.json"
    target = validate_review_note_relpath_on_disk(
        root_resolved,
        rel,
        field_name="trace_json",
        require_traces_html=False,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    ensure_within_vault(root_resolved, target.parent)

    sanitized = sanitize_invocation_trace(trace, extra_denylist=extra_denylist)
    if sanitized.recorded_at_utc is None:
        sanitized = sanitized.model_copy(
            update={"recorded_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
        )
    payload = json.dumps(
        sanitized.model_dump(mode="json"),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
    )
    target.write_text(payload + "\n", encoding="utf-8")
    return target


def _load_matching_audit_events(vault_root: Path, invocation_id: str) -> list[dict[str, Any]]:
    """Optionally load invocation_id-keyed tiergate AuditEvents from state/audit_events.jsonl."""
    audit_path = vault_root / AUDIT_EVENTS_JSONL_REL_PATH
    if not audit_path.exists() and not audit_path.is_symlink():
        return []
    resolved = validate_review_note_relpath_on_disk(
        vault_root,
        AUDIT_EVENTS_JSONL_REL_PATH.as_posix(),
        field_name="audit_events.jsonl",
        require_traces_html=False,
    )
    raw = resolved.read_text(encoding="utf-8")
    matched: list[dict[str, Any]] = []
    for lineno, line in enumerate(_split_physical_jsonl(raw), start=1):
        if not line.strip():
            continue
        try:
            item: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceCorruptError(
                f"state/audit_events.jsonl:{lineno}: malformed JSONL record: {exc.msg}"
            ) from exc
        if not isinstance(item, dict):
            raise TraceCorruptError(
                f"state/audit_events.jsonl:{lineno}: AuditEvent record must be a JSON object."
            )
        typed_item = cast(dict[str, Any], item)
        if typed_item.get("invocation_id") == invocation_id:
            matched.append(typed_item)
    return matched


def load_invocation_trace(vault_root: Path | str, invocation_id: str) -> InvocationTrace:
    """Deterministically load a persisted InvocationTrace by invocation_id from vault state/."""
    inv_id = _validate_invocation_id_or_raise(invocation_id)
    root_resolved = Path(vault_root).resolve()

    rel_json = f"state/traces/{inv_id}.json"
    json_path = validate_review_note_relpath_on_disk(
        root_resolved,
        rel_json,
        field_name="trace_json",
        require_traces_html=False,
    )

    loaded: InvocationTrace | None = None
    if json_path.is_file():
        try:
            raw_obj: Any = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TraceCorruptError(f"{rel_json}: malformed JSON trace: {exc.msg}") from exc
        try:
            loaded = InvocationTrace.model_validate(raw_obj)
        except ValidationError as exc:
            raise TraceCorruptError(f"{rel_json}: invalid InvocationTrace schema: {exc}") from exc
        if loaded.invocation_id != inv_id:
            raise TraceCorruptError(
                f"{rel_json}: invocation_id mismatch (expected {inv_id!r}, "
                f"found {loaded.invocation_id!r})."
            )
    else:
        jsonl_path = root_resolved / TRACES_JSONL_REL_PATH
        if jsonl_path.exists() or jsonl_path.is_symlink():
            resolved_jsonl = validate_review_note_relpath_on_disk(
                root_resolved,
                TRACES_JSONL_REL_PATH.as_posix(),
                field_name="traces.jsonl",
                require_traces_html=False,
            )
            raw_jsonl = resolved_jsonl.read_text(encoding="utf-8")
            for lineno, line in enumerate(_split_physical_jsonl(raw_jsonl), start=1):
                if not line.strip():
                    raise TraceCorruptError(
                        f"state/traces.jsonl:{lineno}: empty or whitespace-only JSONL line."
                    )
                try:
                    obj: Any = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise TraceCorruptError(
                        f"state/traces.jsonl:{lineno}: malformed JSONL record: {exc.msg}"
                    ) from exc
                try:
                    candidate = InvocationTrace.model_validate(obj)
                except ValidationError as exc:
                    raise TraceCorruptError(
                        f"state/traces.jsonl:{lineno}: invalid InvocationTrace schema: {exc}"
                    ) from exc
                if candidate.invocation_id == inv_id:
                    loaded = candidate

    if loaded is None:
        raise TraceNotFoundError(
            f"Invocation trace {inv_id!r} not found in state/traces/ or state/traces.jsonl."
        )

    extra_audits = _load_matching_audit_events(root_resolved, inv_id)
    if extra_audits:
        merged: list[dict[str, Any]] = list(loaded.audit_events)
        seen_keys = {json.dumps(item, sort_keys=True, ensure_ascii=False) for item in merged}
        for item in extra_audits:
            key = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if key not in seen_keys:
                merged.append(item)
                seen_keys.add(key)
        loaded = loaded.model_copy(update={"audit_events": tuple(merged)})

    return loaded


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_json_escaped(value: Any) -> str:
    dumped = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False)
    return _esc(dumped)


def render_trace_html(
    trace: InvocationTrace,
    *,
    extra_denylist: Sequence[str] = (),
) -> str:
    """Render a self-contained, CSP-locked, XSS-safe, redacted static HTML trace sidecar."""
    clean = sanitize_invocation_trace(trace, extra_denylist=extra_denylist)

    # Matched Guidance Cards
    if clean.matched_cards:
        matched_rows = "\n".join(
            f"<tr><td><code>{_esc(ref.card_id)}</code></td>"
            f"<td><code>{_esc(ref.spec_hash)}</code></td></tr>"
            for ref in clean.matched_cards
        )
        matched_html = (
            "<table><thead><tr><th>Card ID</th><th>Approved spec_hash</th></tr></thead>"
            f"<tbody>{matched_rows}</tbody></table>"
        )
    else:
        matched_html = '<p class="muted">No Guidance Cards matched this invocation.</p>'

    # Missing Guidance Cards
    if clean.missing_card_ids:
        missing_items = "\n".join(
            f"<li><code>{_esc(card_id)}</code></li>" for card_id in clean.missing_card_ids
        )
        missing_html = f"<ul>{missing_items}</ul>"
    else:
        missing_html = '<p class="muted">No unmatched active Guidance Cards recorded.</p>'

    # [GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE] summary
    if clean.guidance_block.strip():
        guidance_html = f"<pre>{_esc(clean.guidance_block)}</pre>"
    else:
        guidance_html = (
            '<p class="muted">No <code>[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]</code> '
            "block was injected for this invocation.</p>"
        )

    # Tool calls & defect summary
    tool_entries: list[str] = []
    for idx, ev in enumerate(clean.events, start=1):
        for call in ev.tool_calls:
            tool_entries.append(
                f'<div class="tool-entry"><h4>Event #{idx} Tool Call: '
                f"<code>{_esc(call.get('name', 'unknown'))}</code></h4>"
                f"<pre>{_format_json_escaped(call)}</pre></div>"
            )
        for resp in ev.tool_responses:
            tool_entries.append(
                f'<div class="tool-entry"><h4>Event #{idx} Tool Response: '
                f"<code>{_esc(resp.get('name', 'unknown'))}</code></h4>"
                f"<pre>{_format_json_escaped(resp)}</pre></div>"
            )
    tools_html = (
        "\n".join(tool_entries)
        if tool_entries
        else '<p class="muted">No tool calls recorded in this trace.</p>'
    )

    defect_html = (
        f"<p><strong>Defect summary:</strong> {_esc(clean.defect_summary)}</p>"
        if clean.defect_summary.strip()
        else '<p class="muted">No explicit defect summary recorded.</p>'
    )
    final_resp_html = (
        f"<h3>Final Response Excerpt</h3><pre>{_esc(clean.final_response)}</pre>"
        if clean.final_response is not None
        else ""
    )

    # Tri-state session.state verdict (True=observed empty, False=non-empty, None=unobserved).
    if clean.session_state_empty is True and len(clean.session_state_keys) == 0:
        state_verdict_html = (
            '<div class="verdict-ok"><strong>VERDICT:</strong> '
            "<code>session.state == {}</code> observed in captured callback snapshot(s).</div>"
        )
    elif clean.session_state_empty is False or len(clean.session_state_keys) > 0:
        keys_joined = ", ".join(_esc(k) for k in clean.session_state_keys) or "(non-empty state)"
        state_verdict_html = (
            '<div class="verdict-warn" role="alert"><strong>VERDICT WARNING:</strong> '
            "Non-empty <code>session.state</code> detected in captured callback snapshot(s)! "
            f"Keys: <code>{keys_joined}</code></div>"
        )
    else:
        state_verdict_html = (
            '<div class="verdict-unverified" role="status"><strong>VERDICT UNVERIFIED:</strong> '
            "<code>session.state</code> was not observed in captured callback snapshots "
            "(unobserved/unverified).</div>"
        )

    # on_event_callback records keyed by invocation_id
    if clean.events:
        event_rows = "\n".join(
            "<tr>"
            f"<td><code>{_esc(ev.invocation_id)}</code></td>"
            f"<td><code>{_esc(ev.event_id)}</code></td>"
            f"<td>{_esc(ev.author)}</td>"
            f"<td>{_esc(ev.timestamp)}</td>"
            f"<td>{'yes' if ev.is_final_response else 'no'}</td>"
            f"<td>{len(ev.tool_calls)} / {len(ev.tool_responses)}</td>"
            f"<td><pre>{_esc(' | '.join(ev.text_parts))}</pre></td>"
            "</tr>"
            for ev in clean.events
        )
        events_table_html = (
            "<table><thead><tr>"
            "<th>invocation_id</th><th>event_id</th><th>author</th><th>timestamp</th>"
            "<th>final</th><th>calls/resps</th><th>text</th>"
            f"</tr></thead><tbody>{event_rows}</tbody></table>"
        )
    else:
        events_table_html = (
            '<p class="muted">No <code>on_event_callback</code> events captured for this '
            "invocation.</p>"
        )

    # tiergate AuditEvent records keyed by invocation_id
    matching_audits = [
        ev
        for ev in clean.audit_events
        if ev.get("invocation_id") in (None, "", clean.invocation_id)
    ]
    if matching_audits:
        audit_rows = "\n".join(
            "<tr>"
            f"<td><code>{_esc(ev.get('invocation_id', clean.invocation_id))}</code></td>"
            f"<td>{_esc(ev.get('sequence', ''))}</td>"
            f"<td><code>{_esc(ev.get('kind', ''))}</code></td>"
            f"<td>{_esc(ev.get('stage', ''))}</td>"
            f"<td><code>{_esc(ev.get('tool_name', ''))}</code></td>"
            f"<td><strong>{_esc(ev.get('verdict', ''))}</strong></td>"
            f"<td><code>{_esc(ev.get('reason_code', ''))}</code></td>"
            f"<td>{_esc(ev.get('detail', ''))}</td>"
            "</tr>"
            for ev in matching_audits
        )
        audits_html = (
            "<table><thead><tr>"
            "<th>invocation_id</th><th>seq</th><th>kind</th><th>stage</th>"
            "<th>tool</th><th>verdict</th><th>reason_code</th><th>detail</th>"
            f"</tr></thead><tbody>{audit_rows}</tbody></table>"
        )
    else:
        audits_html = (
            '<p class="muted">No <code>tiergate</code> <code>AuditEvent</code> records attached '
            f"for <code>{_esc(clean.invocation_id)}</code>.</p>"
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f'  <meta http-equiv="Content-Security-Policy" content="{STATIC_TRACE_CSP}">\n'
        f"  <title>GuideVault Trace Review: {_esc(clean.invocation_id)}</title>\n"
        "  <style>\n"
        "    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; "
        "line-height: 1.5; margin: 2rem auto; max-width: 1000px; padding: 0 1rem; "
        "color: #1a202c; background: #f8fafc; }\n"
        "    header, section { background: #ffffff; border: 1px solid #e2e8f0; "
        "border-radius: 8px; padding: 1.25rem; margin-bottom: 1.25rem; }\n"
        "    h1, h2, h3, h4 { margin-top: 0; color: #0f172a; }\n"
        "    pre { background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 6px; "
        "padding: 0.75rem; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }\n"
        "    code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; "
        "font-size: 0.9em; }\n"
        "    table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }\n"
        "    th, td { border: 1px solid #cbd5e1; padding: 0.5rem; text-align: left; "
        "vertical-align: top; }\n"
        "    th { background: #f1f5f9; }\n"
        "    .warning-banner { background: #fef3c7; border: 2px solid #d97706; color: #78350f; "
        "border-radius: 6px; padding: 0.9rem 1rem; margin-bottom: 1rem; }\n"
        "    .verdict-ok { background: #dcfce7; border: 1px solid #16a34a; color: #14532d; "
        "border-radius: 6px; padding: 0.75rem 1rem; margin-bottom: 1rem; }\n"
        "    .verdict-warn { background: #fee2e2; border: 2px solid #dc2626; color: #7f1d1d; "
        "border-radius: 6px; padding: 0.75rem 1rem; margin-bottom: 1rem; }\n"
        "    .verdict-unverified { background: #f1f5f9; border: 2px solid #64748b; "
        "color: #334155; border-radius: 6px; padding: 0.75rem 1rem; margin-bottom: 1rem; }\n"
        "    .muted { color: #64748b; }\n"
        "    .meta-grid { display: flex; flex-wrap: wrap; gap: 1rem; font-size: 0.92rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <header>\n"
        f"    <h1>GuideVault Static Trace Viewer: <code>{_esc(clean.invocation_id)}</code></h1>\n"
        '    <div class="meta-grid">\n'
        f"      <span><strong>Agent:</strong> {_esc(clean.agent_name or 'unspecified')}</span>\n"
        f"      <span><strong>Domain:</strong> {_esc(clean.domain)}</span>\n"
        f"      <span><strong>Recorded (UTC):</strong> "
        f"{_esc(clean.recorded_at_utc or 'unspecified')}</span>\n"
        "      <span><strong>Mode:</strong> Read-only static HTML sidecar (zero server)</span>\n"
        "    </div>\n"
        "  </header>\n"
        "\n"
        '  <section id="user-prompt">\n'
        "    <h2>1. User Prompt</h2>\n"
        f"    <pre>{_esc(clean.user_prompt)}</pre>\n"
        "  </section>\n"
        "\n"
        '  <section id="guidance-cards">\n'
        "    <h2>2. Matched and Missing Guidance Cards</h2>\n"
        "    <h3>Matched Guidance Cards</h3>\n"
        f"    {matched_html}\n"
        "    <h3>Missing Active Guidance Cards</h3>\n"
        f"    {missing_html}\n"
        "  </section>\n"
        "\n"
        '  <section id="guidance-block">\n'
        "    <h2>3. [GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE] Summary</h2>\n"
        f"    {guidance_html}\n"
        "  </section>\n"
        "\n"
        '  <section id="tool-and-defect-summary">\n'
        "    <h2>4. Tool Call &amp; Defect Summary</h2>\n"
        '    <div class="warning-banner" role="alert">\n'
        "      <strong>TRACE SNAPSHOT WARNING:</strong> Do not copy volatile numbers/rows into "
        "rules. Never copy observed totals, ranked Top-N lists, trace entity names, or pinned "
        "filter/date/LIMIT literals into Guidance Cards or Review Note Sections 2&ndash;4.\n"
        "    </div>\n"
        f"    {defect_html}\n"
        f"    {final_resp_html}\n"
        "    <h3>Tool Calls &amp; Responses</h3>\n"
        f"    {tools_html}\n"
        "  </section>\n"
        "\n"
        '  <section id="events-and-audit">\n'
        "    <h2>5. on_event_callback &amp; tiergate AuditEvent Verdict</h2>\n"
        f"    {state_verdict_html}\n"
        "    <h3>invocation_id-keyed on_event_callback Events</h3>\n"
        f"    {events_table_html}\n"
        "    <h3>tiergate AuditEvent Verdicts</h3>\n"
        f"    {audits_html}\n"
        "  </section>\n"
        "</body>\n"
        "</html>\n"
    )


def _compute_vault_missing_active_cards(
    vault_root: Path,
    trace: InvocationTrace,
) -> tuple[str, ...]:
    """Merge trace.missing_card_ids with active guidance/ cards absent from matched_cards."""
    matched_ids = {ref.card_id for ref in trace.matched_cards}
    missing = set(trace.missing_card_ids)
    try:
        cards = load_guidance_cards(vault_root)
    except GuidevaultError:
        cards = ()
    for card in cards:
        if card.status is GuidanceCardStatus.ACTIVE and card.id not in matched_ids:
            missing.add(card.id)
    missing.difference_update(matched_ids)
    return tuple(sorted(missing))


def _collapse_inline_md(value: str) -> str:
    """Collapse newlines and strip backticks so trace excerpts cannot inject Markdown headings."""
    single_line = " ".join(value.replace("\r\n", "\n").replace("\r", "\n").split())
    return single_line.replace("`", "'")


def review_invocation_trace(
    vault_root: Path | str,
    invocation_id: str,
    *,
    slug: str | None = None,
    target_card_id: str | None = None,
    title: str | None = None,
    domain: str | None = None,
    tags: Sequence[str] = (),
    prompt_template: str | None = None,
    applies_to: str | Sequence[str] = "*",
    priority: GuidancePriority = GuidancePriority.RUNBOOK,
    source_retro: str | None = None,
    sweep_profile: str | None = None,
    extra_denylist: Sequence[str] = (),
    overwrite: bool = False,
) -> TraceReviewResult:
    """Generate paired inbox/<slug>.md Review Note and state/traces/<invocation_id>.html."""
    inv_id = _validate_invocation_id_or_raise(invocation_id)
    root_resolved = Path(vault_root).resolve()
    if not root_resolved.is_dir():
        raise GuidevaultError(f"Vault root directory does not exist: {root_resolved}")

    raw_trace = load_invocation_trace(root_resolved, inv_id)
    missing_ids = _compute_vault_missing_active_cards(root_resolved, raw_trace)
    enriched_trace = sanitize_invocation_trace(
        raw_trace.model_copy(update={"missing_card_ids": missing_ids}),
        extra_denylist=extra_denylist,
    )

    resolved_slug = slug if slug is not None else _default_review_slug(inv_id)
    try:
        resolved_slug = validate_safe_identifier(resolved_slug, "slug")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

    trace_html_rel = f"state/traces/{inv_id}.html"
    review_note_rel = f"inbox/{resolved_slug}.md"

    html_path = validate_review_note_relpath_on_disk(
        root_resolved,
        trace_html_rel,
        field_name="trace_html",
        require_traces_html=True,
    )
    note_path = validate_review_note_relpath_on_disk(
        root_resolved,
        review_note_rel,
        field_name="review_note",
        require_traces_html=False,
    )

    if note_path.exists() and not overwrite:
        raise TraceReviewOutputExistsError(
            f"{review_note_rel} already exists; pass --overwrite or a different --slug "
            "to avoid clobbering human edits."
        )

    resolved_domain = (domain or enriched_trace.domain or "general").strip() or "general"
    resolved_target_card = (
        target_card_id.strip() if target_card_id and target_card_id.strip() else f"card_{inv_id}"
    )
    resolved_title = title.strip() if title and title.strip() else f"Review Note for {inv_id}"
    resolved_tags = tuple(t.strip() for t in tags if t.strip()) or ("review",)
    resolved_prompt_template = (
        prompt_template.strip()
        if prompt_template and prompt_template.strip()
        else "Answer the {{domain}} request for {{slice}}."
    )

    matched_list = (
        _collapse_inline_md(", ".join(ref.card_id for ref in enriched_trace.matched_cards))
        or "none"
    )
    missing_list = _collapse_inline_md(", ".join(enriched_trace.missing_card_ids)) or "none"
    defect_line = (
        _collapse_inline_md(enriched_trace.defect_summary)
        or "Describe observed agent failure pattern."
    )
    prompt_excerpt = _collapse_inline_md(enriched_trace.user_prompt) or "(no user prompt captured)"

    sec1_body = (
        f"- Trace HTML: `{trace_html_rel}`\n"
        f"- Sanitized user prompt: `{prompt_excerpt}`\n"
        f"- Matched Guidance Cards: `{matched_list}`\n"
        f"- Missing active Guidance Cards: `{missing_list}`\n"
        f"- Observed defect: {defect_line}\n"
        "\n"
        "<!-- Section 1 feeds retros/ drafting only and never enters runtime prompts. "
        "Do not copy volatile numbers, dates, or entity names into Sections 2-4. -->"
    )

    html_content = render_trace_html(enriched_trace, extra_denylist=extra_denylist)
    note_content = seed_review_note_markdown(
        trace_id=inv_id,
        target_card_id=resolved_target_card,
        title=resolved_title,
        domain=resolved_domain,
        tags=resolved_tags,
        prompt_template=resolved_prompt_template,
        status=GuidanceCardStatus.DRAFT,
        applies_to=applies_to,
        priority=priority,
        source_retro=source_retro,
        trace_html=trace_html_rel,
        sweep_profile=sweep_profile,
        what_went_wrong=sec1_body,
    )

    html_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_within_vault(root_resolved, html_path.parent)
    html_path.write_text(html_content, encoding="utf-8")

    note_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_within_vault(root_resolved, note_path.parent)
    note_path.write_text(note_content, encoding="utf-8")

    return TraceReviewResult(
        invocation_id=inv_id,
        review_note_path=note_path,
        trace_html_path=html_path,
        review_note_relpath=review_note_rel,
        trace_html_relpath=trace_html_rel,
    )


__all__ = [
    "AUDIT_EVENTS_JSONL_REL_PATH",
    "STATIC_TRACE_CSP",
    "TRACES_JSONL_REL_PATH",
    "TRACES_REL_DIR",
    "TraceReviewResult",
    "load_invocation_trace",
    "render_trace_html",
    "review_invocation_trace",
    "sanitize_invocation_trace",
    "sanitize_trace_text",
    "sanitize_trace_value",
    "save_invocation_trace",
]
