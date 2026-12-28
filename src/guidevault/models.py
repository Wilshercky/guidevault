"""Strict Pydantic v2 core models for guidevault."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from enum import IntEnum, StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _empty_dict() -> dict[str, Any]:
    return {}


def _require_non_empty_str(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    """Validate a path-safe identifier (no slashes, traversal, spaces, or control chars)."""
    stripped = _require_non_empty_str(value, field_name)
    if ".." in stripped or not _SAFE_IDENTIFIER_RE.match(stripped):
        raise ValueError(
            f"{field_name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$ without '..': {value!r}"
        )
    return stripped


def validate_trace_html_relpath(value: str) -> str:
    """Validate a vault-relative POSIX path to state/traces/<invocation_id>.html."""
    stripped = _require_non_empty_str(value, "trace_html")
    if "\x00" in stripped or "\\" in stripped:
        raise ValueError(f"trace_html contains disallowed characters: {value!r}")
    if stripped.startswith("/") or _WINDOWS_DRIVE_RE.match(stripped):
        raise ValueError(f"trace_html must be a vault-relative path: {value!r}")
    raw_segments = stripped.split("/")
    if any(seg in {"", ".", ".."} for seg in raw_segments):
        raise ValueError(f"trace_html contains disallowed traversal or empty segment: {value!r}")
    posix = PurePosixPath(stripped)
    if (
        len(posix.parts) != 3
        or posix.parts[0] != "state"
        or posix.parts[1] != "traces"
        or not posix.parts[2].endswith(".html")
    ):
        raise ValueError(
            f"trace_html must be a vault-relative path 'state/traces/<id>.html': {value!r}"
        )
    stem = posix.parts[2][:-5]
    validate_safe_identifier(stem, "trace_html filename")
    return stripped


_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")
_TASK_BOX_PREFIX_RE = re.compile(r"^\[[ xX]?\]\s*")
_TRAILING_PLACEHOLDER_PUNCT_RE = re.compile(r"[\s.:;!,?\u2026]+$")
_PLACEHOLDER_TEXT_STUB_RE = re.compile(
    r"^placeholder text(?:"
    r"$"
    r"|\s*[:;]"
    r"|\s+[-\u2013\u2014]"
    r"|[-\u2013\u2014](?:\s|$|[-\u2013\u2014])"
    r"|(?:\s*(?:\([^()]*\)|\[[^\[\]]*\]))+$"
    r"|\s+(?:"
    r"here|only|tbd|todo|pending|wip|tba"
    r"|to\s+be\s+(?:added|filled(?:\s+in)?|determined|completed)"
    r"|for\s+(?:now|later)"
    r"|for\s+a\s+future\s+(?:check|rule|invariant|oracle|note|test|card|section|item|entry|update)"
    r")$"
    r")"
)
_PLACEHOLDER_STANDALONE: frozenset[str] = frozenset(
    {
        "none",
        "n/a",
        "na",
        "optional",
        "tbd",
        "todo",
        "pending",
        "pending review",
        "pending sign-off",
        "pending signoff",
        "pending approval",
        "placeholder",
        "placeholder text",
        "fixme",
        "wip",
    }
)
_PLACEHOLDER_PREFIXES: tuple[str, ...] = (
    "todo:",
    "todo ",
    "tbd:",
    "tbd ",
    "fixme:",
    "fixme ",
    "placeholder:",
    "placeholder for ",
    "placeholder -",
    "placeholder check",
    "placeholder rule",
    "placeholder only",
    "pending:",
    "n/a:",
    "none:",
)


def _normalize_bullet_line(line: str) -> str:
    """Strip leading Markdown list markers, task checkboxes, and outer whitespace."""
    text = line.strip()
    while True:
        updated = _LIST_PREFIX_RE.sub("", text, count=1).strip()
        updated = _TASK_BOX_PREFIX_RE.sub("", updated, count=1).strip()
        if updated == text:
            break
        text = updated
    if text in {"-", "*", "+"}:
        return ""
    return text


def _is_placeholder_text(text: str) -> bool:
    """Return True when normalized text is empty or a standalone placeholder token."""
    cleaned = text.strip().strip("`").strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    stripped_punct = _TRAILING_PLACEHOLDER_PUNCT_RE.sub("", lowered).strip()
    if stripped_punct in _PLACEHOLDER_STANDALONE:
        return True
    if _PLACEHOLDER_TEXT_STUB_RE.match(stripped_punct):
        return True
    return lowered.startswith(_PLACEHOLDER_PREFIXES)


def is_sweep_profile_yaml_mapping(parsed: Any) -> bool:
    """Return True when parsed YAML strictly validates as a SweepProfile with >= 1 slice."""
    if not isinstance(parsed, dict):
        return False
    typed_parsed = cast(dict[Any, Any], parsed)
    if "sweep_profile" in typed_parsed:
        if set(typed_parsed.keys()) != {"sweep_profile"}:
            return False
        candidate: Any = typed_parsed["sweep_profile"]
    else:
        candidate = typed_parsed
    if not isinstance(candidate, dict):
        return False
    try:
        profile = SweepProfile.model_validate(candidate)
    except ValidationError:
        return False
    return bool(profile.name.strip()) and len(profile.slices) >= 1


def _section_has_substantive_content(
    content: str,
    *,
    exclude_sweep_profiles: bool = False,
) -> bool:
    """Return True when a Review Note section has non-comment, non-placeholder content."""
    without_html_comments = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL)
    lines = without_html_comments.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        fence_match = re.match(r"^(`{3,}|~{3,})[ \t]*([A-Za-z0-9_-]*)", stripped)
        if fence_match is not None:
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            fence_lang = fence_match.group(2).lower()
            block_lines: list[str] = []
            idx += 1
            while idx < len(lines):
                close_stripped = lines[idx].strip()
                if (
                    close_stripped.startswith(fence_char * fence_len)
                    and close_stripped.strip(fence_char) == ""
                ):
                    idx += 1
                    break
                block_lines.append(lines[idx])
                idx += 1

            block_text = "\n".join(block_lines)
            if exclude_sweep_profiles and fence_lang in {"yaml", "yml", ""}:
                try:
                    parsed: Any = yaml.safe_load(block_text)
                except yaml.YAMLError:
                    parsed = None
                if is_sweep_profile_yaml_mapping(parsed):
                    continue

            for raw_inner in block_lines:
                inner = raw_inner.strip()
                if not inner or inner.startswith("#"):
                    continue
                if inner.lower() in {"[]", "{}", "null", "none", "~"}:
                    continue
                if _is_placeholder_text(inner):
                    continue
                return True
            continue

        normalized = _normalize_bullet_line(stripped)
        if not _is_placeholder_text(normalized):
            return True
        idx += 1

    return False


def _validate_tags(value: tuple[str, ...]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in value:
        stripped = item.strip()
        if not stripped:
            raise ValueError("tags entries must be non-empty strings.")
        cleaned.append(stripped)
    return tuple(cleaned)


def _validate_applies_to(value: str | tuple[str, ...]) -> str | tuple[str, ...]:
    if isinstance(value, str):
        return _require_non_empty_str(value, "applies_to")
    if not value:
        raise ValueError("applies_to list must not be empty.")
    cleaned = tuple(_require_non_empty_str(item, "applies_to item") for item in value)
    return cleaned


def _validate_utc_iso8601(value: str) -> str:
    stripped = _require_non_empty_str(value, "approved_at_utc")
    candidate = stripped[:-1] + "+00:00" if stripped.endswith("Z") else stripped
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 UTC timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"Timestamp must be UTC (Z or +00:00): {value!r}")
    return stripped


def normalize_markdown_body(body: str) -> str:
    """Normalize Markdown body to LF line endings with trailing whitespace trimmed."""
    lf = body.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in lf.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def compute_card_spec_hash(
    *,
    card_id: str,
    domain: str,
    tags: tuple[str, ...],
    applies_to: str | tuple[str, ...],
    priority: GuidancePriority,
    body: str,
) -> str:
    """Compute canonical SHA-256 spec_hash over semantic frontmatter + normalized body."""
    semantic_frontmatter: dict[str, Any] = {
        "applies_to": list(applies_to) if isinstance(applies_to, tuple) else applies_to,
        "domain": domain,
        "id": card_id,
        "priority": str(priority),
        "tags": list(tags),
    }
    canonical_meta = json.dumps(
        semantic_frontmatter,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    normalized_body = normalize_markdown_body(body)
    payload = f"{canonical_meta}\n{normalized_body}".encode()
    return hashlib.sha256(payload).hexdigest()


class GuidanceCardStatus(StrEnum):
    """Lifecycle status of a Guidance Card."""

    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    RETIRED = "retired"


class GuidancePriority(StrEnum):
    """Retrieval precedence tier for a Guidance Card."""

    POLICY = "policy"
    RUNBOOK = "runbook"


class ApprovalAction(StrEnum):
    """Action recorded in the append-only Approval Record ledger."""

    APPROVE = "approve"
    REVOKE = "revoke"


class GuidanceCardFrontmatter(BaseModel):
    """Strict YAML frontmatter schema for guidance/<slug>.md."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...]
    status: GuidanceCardStatus
    applies_to: str | tuple[str, ...] = "*"
    priority: GuidancePriority = GuidancePriority.RUNBOOK
    source_retro: str | None = None

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)

    @field_validator("applies_to")
    @classmethod
    def _check_applies_to(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        return _validate_applies_to(value)

    @field_validator("source_retro")
    @classmethod
    def _check_source_retro(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "source_retro")


class GuidanceCard(BaseModel):
    """Parametric, filter- and time-invariant operating rule authored in guidance/."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...]
    status: GuidanceCardStatus
    applies_to: str | tuple[str, ...] = "*"
    priority: GuidancePriority = GuidancePriority.RUNBOOK
    source_retro: str | None = None
    body: str = ""
    relative_path: str | None = None

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)

    @field_validator("applies_to")
    @classmethod
    def _check_applies_to(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        return _validate_applies_to(value)

    @field_validator("source_retro")
    @classmethod
    def _check_source_retro(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "source_retro")

    @property
    def spec_hash(self) -> str:
        """Canonical SHA-256 digest over semantic frontmatter fields + normalized body."""
        return compute_card_spec_hash(
            card_id=self.id,
            domain=self.domain,
            tags=self.tags,
            applies_to=self.applies_to,
            priority=self.priority,
            body=self.body,
        )


class WorldFactFrontmatter(BaseModel):
    """Strict YAML frontmatter schema for world/<slug>.md."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...] = ()
    source: str | None = None

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)

    @field_validator("source")
    @classmethod
    def _check_source(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "source")


class WorldFact(BaseModel):
    """Verified domain reference truth stored in world/."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...] = ()
    source: str | None = None
    body: str = ""
    relative_path: str | None = None

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)


class IncidentRetroFrontmatter(BaseModel):
    """Strict YAML frontmatter schema for retros/<slug>.md."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...] = ()
    severity: str | None = None
    root_cause: str | None = None
    occurred_at_utc: str | None = None
    related_cards: tuple[str, ...] = ()

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags", "related_cards")
    @classmethod
    def _check_str_tuple(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)

    @field_validator("severity", "root_cause")
    @classmethod
    def _check_optional_str(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("occurred_at_utc")
    @classmethod
    def _check_occurred_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_utc_iso8601(value)


class IncidentRetro(BaseModel):
    """Sanitized post-mortem of a failed agent run stored in retros/."""

    model_config = _STRICT_CONFIG

    id: str
    title: str
    domain: str
    tags: tuple[str, ...] = ()
    severity: str | None = None
    root_cause: str | None = None
    occurred_at_utc: str | None = None
    related_cards: tuple[str, ...] = ()
    body: str = ""
    relative_path: str | None = None

    @field_validator("id", "title", "domain")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags", "related_cards")
    @classmethod
    def _check_str_tuple(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)


class ApprovalRecord(BaseModel):
    """Immutable human sign-off record stored in state/approvals.jsonl."""

    model_config = _STRICT_CONFIG

    card_id: str
    spec_hash: str
    approved_by: str
    approved_at_utc: str
    action: ApprovalAction
    note: str = ""

    @field_validator("card_id", "approved_by")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("spec_hash")
    @classmethod
    def _check_spec_hash(cls, value: str) -> str:
        if not _SHA256_HEX_RE.match(value):
            raise ValueError(f"spec_hash must be a 64-char lowercase hex SHA-256 digest: {value!r}")
        return value

    @field_validator("approved_at_utc")
    @classmethod
    def _check_timestamp(cls, value: str) -> str:
        return _validate_utc_iso8601(value)


class SanitizedTraceEvent(BaseModel):
    """Redacted per-event runtime trace captured by GuidevaultAdkPlugin."""

    model_config = _STRICT_CONFIG

    invocation_id: str
    event_id: str = ""
    author: str = ""
    timestamp: float = 0.0
    text_parts: tuple[str, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_responses: tuple[dict[str, Any], ...] = ()
    is_final_response: bool = False


class CheckVerdict(StrEnum):
    """Per-check evaluation verdict."""

    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    ERROR = "ERROR"


class EvalExitCode(IntEnum):
    """Process exit codes for guidevault evaluation runs."""

    PASS = 0
    FAIL = 1
    ERROR = 2


class InjectedCardRef(BaseModel):
    """Reference to an active Guidance Card injected into a model invocation."""

    model_config = _STRICT_CONFIG

    card_id: str
    spec_hash: str


def _validate_audit_events_invocation_id(
    invocation_id: str,
    audit_events: tuple[dict[str, Any], ...],
) -> None:
    """Fail closed if any audit_events entry carries a different invocation_id."""
    for audit_ev in audit_events:
        ev_inv = audit_ev.get("invocation_id")
        if ev_inv not in (None, "", invocation_id):
            raise ValueError(
                f"AuditEvent belongs to invocation_id {ev_inv!r}, expected {invocation_id!r}."
            )


class CaseRunRecord(BaseModel):
    """Normalized sanitized record of a single agent evaluation case execution."""

    model_config = _STRICT_CONFIG

    eval_id: str
    invocation_id: str
    params: dict[str, Any] = Field(default_factory=_empty_dict)
    user_prompt: str
    injected_cards: tuple[InjectedCardRef, ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_responses: tuple[dict[str, Any], ...] = ()
    final_response: str | None = None
    audit_events: tuple[dict[str, Any], ...] = ()
    session_state_empty: bool | None = None
    session_state_keys: tuple[str, ...] = ()
    session_state_mutated: bool = False

    @model_validator(mode="before")
    @classmethod
    def _reconcile_session_state_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        typed = dict(cast(dict[str, Any], data))
        has_empty = "session_state_empty" in typed
        has_mutated = "session_state_mutated" in typed
        empty_val = typed.get("session_state_empty")
        mutated_val = typed.get("session_state_mutated")
        if has_empty and not has_mutated:
            if empty_val is False:
                typed["session_state_mutated"] = True
        elif has_mutated and not has_empty and mutated_val is True:
            typed["session_state_empty"] = False
        return typed

    @model_validator(mode="after")
    def _validate_session_state_consistency(self) -> CaseRunRecord:
        if self.session_state_keys and self.session_state_empty is not False:
            raise ValueError(
                "session_state_empty must be False when session_state_keys is non-empty."
            )
        if self.session_state_empty is True and self.session_state_mutated is True:
            raise ValueError("session_state_empty=True contradicts session_state_mutated=True.")
        if self.session_state_empty is False and self.session_state_mutated is False:
            raise ValueError("session_state_empty=False contradicts session_state_mutated=False.")
        _validate_audit_events_invocation_id(self.invocation_id, self.audit_events)
        return self


class CheckResult(BaseModel):
    """Result emitted for a single (card_id, eval_id, check_id) evaluation."""

    model_config = _STRICT_CONFIG

    card_id: str
    eval_id: str
    check_id: str
    kind: str
    verdict: CheckVerdict
    message: str = ""
    details: dict[str, Any] = Field(default_factory=_empty_dict)


class ReviewNoteFrontmatter(BaseModel):
    """Strict YAML frontmatter schema for inbox/<slug>.md Review Notes."""

    model_config = _STRICT_CONFIG

    note_type: Literal["review_note"]
    trace_id: str
    target_card_id: str
    title: str
    domain: str
    tags: tuple[str, ...]
    status: GuidanceCardStatus
    prompt_template: str
    applies_to: str | tuple[str, ...] = "*"
    priority: GuidancePriority = GuidancePriority.RUNBOOK
    source_retro: str | None = None
    trace_html: str | None = None
    sweep_profile: str | None = None

    @field_validator("trace_id", "target_card_id", "title", "domain", "prompt_template")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tags")
    @classmethod
    def _check_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _validate_tags(value)

    @field_validator("applies_to")
    @classmethod
    def _check_applies_to(cls, value: str | tuple[str, ...]) -> str | tuple[str, ...]:
        return _validate_applies_to(value)

    @field_validator("source_retro", "sweep_profile")
    @classmethod
    def _check_optional_str(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("trace_html")
    @classmethod
    def _check_trace_html(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_trace_html_relpath(value)


class ReviewNoteSection(BaseModel):
    """Single parsed section from a 5-section Obsidian Review Note."""

    model_config = _STRICT_CONFIG

    heading: str
    content: str
    start_line: int
    content_start_line: int
    end_line: int

    @property
    def has_substantive_content(self) -> bool:
        """Return True when section contains non-comment, non-placeholder content."""
        return _section_has_substantive_content(self.content)

    @property
    def has_substantive_check_content(self) -> bool:
        """Return True when section contains substantive content excluding Sweep Profiles."""
        return _section_has_substantive_content(self.content, exclude_sweep_profiles=True)


class ReviewNoteSections(BaseModel):
    """Ordered 5-section structure of an Obsidian Review Note."""

    model_config = _STRICT_CONFIG

    what_went_wrong: ReviewNoteSection
    general_rule: ReviewNoteSection
    property_invariants: ReviewNoteSection
    dynamic_oracle: ReviewNoteSection
    human_sign_off: ReviewNoteSection


class ReviewNote(BaseModel):
    """Plain-English 5-section Obsidian Review Note stored in inbox/."""

    model_config = _STRICT_CONFIG

    frontmatter: ReviewNoteFrontmatter
    sections: ReviewNoteSections
    body: str = ""
    relative_path: str | None = None
    _vault_root: Path | None = PrivateAttr(default=None)

    def bind_vault_root(self, vault_root: Path) -> None:
        """Attach resolved vault_root metadata for disk-backed validation helpers."""
        self._vault_root = vault_root.resolve()

    @property
    def bound_vault_root(self) -> Path | None:
        """Return the resolved vault_root if loaded from disk, else None."""
        return self._vault_root

    @property
    def has_minimum_checks(self) -> bool:
        """Return True when >= 1 Property Invariant (Sec 3) or Dynamic Oracle (Sec 4) exists."""
        return (
            self.sections.property_invariants.has_substantive_check_content
            or self.sections.dynamic_oracle.has_substantive_check_content
        )

    @property
    def has_general_rule(self) -> bool:
        """Return True when Section 2 (General rule) has substantive rule text."""
        return self.sections.general_rule.has_substantive_check_content

    @property
    def is_promotion_ready(self) -> bool:
        """Return True when Section 2 is non-empty and minimum check rule is satisfied."""
        return self.has_general_rule and self.has_minimum_checks


class InvocationTrace(BaseModel):
    """Persisted, sanitized trace record for a single agent invocation in state/traces/."""

    model_config = _STRICT_CONFIG

    invocation_id: str
    user_prompt: str = ""
    agent_name: str = ""
    domain: str = "general"
    matched_cards: tuple[InjectedCardRef, ...] = ()
    missing_card_ids: tuple[str, ...] = ()
    guidance_block: str = ""
    events: tuple[SanitizedTraceEvent, ...] = ()
    audit_events: tuple[dict[str, Any], ...] = ()
    session_state_empty: bool | None = None
    session_state_keys: tuple[str, ...] = ()
    defect_summary: str = ""
    final_response: str | None = None
    recorded_at_utc: str | None = None

    @field_validator("invocation_id")
    @classmethod
    def _check_invocation_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "invocation_id")

    @field_validator("recorded_at_utc")
    @classmethod
    def _check_recorded_at(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_utc_iso8601(value)

    @model_validator(mode="after")
    def _check_invocation_and_state_consistency(self) -> InvocationTrace:
        if self.session_state_keys and self.session_state_empty is not False:
            raise ValueError(
                "session_state_empty must be False when session_state_keys is non-empty."
            )
        for ev in self.events:
            if ev.invocation_id != self.invocation_id:
                raise ValueError(
                    f"Callback event {ev.event_id!r} belongs to invocation_id "
                    f"{ev.invocation_id!r}, expected {self.invocation_id!r}."
                )
        _validate_audit_events_invocation_id(self.invocation_id, self.audit_events)
        return self


class SweepSlice(BaseModel):
    """Single synthetic parameter slice within a Sweep Profile."""

    model_config = _STRICT_CONFIG

    slice_id: str
    params: dict[str, Any] = Field(default_factory=_empty_dict)

    @field_validator("slice_id")
    @classmethod
    def _check_slice_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "slice_id")


class SweepProfile(BaseModel):
    """Named collection of synthetic parameter slices for multi-slice evaluation."""

    model_config = _STRICT_CONFIG

    name: str
    description: str = ""
    slices: tuple[SweepSlice, ...] = ()

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        return _require_non_empty_str(value, "name")

    @model_validator(mode="after")
    def _check_unique_slices(self) -> SweepProfile:
        seen: set[str] = set()
        for item in self.slices:
            if item.slice_id in seen:
                raise ValueError(f"Duplicate slice_id {item.slice_id!r} in SweepProfile.")
            seen.add(item.slice_id)
        return self


class PropertyInvariantSpec(BaseModel):
    """Compiled Property Invariant entry in evalsets/<card_id>.checks.json."""

    model_config = _STRICT_CONFIG

    id: str
    label: str
    kind: str
    params: dict[str, Any] = Field(default_factory=_empty_dict)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "invariant id")

    @field_validator("label", "kind")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))


class DynamicOracleSpec(BaseModel):
    """Compiled Dynamic Oracle specification in evalsets/<card_id>.checks.json."""

    model_config = _STRICT_CONFIG

    kind: str
    comparison: str = "exact_ordered"
    tolerance: float = 1e-6
    spec: dict[str, Any] = Field(default_factory=_empty_dict)

    @field_validator("kind", "comparison")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("tolerance", mode="before")
    @classmethod
    def _reject_bool_tolerance(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"tolerance must be a finite float >= 0.0, not bool ({value!r})")
        return value

    @field_validator("tolerance")
    @classmethod
    def _check_tolerance(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"tolerance must be a finite float >= 0.0, got {value!r}")
        return float(value)


class CompiledEvalCaseSpec(BaseModel):
    """Single compiled slice case in evalsets/<card_id>.checks.json."""

    model_config = _STRICT_CONFIG

    eval_id: str
    slice_id: str
    params: dict[str, Any] = Field(default_factory=_empty_dict)
    user_prompt: str

    @field_validator("eval_id", "slice_id")
    @classmethod
    def _check_ids(cls, value: str, info: Any) -> str:
        return validate_safe_identifier(value, str(info.field_name))

    @field_validator("user_prompt")
    @classmethod
    def _check_prompt(cls, value: str) -> str:
        return _require_non_empty_str(value, "user_prompt")


class ChecksSpec(BaseModel):
    """Strict canonical spec emitted to evalsets/<card_id>.checks.json."""

    model_config = _STRICT_CONFIG

    schema_version: Literal["1.0"] = "1.0"
    card_id: str
    card_spec_hash: str
    domain: str
    eval_set_id: str
    prompt_template: str
    sweep_profile: str | None = None
    source_review_notes: tuple[str, ...] = ()
    property_invariants: tuple[PropertyInvariantSpec, ...] = ()
    dynamic_oracle: DynamicOracleSpec | None = None
    cases: tuple[CompiledEvalCaseSpec, ...] = ()

    @field_validator("card_id", "eval_set_id")
    @classmethod
    def _check_safe_ids(cls, value: str, info: Any) -> str:
        return validate_safe_identifier(value, str(info.field_name))

    @field_validator("domain", "prompt_template")
    @classmethod
    def _check_non_empty(cls, value: str, info: Any) -> str:
        return _require_non_empty_str(value, str(info.field_name))

    @field_validator("card_spec_hash")
    @classmethod
    def _check_hash(cls, value: str) -> str:
        if not _SHA256_HEX_RE.match(value):
            raise ValueError(
                f"card_spec_hash must be a 64-char lowercase hex SHA-256 digest: {value!r}"
            )
        return value

    @field_validator("sweep_profile")
    @classmethod
    def _check_sweep(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, "sweep_profile")

    @model_validator(mode="after")
    def _check_uniqueness_and_cases(self) -> ChecksSpec:
        seen_inv: set[str] = set()
        self_guidance_checks: list[PropertyInvariantSpec] = []
        for inv in self.property_invariants:
            if inv.id in seen_inv:
                raise ValueError(f"Duplicate Property Invariant id {inv.id!r} in ChecksSpec.")
            seen_inv.add(inv.id)
            if (
                inv.kind == "core.guidance_injected"
                and str(inv.params.get("card_id", "")).strip() == self.card_id
            ):
                self_guidance_checks.append(inv)
        if len(self_guidance_checks) > 1:
            raise ValueError(
                f"ChecksSpec for {self.card_id!r} must not declare duplicate "
                "self-targeted 'core.guidance_injected' invariants."
            )
        if not self.cases:
            raise ValueError("ChecksSpec must contain at least one compiled evaluation case.")
        seen_cases: set[str] = set()
        for case in self.cases:
            if case.eval_id in seen_cases:
                raise ValueError(f"Duplicate eval_id {case.eval_id!r} in ChecksSpec.")
            seen_cases.add(case.eval_id)
        return self


class EvalReport(BaseModel):
    """Structured report emitted by guidevault eval."""

    model_config = _STRICT_CONFIG

    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    card_ids: tuple[str, ...]
    driver: Literal["traces", "app", "target"]
    exit_code: EvalExitCode
    passed: int
    failed: int
    errored: int
    results: tuple[CheckResult, ...] = ()

    @field_validator("run_id")
    @classmethod
    def _check_run_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "run_id")


__all__ = [
    "ApprovalAction",
    "ApprovalRecord",
    "CaseRunRecord",
    "CheckResult",
    "CheckVerdict",
    "ChecksSpec",
    "CompiledEvalCaseSpec",
    "DynamicOracleSpec",
    "EvalExitCode",
    "EvalReport",
    "GuidanceCard",
    "GuidanceCardFrontmatter",
    "GuidanceCardStatus",
    "GuidancePriority",
    "IncidentRetro",
    "IncidentRetroFrontmatter",
    "InjectedCardRef",
    "InvocationTrace",
    "PropertyInvariantSpec",
    "ReviewNote",
    "ReviewNoteFrontmatter",
    "ReviewNoteSection",
    "ReviewNoteSections",
    "SanitizedTraceEvent",
    "SweepProfile",
    "SweepSlice",
    "WorldFact",
    "WorldFactFrontmatter",
    "compute_card_spec_hash",
    "is_sweep_profile_yaml_mapping",
    "normalize_markdown_body",
    "validate_safe_identifier",
    "validate_trace_html_relpath",
]
