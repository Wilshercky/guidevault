"""Strict Pydantic v2 core models for guidevault."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _empty_dict() -> dict[str, Any]:
    return {}


def _require_non_empty_str(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return stripped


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
    session_state_mutated: bool = False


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


class SweepSlice(BaseModel):
    """Single synthetic parameter slice within a Sweep Profile."""

    model_config = _STRICT_CONFIG

    slice_id: str
    params: dict[str, Any] = Field(default_factory=_empty_dict)


class SweepProfile(BaseModel):
    """Named collection of synthetic parameter slices for multi-slice evaluation."""

    model_config = _STRICT_CONFIG

    name: str
    description: str = ""
    slices: tuple[SweepSlice, ...] = ()


__all__ = [
    "ApprovalAction",
    "ApprovalRecord",
    "CaseRunRecord",
    "CheckResult",
    "CheckVerdict",
    "EvalExitCode",
    "GuidanceCard",
    "GuidanceCardFrontmatter",
    "GuidanceCardStatus",
    "GuidancePriority",
    "IncidentRetro",
    "IncidentRetroFrontmatter",
    "InjectedCardRef",
    "SanitizedTraceEvent",
    "SweepProfile",
    "SweepSlice",
    "WorldFact",
    "WorldFactFrontmatter",
    "compute_card_spec_hash",
    "normalize_markdown_body",
]
