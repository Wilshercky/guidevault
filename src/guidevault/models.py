"""Strict Pydantic v2 core models for guidevault."""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")


def _empty_dict() -> dict[str, Any]:
    return {}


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
    "CaseRunRecord",
    "CheckResult",
    "CheckVerdict",
    "EvalExitCode",
    "InjectedCardRef",
    "SweepProfile",
    "SweepSlice",
]
