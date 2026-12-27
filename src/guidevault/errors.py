"""Fail-closed exception hierarchy for guidevault."""

from __future__ import annotations

from typing import ClassVar


class GuidevaultError(Exception):
    """Base exception carrying an explicit machine-readable error code."""

    code: ClassVar[str] = "GUIDEVAULT_ERROR"

    def __init__(self, message: str) -> None:
        super().__init__(f"[{self.code}] {message}")
        self.message = message


class TamperOrUnapprovedError(GuidevaultError):
    """Raised when an active Guidance Card lacks a matching approval hash."""

    code: ClassVar[str] = "TAMPER_OR_UNAPPROVED"


class StaleEvalSpecError(GuidevaultError):
    """Raised when compiled checks.json hash diverges from the latest active approval."""

    code: ClassVar[str] = "STALE_EVAL_SPEC"


class MissingSweepParamError(GuidevaultError):
    """Raised when a template or oracle placeholder is missing from a Sweep Profile slice."""

    code: ClassVar[str] = "MISSING_SWEEP_PARAM"


class UnknownCheckKindError(GuidevaultError):
    """Raised when a Property Invariant or Dynamic Oracle kind is not registered."""

    code: ClassVar[str] = "UNKNOWN_CHECK_KIND"


class MissingDomainPackError(GuidevaultError):
    """Raised when a required Domain Pack or its optional dependencies are unavailable."""

    code: ClassVar[str] = "MISSING_DOMAIN_PACK"


__all__ = [
    "GuidevaultError",
    "MissingDomainPackError",
    "MissingSweepParamError",
    "StaleEvalSpecError",
    "TamperOrUnapprovedError",
    "UnknownCheckKindError",
]
