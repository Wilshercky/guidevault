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


class PathFenceViolationError(GuidevaultError):
    """Raised when a path or identifier violates the vault path/symlink fence."""

    code: ClassVar[str] = "PATH_FENCE_VIOLATION"


class ReviewNoteFormatError(GuidevaultError):
    """Raised when a Review Note violates frontmatter or 5-section Markdown structure."""

    code: ClassVar[str] = "REVIEW_NOTE_FORMAT"


class ReviewNoteValidationError(GuidevaultError):
    """Raised when a Review Note fails minimum-check, reference, or promotion validation."""

    code: ClassVar[str] = "REVIEW_NOTE_VALIDATION"


class TraceNotFoundError(GuidevaultError):
    """Raised when an invocation_id is missing or unobserved in runtime or trace storage."""

    code: ClassVar[str] = "TRACE_NOT_FOUND"


class TraceCorruptError(GuidevaultError):
    """Raised when a persisted trace record is malformed or mixes invocation IDs."""

    code: ClassVar[str] = "TRACE_CORRUPT"


class TraceReviewOutputExistsError(GuidevaultError):
    """Raised when trace review would overwrite an existing inbox/ Review Note without overwrite."""

    code: ClassVar[str] = "TRACE_REVIEW_OUTPUT_EXISTS"


class CompileError(GuidevaultError):
    """Raised when Review Note or evalset compilation fails closed."""

    code: ClassVar[str] = "COMPILE_ERROR"


class PromoteError(GuidevaultError):
    """Raised when human-gated Review Note promotion fails pre-flight validation."""

    code: ClassVar[str] = "PROMOTE_ERROR"


class EvalRuntimeError(GuidevaultError):
    """Raised when evaluation execution, driver loading, or reporting fails closed."""

    code: ClassVar[str] = "EVAL_RUNTIME_ERROR"


__all__ = [
    "CompileError",
    "EvalRuntimeError",
    "GuidevaultError",
    "MissingDomainPackError",
    "MissingSweepParamError",
    "PathFenceViolationError",
    "PromoteError",
    "ReviewNoteFormatError",
    "ReviewNoteValidationError",
    "StaleEvalSpecError",
    "TamperOrUnapprovedError",
    "TraceCorruptError",
    "TraceNotFoundError",
    "TraceReviewOutputExistsError",
    "UnknownCheckKindError",
]
