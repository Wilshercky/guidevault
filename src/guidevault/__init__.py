"""Domain-agnostic Guidance Vault, ADK adapter, and SME evaluation companion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from guidevault.errors import (
    GuidevaultError,
    MissingDomainPackError,
    MissingSweepParamError,
    StaleEvalSpecError,
    TamperOrUnapprovedError,
    UnknownCheckKindError,
)
from guidevault.lint import LintReport, LintSeverity, LintViolation, lint_vault
from guidevault.models import (
    ApprovalAction,
    ApprovalRecord,
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    EvalExitCode,
    GuidanceCard,
    GuidanceCardFrontmatter,
    GuidanceCardStatus,
    GuidancePriority,
    IncidentRetro,
    IncidentRetroFrontmatter,
    InjectedCardRef,
    InvocationTrace,
    ReviewNote,
    ReviewNoteFrontmatter,
    ReviewNoteSection,
    ReviewNoteSections,
    SanitizedTraceEvent,
    SweepProfile,
    SweepSlice,
    WorldFact,
    WorldFactFrontmatter,
    compute_card_spec_hash,
    normalize_markdown_body,
)
from guidevault.registry import (
    DomainPack,
    DomainPackRegistry,
    DynamicOracleRunner,
    InvariantChecker,
)
from guidevault.retriever import (
    DEFAULT_CHAR_BUDGET,
    DEFAULT_TOP_K,
    GUIDANCE_BLOCK_END,
    GUIDANCE_BLOCK_START,
    RetrievalResult,
    RetrievedCard,
    retrieve_from_vault,
    retrieve_guidance,
)
from guidevault.review_note import (
    REVIEW_NOTE_HEADINGS,
    load_review_note_file,
    load_review_notes,
    parse_review_note,
    parse_review_note_sections,
    seed_review_note_markdown,
    validate_minimum_checks,
    validate_promotion_readiness,
)
from guidevault.trace import (
    STATIC_TRACE_CSP,
    TRACES_JSONL_REL_PATH,
    TRACES_REL_DIR,
    TraceReviewResult,
    load_invocation_trace,
    render_trace_html,
    review_invocation_trace,
    sanitize_invocation_trace,
    sanitize_trace_text,
    sanitize_trace_value,
    save_invocation_trace,
)
from guidevault.vault import (
    APPROVALS_REL_PATH,
    VAULT_FOLDERS,
    VAULT_RULES_FILENAME,
    append_approval,
    compute_spec_hash,
    ensure_within_vault,
    init_vault,
    latest_approvals,
    load_approvals,
    load_guidance_cards,
    load_incident_retros,
    load_verified_active_cards,
    load_world_facts,
    verify_active_cards,
)

if TYPE_CHECKING:
    from guidevault.adk_plugin import GuidevaultAdkPlugin

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:
    """Lazily expose ADK adapter symbols without eagerly importing google-adk."""
    if name == "GuidevaultAdkPlugin":
        from guidevault.adk_plugin import GuidevaultAdkPlugin

        return GuidevaultAdkPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "APPROVALS_REL_PATH",
    "DEFAULT_CHAR_BUDGET",
    "DEFAULT_TOP_K",
    "GUIDANCE_BLOCK_END",
    "GUIDANCE_BLOCK_START",
    "REVIEW_NOTE_HEADINGS",
    "STATIC_TRACE_CSP",
    "TRACES_JSONL_REL_PATH",
    "TRACES_REL_DIR",
    "VAULT_FOLDERS",
    "VAULT_RULES_FILENAME",
    "ApprovalAction",
    "ApprovalRecord",
    "CaseRunRecord",
    "CheckResult",
    "CheckVerdict",
    "DomainPack",
    "DomainPackRegistry",
    "DynamicOracleRunner",
    "EvalExitCode",
    "GuidanceCard",
    "GuidanceCardFrontmatter",
    "GuidanceCardStatus",
    "GuidancePriority",
    "GuidevaultAdkPlugin",
    "GuidevaultError",
    "IncidentRetro",
    "IncidentRetroFrontmatter",
    "InjectedCardRef",
    "InvariantChecker",
    "InvocationTrace",
    "LintReport",
    "LintSeverity",
    "LintViolation",
    "MissingDomainPackError",
    "MissingSweepParamError",
    "RetrievalResult",
    "RetrievedCard",
    "ReviewNote",
    "ReviewNoteFrontmatter",
    "ReviewNoteSection",
    "ReviewNoteSections",
    "SanitizedTraceEvent",
    "StaleEvalSpecError",
    "SweepProfile",
    "SweepSlice",
    "TamperOrUnapprovedError",
    "TraceReviewResult",
    "UnknownCheckKindError",
    "WorldFact",
    "WorldFactFrontmatter",
    "__version__",
    "append_approval",
    "compute_card_spec_hash",
    "compute_spec_hash",
    "ensure_within_vault",
    "init_vault",
    "latest_approvals",
    "lint_vault",
    "load_approvals",
    "load_guidance_cards",
    "load_incident_retros",
    "load_invocation_trace",
    "load_review_note_file",
    "load_review_notes",
    "load_verified_active_cards",
    "load_world_facts",
    "normalize_markdown_body",
    "parse_review_note",
    "parse_review_note_sections",
    "render_trace_html",
    "retrieve_from_vault",
    "retrieve_guidance",
    "review_invocation_trace",
    "sanitize_invocation_trace",
    "sanitize_trace_text",
    "sanitize_trace_value",
    "save_invocation_trace",
    "seed_review_note_markdown",
    "validate_minimum_checks",
    "validate_promotion_readiness",
    "verify_active_cards",
]
