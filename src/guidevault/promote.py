"""Human-gated atomic Review Note promotion into guidance/, retros/, ledger & evalsets/."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from guidevault.compiler import (
    AUTO_GUIDANCE_INVARIANT_ID,
    atomic_write_text,
    build_compiled_artifacts,
    extract_fenced_blocks,
    load_archived_inline_sweep_profiles,
    load_checks_spec,
    parse_review_note_invariants,
    parse_review_note_oracle,
    resolve_sweep_profile,
    try_parse_sweep_profile_block,
)
from guidevault.errors import (
    GuidevaultError,
    PathFenceViolationError,
    PromoteError,
    ReviewNoteFormatError,
    ReviewNoteValidationError,
)
from guidevault.lint import lint_vault, scan_parametric_text
from guidevault.models import (
    ApprovalAction,
    ApprovalRecord,
    ChecksSpec,
    DynamicOracleSpec,
    GuidanceCard,
    GuidanceCardStatus,
    PropertyInvariantSpec,
    ReviewNote,
    SweepProfile,
    normalize_markdown_body,
    validate_safe_identifier,
)
from guidevault.registry import DomainPackRegistry
from guidevault.review_note import (
    load_review_note_file,
    validate_promotion_readiness,
    validate_review_note_relpath_on_disk,
)
from guidevault.trace import sanitize_trace_text
from guidevault.vault import (
    append_approval,
    ensure_within_vault,
    load_guidance_cards,
    load_incident_retros,
    load_world_facts,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_UNCHECKED_BOX_RE = re.compile(r"^\s*(?:(?:[-*+]|\d+[.)])\s+)?\[\s\]", re.MULTILINE)
_BARE_UNCHECKED_BOX_RE = re.compile(r"^\[\s\]")
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")
_CHECKED_BOX_PREFIX_RE = re.compile(r"^\[[xX]\]\s*")
_MD_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_MD_ITALIC_STAR_RE = re.compile(r"\*([^*]+?)\*")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_([^_]+?)_(?!\w)")
_EMPTY_REVIEWER_RE = re.compile(r"^reviewer\s*:\s*$", re.IGNORECASE)
_REVIEWER_KV_RE = re.compile(r"^reviewer\s*:\s*(.+)$", re.IGNORECASE)
_PLACEHOLDER_REVIEWER_TOKENS: frozenset[str] = frozenset(
    {
        "@reviewer",
        "reviewer",
        "todo",
        "tbd",
        "n/a",
        "na",
        "none",
        "pending",
        "placeholder",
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
    "placeholder ",
    "pending:",
    "pending ",
    "n/a:",
    "none:",
)


class PromoteResult(BaseModel):
    """Structured result emitted after atomic human-gated promotion succeeds."""

    model_config = _STRICT_CONFIG

    card_id: str
    card_spec_hash: str
    card_relpath: str
    retro_id: str
    retro_relpath: str
    evalset_relpath: str
    checks_relpath: str
    processed_note_relpath: str
    approval_record: ApprovalRecord


def _strip_markdown_emphasis(text: str) -> str:
    """Strip inline Markdown emphasis (** / __ / * / _ / backticks) preserving identifier '_'."""
    current = text
    while True:
        updated = current.replace("`", "")
        updated = _MD_BOLD_STAR_RE.sub(r"\1", updated)
        updated = _MD_BOLD_UNDER_RE.sub(r"\1", updated)
        updated = _MD_ITALIC_STAR_RE.sub(r"\1", updated)
        updated = _MD_ITALIC_UNDER_RE.sub(r"\1", updated)
        updated = updated.strip()
        if updated == current:
            return current
        current = updated


def _normalize_signoff_line(raw_line: str) -> str:
    text = raw_line.strip()
    while True:
        updated = _LIST_PREFIX_RE.sub("", text, count=1).strip()
        updated = _strip_markdown_emphasis(updated)
        updated = _CHECKED_BOX_PREFIX_RE.sub("", updated, count=1).strip()
        if updated == text:
            break
        text = updated
    if text in {"-", "*", "+"}:
        return ""
    return text


def _is_signoff_placeholder(text: str) -> bool:
    cleaned = _strip_markdown_emphasis(text)
    if not cleaned:
        return True
    lowered = cleaned.lower().rstrip(".:;!")
    if lowered in _PLACEHOLDER_REVIEWER_TOKENS:
        return True
    return cleaned.lower().startswith(_PLACEHOLDER_PREFIXES)


def _validate_section5_sign_off(note: ReviewNote) -> None:
    loc = note.relative_path or note.frontmatter.target_card_id
    sec5 = note.sections.human_sign_off
    without_comments = re.sub(r"<!--.*?-->", "", sec5.content, flags=re.DOTALL)
    if _UNCHECKED_BOX_RE.search(without_comments):
        raise PromoteError(
            f"{loc}: Section 5 (Human sign-off) still has unchecked checklist items ('[ ]')."
        )

    substantive_lines = 0
    for raw_line in without_comments.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        normalized = _normalize_signoff_line(raw_line)
        if not normalized:
            continue
        if _BARE_UNCHECKED_BOX_RE.match(normalized):
            raise PromoteError(
                f"{loc}: Section 5 (Human sign-off) still has unchecked checklist items ('[ ]')."
            )
        if _EMPTY_REVIEWER_RE.match(normalized):
            raise PromoteError(
                f"{loc}: Section 5 (Human sign-off) contains an empty Reviewer label."
            )
        kv_match = _REVIEWER_KV_RE.match(normalized)
        if kv_match is not None:
            reviewer_val = kv_match.group(1)
            if _is_signoff_placeholder(reviewer_val):
                raise PromoteError(
                    f"{loc}: Section 5 (Human sign-off) contains placeholder reviewer "
                    f"{reviewer_val.strip()!r}."
                )
            substantive_lines += 1
            continue
        if _is_signoff_placeholder(normalized):
            raise PromoteError(
                f"{loc}: Section 5 (Human sign-off) contains placeholder text {normalized!r}."
            )
        substantive_lines += 1

    if substantive_lines == 0:
        raise PromoteError(
            f"{loc}: Section 5 (Human sign-off) must contain substantive reviewer sign-off."
        )


def _validate_destination_dirs_preflight(vault_root: Path) -> None:
    """Verify every promote destination directory is absent or a real non-symlink directory."""
    for rel_dir in ("guidance", "retros", "evalsets", "state", "inbox", "inbox/processed"):
        target = validate_review_note_relpath_on_disk(
            vault_root,
            rel_dir,
            field_name=rel_dir,
            require_traces_html=False,
        )
        if target.exists() and not target.is_dir():
            raise PromoteError(
                f"Destination directory {rel_dir!r} is blocked by a non-directory entry."
            )


def _resolve_unprocessed_inbox_note(vault_root: Path, note_path: Path | str) -> Path:
    root_resolved = vault_root.resolve()
    raw = Path(note_path)
    candidate = raw if raw.is_absolute() else (root_resolved / raw)
    try:
        resolved = ensure_within_vault(root_resolved, candidate)
    except GuidevaultError as exc:
        raise PathFenceViolationError(exc.message) from exc

    rel = resolved.relative_to(root_resolved).as_posix()
    posix = PurePosixPath(rel)
    if not posix.parts or posix.parts[0] != "inbox":
        raise PathFenceViolationError(
            f"Path fence violation: promote input {rel!r} must reside inside inbox/."
        )
    if len(posix.parts) >= 2 and posix.parts[1] == "processed":
        raise PromoteError(
            f"{rel}: Review Note is already under inbox/processed/ and cannot be re-promoted."
        )
    validate_review_note_relpath_on_disk(
        root_resolved,
        rel,
        field_name="review_note",
        require_traces_html=False,
    )
    if not resolved.is_file():
        raise PromoteError(f"Review Note file {rel!r} does not exist.")
    return resolved


def _extract_inline_sweeps(note: ReviewNote) -> tuple[SweepProfile, ...]:
    loc = note.relative_path or note.frontmatter.target_card_id
    found: list[SweepProfile] = []
    for label, text in (
        ("Section 3", note.sections.property_invariants.content),
        ("Section 4", note.sections.dynamic_oracle.content),
    ):
        for block in extract_fenced_blocks(text, source_label=f"{loc} {label}"):
            profile = try_parse_sweep_profile_block(block, source_label=f"{loc} {label}")
            if profile is not None:
                found.append(profile)
    return tuple(found)


def _derive_unique_retro_id(
    vault_root: Path,
    trace_id: str,
    existing_ids: set[str],
) -> tuple[str, Path]:
    base_raw = f"retro_{trace_id}"
    if len(base_raw) > 120:
        digest = hashlib.sha256(trace_id.encode("utf-8")).hexdigest()[:10]
        base = f"retro_{trace_id[:100]}_{digest}"
    else:
        base = base_raw
    base = validate_safe_identifier(base, "retro_id")

    counter = 1
    while True:
        candidate_id = base if counter == 1 else f"{base}_{counter}"
        if len(candidate_id) > 128:
            digest = hashlib.sha256(f"{trace_id}:{counter}".encode()).hexdigest()[:12]
            candidate_id = f"retro_{digest}_{counter}"
        rel = f"retros/{candidate_id}.md"
        target = validate_review_note_relpath_on_disk(
            vault_root,
            rel,
            field_name="retro",
            require_traces_html=False,
        )
        if candidate_id not in existing_ids and not target.exists():
            return candidate_id, target
        counter += 1


def _derive_unique_processed_path(vault_root: Path, note_path: Path) -> tuple[str, Path]:
    stem = validate_safe_identifier(note_path.stem, "review_note_slug")
    counter = 1
    while True:
        filename = f"{stem}.md" if counter == 1 else f"{stem}_{counter}.md"
        rel = f"inbox/processed/{filename}"
        target = validate_review_note_relpath_on_disk(
            vault_root,
            rel,
            field_name="processed_note",
            require_traces_html=False,
        )
        if not target.exists():
            return rel, target
        counter += 1


def _render_guidance_card_markdown(card: GuidanceCard) -> str:
    fm_dict: dict[str, Any] = {
        "id": card.id,
        "title": card.title,
        "domain": card.domain,
        "tags": list(card.tags),
        "status": str(card.status),
        "applies_to": (
            list(card.applies_to) if isinstance(card.applies_to, tuple) else card.applies_to
        ),
        "priority": str(card.priority),
    }
    if card.source_retro is not None:
        fm_dict["source_retro"] = card.source_retro
    fm_yaml = yaml.safe_dump(
        fm_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")
    body = normalize_markdown_body(card.body)
    return f"---\n{fm_yaml}\n---\n{body}\n"


def _render_incident_retro_markdown(
    *,
    retro_id: str,
    note: ReviewNote,
    sanitized_sec1: str,
    occurred_at_utc: str,
) -> str:
    fm_dict: dict[str, Any] = {
        "id": retro_id,
        "title": f"Incident Retro: {note.frontmatter.title}",
        "domain": note.frontmatter.domain,
        "tags": list(note.frontmatter.tags),
        "occurred_at_utc": occurred_at_utc,
        "related_cards": [note.frontmatter.target_card_id],
    }
    fm_yaml = yaml.safe_dump(
        fm_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")
    body = normalize_markdown_body(sanitized_sec1) or "Sanitized failure post-mortem."
    return f"---\n{fm_yaml}\n---\n{body}\n"


def _merge_invariants(
    existing: Sequence[PropertyInvariantSpec],
    incoming: Sequence[PropertyInvariantSpec],
    *,
    replace_checks: bool,
) -> tuple[PropertyInvariantSpec, ...]:
    if replace_checks:
        return tuple(inv for inv in incoming if inv.id != AUTO_GUIDANCE_INVARIANT_ID)

    ordered_ids: list[str] = []
    by_id: dict[str, PropertyInvariantSpec] = {}
    for inv in existing:
        if inv.id == AUTO_GUIDANCE_INVARIANT_ID:
            continue
        ordered_ids.append(inv.id)
        by_id[inv.id] = inv
    for inv in incoming:
        if inv.id == AUTO_GUIDANCE_INVARIANT_ID:
            continue
        if inv.id not in by_id:
            ordered_ids.append(inv.id)
        by_id[inv.id] = inv
    return tuple(by_id[inv_id] for inv_id in ordered_ids)


def promote_review_note(
    vault_root: Path | str,
    note_path: Path | str,
    *,
    approved_by: str,
    note: str = "",
    replace_checks: bool = False,
    registry: DomainPackRegistry | None = None,
    extra_denylist: Sequence[str] = (),
) -> PromoteResult:
    """Sole human-gated transition from inbox/ Review Note into active Guidance Vault state.

    Runs all pre-flight gates (path fence, explicit file refs, Section 5 sign-off, >= 1
    structured invariant/oracle, Sweep Profile & placeholder verification, and Guards #1-#5)
    BEFORE performing any filesystem write.
    """
    reviewer = approved_by.strip()
    if not reviewer:
        raise PromoteError("--by reviewer identifier must be non-empty.")

    root_resolved = Path(vault_root).resolve()
    if not root_resolved.is_dir():
        raise PromoteError(f"Vault root directory does not exist: {root_resolved}")

    # 1. Path fence on input Review Note and destination directories (must be real dirs)
    resolved_note_path = _resolve_unprocessed_inbox_note(root_resolved, note_path)
    _validate_destination_dirs_preflight(root_resolved)

    # 2. Load, parse, and verify promotion readiness + explicit file refs
    try:
        review_note = load_review_note_file(root_resolved, resolved_note_path)
        validate_promotion_readiness(review_note, vault_root=root_resolved)
    except (ReviewNoteFormatError, ReviewNoteValidationError) as exc:
        raise PromoteError(exc.message) from exc

    fm = review_note.frontmatter
    try:
        target_card_id = validate_safe_identifier(fm.target_card_id, "target_card_id")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

    # 3. Section 5 substantive human sign-off check
    _validate_section5_sign_off(review_note)

    # 4. Structured Section 3 invariants + Section 4 oracle + >= 1 structured check gate
    incoming_invariants = parse_review_note_invariants(review_note)
    incoming_oracle = parse_review_note_oracle(review_note)
    if not incoming_invariants and incoming_oracle is None:
        raise PromoteError(
            f"{review_note.relative_path}: Promotion requires >= 1 structured Property Invariant "
            "(Section 3 `yaml invariants`) or Dynamic Oracle (Section 4 `yaml oracle`)."
        )

    effective_registry = registry if registry is not None else DomainPackRegistry()

    # 5. Load existing ChecksSpec (if amending an existing card)
    existing_checks: ChecksSpec | None = None
    existing_checks_path = validate_review_note_relpath_on_disk(
        root_resolved,
        f"evalsets/{target_card_id}.checks.json",
        field_name="checks.json",
        require_traces_html=False,
    )
    if existing_checks_path.exists() or existing_checks_path.is_symlink():
        existing_checks = load_checks_spec(root_resolved, target_card_id)

    merged_invariants = _merge_invariants(
        existing_checks.property_invariants if existing_checks is not None else (),
        incoming_invariants,
        replace_checks=replace_checks,
    )
    effective_oracle: DynamicOracleSpec | None
    if replace_checks:
        effective_oracle = incoming_oracle
    else:
        effective_oracle = (
            incoming_oracle
            if incoming_oracle is not None
            else (existing_checks.dynamic_oracle if existing_checks is not None else None)
        )

    # 6. Resolve Sweep Profile & verify all placeholders across prompt_template and oracle
    inline_sweeps = _extract_inline_sweeps(review_note)
    same_domain = existing_checks is not None and fm.domain == existing_checks.domain
    inherited_sweep_name = (
        existing_checks.sweep_profile
        if (same_domain and existing_checks is not None and not inline_sweeps)
        else None
    )
    effective_sweep_name = (
        fm.sweep_profile if fm.sweep_profile is not None else inherited_sweep_name
    )
    can_fallback_inline = (
        same_domain
        and existing_checks is not None
        and not inline_sweeps
        and fm.sweep_profile is None
        and existing_checks.sweep_profile is None
    )
    archived_inline_sweeps: tuple[SweepProfile, ...] = ()
    if same_domain and existing_checks is not None and effective_sweep_name is not None:
        archived_inline_sweeps = load_archived_inline_sweep_profiles(
            root_resolved,
            existing_checks.source_review_notes,
            domain=fm.domain,
        )
    merged_inline_by_name: dict[str, SweepProfile] = {}
    for prof in (*inline_sweeps, *archived_inline_sweeps):
        merged_inline_by_name.setdefault(prof.name, prof)
    effective_inline_profiles = (
        tuple(merged_inline_by_name.values()) if effective_sweep_name is not None else inline_sweeps
    )
    profile = resolve_sweep_profile(
        root_resolved,
        profile_name=effective_sweep_name,
        domain=fm.domain,
        registry=effective_registry,
        inline_profiles=effective_inline_profiles,
        fallback_cases=(
            existing_checks.cases if (existing_checks is not None and can_fallback_inline) else ()
        ),
    )

    # 7. Run Guards #1-#5 on the current vault BEFORE any write
    lint_report = lint_vault(
        root_resolved,
        extra_denylist=extra_denylist,
        ignore_pending_approval_for=target_card_id,
        registry=effective_registry,
    )
    if not lint_report.ok:
        details = "; ".join(v.format_diagnostic() for v in lint_report.violations[:5])
        raise PromoteError(
            f"Vault lint failed with {len(lint_report.violations)} violation(s): {details}"
        )

    # 8. Check vault-wide ID uniqueness and compute collision-safe target paths in memory
    existing_cards = load_guidance_cards(root_resolved)
    existing_facts = load_world_facts(root_resolved)
    existing_retros = load_incident_retros(root_resolved)

    non_card_ids = {f.id for f in existing_facts} | {r.id for r in existing_retros}
    if target_card_id in non_card_ids:
        raise PromoteError(
            f"target_card_id {target_card_id!r} collides with an existing World Fact or Retro id."
        )

    existing_card = next((c for c in existing_cards if c.id == target_card_id), None)
    if existing_card is not None and existing_card.relative_path is not None:
        card_relpath = existing_card.relative_path
    else:
        card_relpath = f"guidance/{target_card_id}.md"
    card_target = validate_review_note_relpath_on_disk(
        root_resolved,
        card_relpath,
        field_name="guidance_card",
        require_traces_html=False,
    )
    if existing_card is None and (card_target.exists() or card_target.is_symlink()):
        raise PromoteError(
            f"Destination {card_relpath!r} is already occupied by another file/card "
            f"(expected card id {target_card_id!r}); refusing to overwrite."
        )

    all_vault_ids = non_card_ids | {c.id for c in existing_cards} | {target_card_id}
    retro_id, retro_target = _derive_unique_retro_id(root_resolved, fm.trace_id, all_vault_ids)
    retro_relpath = retro_target.relative_to(root_resolved).as_posix()

    processed_relpath, processed_target = _derive_unique_processed_path(
        root_resolved,
        resolved_note_path,
    )

    # 9. Build prospective GuidanceCard, sanitized IncidentRetro, and compiled evalsets in memory
    card_body = normalize_markdown_body(review_note.sections.general_rule.content)
    prospective_param_violations = scan_parametric_text(
        card_body,
        rel=card_relpath,
        subject_label="Guidance Card",
    )
    if prospective_param_violations:
        details = "; ".join(v.format_diagnostic() for v in prospective_param_violations[:3])
        raise PromoteError(f"Prospective Guidance Card failed parametric check: {details}")

    prospective_card = GuidanceCard(
        id=target_card_id,
        title=fm.title,
        domain=fm.domain,
        tags=fm.tags,
        status=GuidanceCardStatus.ACTIVE,
        applies_to=fm.applies_to,
        priority=fm.priority,
        source_retro=fm.source_retro or retro_id,
        body=card_body,
        relative_path=card_relpath,
    )
    card_markdown = _render_guidance_card_markdown(prospective_card)

    sanitized_sec1 = sanitize_trace_text(
        review_note.sections.what_went_wrong.content,
        extra_denylist=extra_denylist,
    )
    now_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    retro_markdown = _render_incident_retro_markdown(
        retro_id=retro_id,
        note=review_note,
        sanitized_sec1=sanitized_sec1,
        occurred_at_utc=now_utc,
    )

    prior_lineage = existing_checks.source_review_notes if existing_checks is not None else ()
    full_lineage = (*prior_lineage, processed_relpath)

    artifacts = build_compiled_artifacts(
        card_id=target_card_id,
        card_spec_hash=prospective_card.spec_hash,
        domain=prospective_card.domain,
        prompt_template=fm.prompt_template,
        sweep_profile_name=effective_sweep_name,
        source_review_notes=full_lineage,
        authored_invariants=merged_invariants,
        dynamic_oracle=effective_oracle,
        profile=profile,
        registry=effective_registry,
        description=prospective_card.title,
    )

    evalset_target = validate_review_note_relpath_on_disk(
        root_resolved,
        artifacts.evalset_relpath,
        field_name="evalset.json",
        require_traces_html=False,
    )
    checks_target = validate_review_note_relpath_on_disk(
        root_resolved,
        artifacts.checks_relpath,
        field_name="checks.json",
        require_traces_html=False,
    )

    # 10. Commit phase: stage ALL reversible writes AND archive move BEFORE appending the
    #     final immutable Approval Record so any failure rolls back cleanly with zero active card.
    prior_card_bytes = card_target.read_bytes() if card_target.exists() else None
    prior_evalset_bytes = evalset_target.read_bytes() if evalset_target.exists() else None
    prior_checks_bytes = checks_target.read_bytes() if checks_target.exists() else None
    processed_dir_existed = processed_target.parent.exists()

    retro_written = False
    card_written = False
    evalset_written = False
    checks_written = False
    note_moved = False
    approval_record: ApprovalRecord | None = None

    try:
        atomic_write_text(retro_target, retro_markdown)
        retro_written = True

        atomic_write_text(card_target, card_markdown)
        card_written = True

        atomic_write_text(evalset_target, artifacts.evalset_json)
        evalset_written = True

        atomic_write_text(checks_target, artifacts.checks_json)
        checks_written = True

        processed_target.parent.mkdir(parents=True, exist_ok=True)
        ensure_within_vault(root_resolved, processed_target.parent)
        os.replace(resolved_note_path, processed_target)
        note_moved = True

        approval_record = append_approval(
            root_resolved,
            card_id=target_card_id,
            spec_hash=prospective_card.spec_hash,
            approved_by=reviewer,
            action=ApprovalAction.APPROVE,
            note=note or f"Promoted from {review_note.relative_path}",
            approved_at_utc=now_utc,
        )
    except BaseException:
        if approval_record is None:
            if note_moved and processed_target.exists():
                os.replace(processed_target, resolved_note_path)
            if not processed_dir_existed and processed_target.parent.is_dir():
                with suppress(OSError):
                    processed_target.parent.rmdir()
            if checks_written:
                if prior_checks_bytes is None:
                    checks_target.unlink(missing_ok=True)
                else:
                    checks_target.write_bytes(prior_checks_bytes)
            if evalset_written:
                if prior_evalset_bytes is None:
                    evalset_target.unlink(missing_ok=True)
                else:
                    evalset_target.write_bytes(prior_evalset_bytes)
            if card_written:
                if prior_card_bytes is None:
                    card_target.unlink(missing_ok=True)
                else:
                    card_target.write_bytes(prior_card_bytes)
            if retro_written:
                retro_target.unlink(missing_ok=True)
        raise

    return PromoteResult(
        card_id=target_card_id,
        card_spec_hash=prospective_card.spec_hash,
        card_relpath=card_relpath,
        retro_id=retro_id,
        retro_relpath=retro_relpath,
        evalset_relpath=artifacts.evalset_relpath,
        checks_relpath=artifacts.checks_relpath,
        processed_note_relpath=processed_relpath,
        approval_record=approval_record,
    )


__all__ = [
    "PromoteResult",
    "promote_review_note",
]
