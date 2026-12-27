"""5-section Obsidian Review Note parser, path-fenced loader, and template seeder."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from pydantic import ValidationError

from guidevault.errors import (
    GuidevaultError,
    PathFenceViolationError,
    ReviewNoteFormatError,
    ReviewNoteValidationError,
)
from guidevault.models import (
    GuidanceCardStatus,
    GuidancePriority,
    ReviewNote,
    ReviewNoteFrontmatter,
    ReviewNoteSection,
    ReviewNoteSections,
    validate_trace_html_relpath,
)
from guidevault.vault import ensure_within_vault, parse_markdown_frontmatter

REVIEW_NOTE_HEADINGS: tuple[str, ...] = (
    "## 1. What went wrong",
    "## 2. General rule",
    "## 3. Must-always-be-true checks (Property Invariants)",
    "## 4. Optional reference formula (Dynamic Oracle)",
    "## 5. Human sign-off",
)

_H2_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _body_start_line(raw_text: str) -> int:
    """Return 1-based line number of the first body line after closing '---'."""
    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return idx + 2
    return 1


def parse_review_note_sections(
    body: str,
    *,
    source_label: str = "<review_note>",
    body_start_line: int = 1,
) -> ReviewNoteSections:
    """Parse exact ordered, unique 5-section Obsidian Markdown headings (fail closed)."""
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    found_headings: list[tuple[str, int]] = []  # (normalized_heading, 0-based line index)

    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not in_fence:
            open_match = _FENCE_OPEN_RE.match(line)
            if open_match is not None:
                in_fence = True
                fence_char = open_match.group(1)[0]
                fence_len = len(open_match.group(1))
                continue
            h2_match = _H2_RE.match(line)
            if h2_match is not None:
                normalized_heading = f"## {h2_match.group(1).strip()}"
                found_headings.append((normalized_heading, idx))
        else:
            if stripped.startswith(fence_char * fence_len) and stripped.strip(fence_char) == "":
                in_fence = False

    expected_set = set(REVIEW_NOTE_HEADINGS)
    seen: set[str] = set()
    duplicates: list[str] = []
    unexpected: list[str] = []

    for heading, _ in found_headings:
        if heading not in expected_set:
            unexpected.append(heading)
            continue
        if heading in seen:
            duplicates.append(heading)
        seen.add(heading)

    if unexpected:
        raise ReviewNoteFormatError(
            f"{source_label}: Unexpected level-2 heading(s) in Review Note: "
            f"{', '.join(repr(h) for h in unexpected)}."
        )
    if duplicates:
        raise ReviewNoteFormatError(
            f"{source_label}: Duplicate Review Note section heading(s): "
            f"{', '.join(repr(h) for h in duplicates)}."
        )

    missing = [h for h in REVIEW_NOTE_HEADINGS if h not in seen]
    if missing:
        raise ReviewNoteFormatError(
            f"{source_label}: Missing required Review Note section heading(s): "
            f"{', '.join(repr(h) for h in missing)}."
        )

    observed_order = tuple(h for h, _ in found_headings)
    if observed_order != REVIEW_NOTE_HEADINGS:
        raise ReviewNoteFormatError(
            f"{source_label}: Out-of-order Review Note sections; expected exact order "
            f"{list(REVIEW_NOTE_HEADINGS)!r}, got {list(observed_order)!r}."
        )

    built_sections: list[ReviewNoteSection] = []
    for pos, (heading, heading_idx) in enumerate(found_headings):
        next_idx = found_headings[pos + 1][1] if pos + 1 < len(found_headings) else len(lines)
        content_lines = lines[heading_idx + 1 : next_idx]
        leading_trimmed = 0
        while leading_trimmed < len(content_lines) and content_lines[leading_trimmed] == "":
            leading_trimmed += 1
        trailing_end = len(content_lines)
        while trailing_end > leading_trimmed and content_lines[trailing_end - 1] == "":
            trailing_end -= 1
        content = "\n".join(content_lines[leading_trimmed:trailing_end])
        start_line = body_start_line + heading_idx
        content_start_line = body_start_line + heading_idx + 1 + leading_trimmed
        end_line = max(start_line, body_start_line + heading_idx + trailing_end)
        built_sections.append(
            ReviewNoteSection(
                heading=heading,
                content=content,
                start_line=start_line,
                content_start_line=content_start_line,
                end_line=end_line,
            )
        )

    return ReviewNoteSections(
        what_went_wrong=built_sections[0],
        general_rule=built_sections[1],
        property_invariants=built_sections[2],
        dynamic_oracle=built_sections[3],
        human_sign_off=built_sections[4],
    )


def parse_review_note(
    raw_text: str,
    *,
    source_label: str = "<review_note>",
    relative_path: str | None = None,
) -> ReviewNote:
    """Parse and strictly validate frontmatter + 5-section Obsidian Review Note body."""
    try:
        fm_data, body = parse_markdown_frontmatter(raw_text, source_label=source_label)
    except GuidevaultError as exc:
        raise ReviewNoteFormatError(exc.message) from exc
    try:
        fm = ReviewNoteFrontmatter.model_validate(fm_data)
    except ValidationError as exc:
        raise ReviewNoteFormatError(
            f"{source_label}: invalid Review Note frontmatter: {exc}"
        ) from exc

    sections = parse_review_note_sections(
        body,
        source_label=source_label,
        body_start_line=_body_start_line(raw_text),
    )
    return ReviewNote(
        frontmatter=fm,
        sections=sections,
        body=body,
        relative_path=relative_path,
    )


def _check_no_symlink_components(vault_root: Path, rel_parts: Sequence[str], *, label: str) -> None:
    """Fail closed if any path component from vault_root down to target is a symlink."""
    current = vault_root
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            raise PathFenceViolationError(
                f"Path fence violation: {label} traverses symlink at "
                f"{current.relative_to(vault_root).as_posix()!r}."
            )


def is_path_form_source_retro(value: str) -> bool:
    """Return True when source_retro is a relative file path rather than a bare retro ID."""
    stripped = value.strip()
    return "/" in stripped or stripped.lower().endswith(".md")


def validate_review_note_relpath_on_disk(
    vault_root: Path,
    rel_path: str,
    *,
    field_name: str,
    require_traces_html: bool = False,
) -> Path:
    """Validate a vault-relative Review Note reference against traversal, abs paths & symlinks."""
    root_resolved = vault_root.resolve()
    stripped = rel_path.strip()
    if not stripped or "\x00" in stripped or "\\" in stripped:
        raise PathFenceViolationError(
            f"Path fence violation: {field_name} {rel_path!r} contains disallowed characters."
        )
    if stripped.startswith("/") or _WINDOWS_DRIVE_RE.match(stripped):
        raise PathFenceViolationError(
            f"Path fence violation: {field_name} {rel_path!r} must be vault-relative."
        )
    raw_segments = stripped.split("/")
    if any(seg in {"", ".", ".."} for seg in raw_segments):
        raise PathFenceViolationError(
            f"Path fence violation: {field_name} {rel_path!r} contains disallowed traversal."
        )

    if require_traces_html:
        try:
            validate_trace_html_relpath(stripped)
        except ValueError as exc:
            raise PathFenceViolationError(f"Path fence violation: {exc}") from exc

    posix = PurePosixPath(stripped)
    _check_no_symlink_components(root_resolved, posix.parts, label=f"{field_name} {rel_path!r}")
    candidate = root_resolved.joinpath(*posix.parts)
    try:
        return ensure_within_vault(root_resolved, candidate)
    except GuidevaultError as exc:
        raise PathFenceViolationError(exc.message) from exc


def find_missing_review_note_file_refs(
    vault_root: Path,
    frontmatter: ReviewNoteFrontmatter,
) -> tuple[str, ...]:
    """Return diagnostic messages for explicit file refs that are missing or non-regular files."""
    root_resolved = vault_root.resolve()
    missing: list[str] = []

    if frontmatter.trace_html is not None:
        target = validate_review_note_relpath_on_disk(
            root_resolved,
            frontmatter.trace_html,
            field_name="trace_html",
            require_traces_html=True,
        )
        if not target.is_file() or target.is_symlink():
            missing.append(
                f"Referenced trace_html {frontmatter.trace_html!r} does not exist "
                "as a regular file."
            )

    if frontmatter.source_retro is not None and is_path_form_source_retro(frontmatter.source_retro):
        target = validate_review_note_relpath_on_disk(
            root_resolved,
            frontmatter.source_retro,
            field_name="source_retro",
            require_traces_html=False,
        )
        if not target.is_file() or target.is_symlink():
            missing.append(
                f"Referenced source_retro {frontmatter.source_retro!r} does not exist "
                "as a regular file."
            )

    return tuple(missing)


def validate_minimum_checks(note: ReviewNote) -> None:
    """Enforce minimum check rule: >= 1 Property Invariant (Sec 3) or Dynamic Oracle (Sec 4)."""
    if not note.has_minimum_checks:
        loc = note.relative_path or note.frontmatter.target_card_id
        raise ReviewNoteValidationError(
            f"{loc}: Review Note promotion requires >= 1 non-empty Property Invariant "
            "(Section 3) or Dynamic Oracle (Section 4)."
        )


def has_explicit_review_note_file_refs(frontmatter: ReviewNoteFrontmatter) -> bool:
    """Return True when frontmatter declares explicit trace_html or path-form source_retro."""
    return frontmatter.trace_html is not None or (
        frontmatter.source_retro is not None and is_path_form_source_retro(frontmatter.source_retro)
    )


def validate_promotion_readiness(
    note: ReviewNote,
    *,
    vault_root: Path | str | None = None,
) -> None:
    """Enforce Section 2 General rule, >= 1 check in Sec 3/4, and existing explicit file refs."""
    loc = note.relative_path or note.frontmatter.target_card_id
    if not note.has_general_rule:
        raise ReviewNoteValidationError(
            f"{loc}: Review Note promotion requires a non-empty General rule (Section 2)."
        )
    validate_minimum_checks(note)

    effective_root = Path(vault_root).resolve() if vault_root is not None else note.bound_vault_root
    if has_explicit_review_note_file_refs(note.frontmatter):
        if effective_root is None:
            raise ReviewNoteValidationError(
                f"{loc}: Review Note declares explicit file reference(s); verifying them for "
                "promotion readiness requires vault_root (or loading from disk via "
                "load_review_note_file / load_review_notes)."
            )
        missing_refs = find_missing_review_note_file_refs(effective_root, note.frontmatter)
        if missing_refs:
            raise ReviewNoteValidationError(f"{loc}: {'; '.join(missing_refs)}")


def load_review_note_file(vault_root: Path | str, file_path: Path) -> ReviewNote:
    """Load and strictly validate a single Review Note from inbox/ (path-fenced)."""
    root_resolved = Path(vault_root).resolve()
    try:
        file_resolved = ensure_within_vault(root_resolved, file_path)
    except GuidevaultError as exc:
        raise PathFenceViolationError(exc.message) from exc
    rel = file_resolved.relative_to(root_resolved).as_posix()
    _check_no_symlink_components(root_resolved, PurePosixPath(rel).parts, label=rel)

    raw_text = file_resolved.read_text(encoding="utf-8")
    note = parse_review_note(raw_text, source_label=rel, relative_path=rel)
    note.bind_vault_root(root_resolved)

    if note.frontmatter.trace_html is not None:
        validate_review_note_relpath_on_disk(
            root_resolved,
            note.frontmatter.trace_html,
            field_name="trace_html",
            require_traces_html=True,
        )
    if note.frontmatter.source_retro is not None:
        validate_review_note_relpath_on_disk(
            root_resolved,
            note.frontmatter.source_retro,
            field_name="source_retro",
            require_traces_html=False,
        )

    if note.frontmatter.status is GuidanceCardStatus.ACTIVE:
        missing_refs = find_missing_review_note_file_refs(root_resolved, note.frontmatter)
        if missing_refs:
            raise ReviewNoteValidationError(f"{rel}: {'; '.join(missing_refs)}")

    return note


def load_review_notes(vault_root: Path | str) -> tuple[ReviewNote, ...]:
    """Load and validate all Review Notes in <vault-root>/inbox/ (never used at runtime)."""
    root_resolved = Path(vault_root).resolve()
    inbox_dir = root_resolved / "inbox"
    if not inbox_dir.exists() and not inbox_dir.is_symlink():
        return ()
    ensure_within_vault(root_resolved, inbox_dir)
    if inbox_dir.is_symlink():
        raise PathFenceViolationError("Path fence violation: inbox/ must not be a symlink.")
    if not inbox_dir.is_dir():
        return ()

    md_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(inbox_dir, followlinks=False):
        base = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        for dirname in dirnames:
            ensure_within_vault(root_resolved, base / dirname)
        for filename in filenames:
            candidate = base / filename
            ensure_within_vault(root_resolved, candidate)
            if candidate.suffix.lower() == ".md":
                md_files.append(candidate)

    ordered_files = sorted(md_files, key=lambda p: p.relative_to(root_resolved).as_posix())
    return tuple(load_review_note_file(root_resolved, p) for p in ordered_files)


def seed_review_note_markdown(
    *,
    trace_id: str,
    target_card_id: str,
    title: str,
    domain: str,
    tags: Sequence[str],
    prompt_template: str,
    status: GuidanceCardStatus = GuidanceCardStatus.DRAFT,
    applies_to: str | Sequence[str] = "*",
    priority: GuidancePriority = GuidancePriority.RUNBOOK,
    source_retro: str | None = None,
    trace_html: str | None = None,
    sweep_profile: str | None = None,
    what_went_wrong: str = "",
    general_rule: str = "",
    property_invariants: str = "",
    dynamic_oracle: str = "",
    human_sign_off: str = "",
) -> str:
    """Deterministically render a valid 5-section Obsidian Review Note Markdown document."""
    applies_val: str | tuple[str, ...] = (
        applies_to if isinstance(applies_to, str) else tuple(applies_to)
    )
    fm = ReviewNoteFrontmatter(
        note_type="review_note",
        trace_id=trace_id,
        target_card_id=target_card_id,
        title=title,
        domain=domain,
        tags=tuple(tags),
        status=status,
        prompt_template=prompt_template,
        applies_to=applies_val,
        priority=priority,
        source_retro=source_retro,
        trace_html=trace_html,
        sweep_profile=sweep_profile,
    )

    fm_dict: dict[str, Any] = {
        "note_type": fm.note_type,
        "trace_id": fm.trace_id,
        "target_card_id": fm.target_card_id,
        "title": fm.title,
        "domain": fm.domain,
        "tags": list(fm.tags),
        "status": str(fm.status),
        "prompt_template": fm.prompt_template,
        "applies_to": list(fm.applies_to) if isinstance(fm.applies_to, tuple) else fm.applies_to,
        "priority": str(fm.priority),
    }
    if fm.source_retro is not None:
        fm_dict["source_retro"] = fm.source_retro
    if fm.trace_html is not None:
        fm_dict["trace_html"] = fm.trace_html
    if fm.sweep_profile is not None:
        fm_dict["sweep_profile"] = fm.sweep_profile

    fm_yaml = yaml.safe_dump(
        fm_dict,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).rstrip("\n")

    sec1 = (
        what_went_wrong.strip()
        if what_went_wrong.strip()
        else (
            "<!-- Sanitized failure notes only (feeds retros/; never enters runtime prompts). "
            "Do not copy volatile numbers, dates, or entity names into Sections 2-4. -->"
        )
    )
    sec2 = (
        general_rule.strip()
        if general_rule.strip()
        else (
            "<!-- Write a 100% parametric, filter- and time-invariant rule that compiles into "
            f"guidance/{fm.target_card_id}.md. -->"
        )
    )
    sec3 = (
        property_invariants.strip()
        if property_invariants.strip()
        else (
            "<!-- Add >= 1 deterministic Property Invariant (or a Dynamic Oracle in Section 4) "
            "before promoting. Non-volatile schema constants are allowed inside params. -->"
        )
    )
    sec4 = (
        dynamic_oracle.strip()
        if dynamic_oracle.strip()
        else (
            "<!-- Optional: add a parameterized Dynamic Oracle specification using placeholder "
            "bindings only (no pinned filters, dates, or LIMIT literals). -->"
        )
    )
    sec5 = (
        human_sign_off.strip()
        if human_sign_off.strip()
        else (
            "- Reviewer: `@reviewer`\n"
            "- [ ] Section 1 sanitized (no secrets, PII, or proprietary strings)\n"
            "- [ ] Section 2 is 100% parametric (filter- and time-invariant)\n"
            "- [ ] At least one Property Invariant (Section 3) or Dynamic Oracle (Section 4) added"
        )
    )

    sections_md = (
        f"{REVIEW_NOTE_HEADINGS[0]}\n\n{sec1}\n\n"
        f"{REVIEW_NOTE_HEADINGS[1]}\n\n{sec2}\n\n"
        f"{REVIEW_NOTE_HEADINGS[2]}\n\n{sec3}\n\n"
        f"{REVIEW_NOTE_HEADINGS[3]}\n\n{sec4}\n\n"
        f"{REVIEW_NOTE_HEADINGS[4]}\n\n{sec5}\n"
    )
    return f"---\n{fm_yaml}\n---\n\n{sections_md}"


__all__ = [
    "REVIEW_NOTE_HEADINGS",
    "find_missing_review_note_file_refs",
    "is_path_form_source_retro",
    "load_review_note_file",
    "load_review_notes",
    "parse_review_note",
    "parse_review_note_sections",
    "seed_review_note_markdown",
    "validate_minimum_checks",
    "validate_promotion_readiness",
    "validate_review_note_relpath_on_disk",
]
