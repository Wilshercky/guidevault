"""Guidance Vault layout, strict frontmatter loader, SHA-256 hashing & approval ledger."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, cast

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

import yaml
from pydantic import ValidationError
from yaml.resolver import BaseResolver

from guidevault.errors import GuidevaultError, TamperOrUnapprovedError
from guidevault.models import (
    ApprovalAction,
    ApprovalRecord,
    GuidanceCard,
    GuidanceCardFrontmatter,
    GuidanceCardStatus,
    IncidentRetro,
    IncidentRetroFrontmatter,
    WorldFact,
    WorldFactFrontmatter,
    normalize_markdown_body,
)

VAULT_FOLDERS: tuple[str, ...] = (
    "world",
    "guidance",
    "retros",
    "inbox",
    "evalsets",
    "state",
)
VAULT_RULES_FILENAME = "VAULT-RULES.md"
APPROVALS_REL_PATH = Path("state") / "approvals.jsonl"

DEFAULT_VAULT_RULES_CONTENT = """# VAULT-RULES

This directory is a **Guidance Vault** following the canonical terminology in `GLOSSARY.md`
and the split-mutability layout in `ADR-0001`.

## Folder Ownership

- `world/` — Human-curated **World Fact**s (verified schemas, metric taxonomies).
- `guidance/` — Human-authored **Guidance Card**s (parametric, filter- and time-invariant rules).
- `retros/` — Sanitized **Incident Retro**s (failure patterns and root causes).
- `inbox/` — Human **Review Note** drafts. **Never loaded at runtime.**
- `evalsets/` — CLI-owned compiled evaluation specs and ADK EvalSets.
- `state/` — CLI-owned append-only `approvals.jsonl` ledger and run metadata.

## Operating Rules

1. Keep unapproved edits in `status: draft`. Only `status: active` cards are retrieved at runtime.
2. Every `status: active` Guidance Card must match its latest `approve` record in
   `state/approvals.jsonl`; missing, revoked, or tampered hashes fail closed with
   `TAMPER_OR_UNAPPROVED`.
3. Never hard-code volatile totals, ranked Top-N answer lists, pinned snapshots, or secrets
   inside `guidance/` cards.
4. Run `guidevault lint` before approving or activating changes.
"""


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader rejecting duplicate mapping keys."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    construct_object: Any = cast(Any, loader).construct_object
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            raise ValueError(
                f"YAML mapping keys must be scalar values, got {type(key_node).__name__}."
            )
        key: Any = construct_object(key_node, deep=deep)
        try:
            hash(key)
        except TypeError as exc:
            raise ValueError(f"Unhashable YAML mapping key: {key!r}") from exc
        if key in mapping:
            raise ValueError(f"Duplicate YAML frontmatter key: {key!r}")
        mapping[key] = construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def safe_load_unique_yaml(raw_text: str) -> Any:
    """Parse YAML using SafeLoader while rejecting duplicate mapping keys."""
    return yaml.load(raw_text, Loader=_UniqueKeySafeLoader)  # noqa: S506


def compute_spec_hash(card: GuidanceCard) -> str:
    """Return canonical SHA-256 spec_hash for a Guidance Card."""
    return card.spec_hash


def init_vault(vault_root: Path | str, *, overwrite_rules: bool = False) -> Path:
    """Initialize the canonical 6-folder Obsidian Guidance Vault layout."""
    root = Path(vault_root)
    root.mkdir(parents=True, exist_ok=True)
    for folder in VAULT_FOLDERS:
        (root / folder).mkdir(parents=True, exist_ok=True)

    approvals_file = root / APPROVALS_REL_PATH
    if not approvals_file.exists():
        approvals_file.write_text("", encoding="utf-8")

    rules_file = root / VAULT_RULES_FILENAME
    if overwrite_rules or not rules_file.exists():
        rules_file.write_text(DEFAULT_VAULT_RULES_CONTENT, encoding="utf-8")

    return root


def ensure_within_vault(vault_root: Path, candidate: Path) -> Path:
    """Resolve candidate path and fail closed if traversal or symlink escapes vault_root."""
    root_resolved = vault_root.resolve()
    candidate_resolved = candidate.resolve(strict=False)
    if not candidate_resolved.is_relative_to(root_resolved):
        raise GuidevaultError(
            f"Path fence violation: {candidate.name!r} resolves outside vault root."
        )
    return candidate_resolved


def scan_path_fence(vault_root: Path) -> list[str]:
    """Walk vault_root without following symlinks and report any entry escaping vault_root."""
    root_resolved = vault_root.resolve()
    violations: list[str] = []

    if vault_root.is_symlink() and not root_resolved.is_dir():
        return ["."]

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        base = Path(dirpath)
        dirnames.sort()
        filenames.sort()

        safe_dirnames: list[str] = []
        for dirname in dirnames:
            entry = base / dirname
            rel = entry.relative_to(root_resolved).as_posix()
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                if not target.is_relative_to(root_resolved):
                    violations.append(rel)
                continue
            safe_dirnames.append(dirname)
        dirnames[:] = safe_dirnames

        for filename in filenames:
            entry = base / filename
            rel = entry.relative_to(root_resolved).as_posix()
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                if not target.is_relative_to(root_resolved):
                    violations.append(rel)

    return sorted(violations)


def _iter_markdown_files_fenced(vault_root: Path, folder_name: str) -> list[Path]:
    """Return sorted Markdown files under vault_root/<folder_name>, enforcing path fence."""
    root_resolved = vault_root.resolve()
    folder = root_resolved / folder_name
    if not folder.exists() and not folder.is_symlink():
        return []

    ensure_within_vault(root_resolved, folder)
    if not folder.is_dir():
        return []

    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        base = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        for dirname in dirnames:
            ensure_within_vault(root_resolved, base / dirname)
        for filename in filenames:
            candidate = base / filename
            ensure_within_vault(root_resolved, candidate)
            if candidate.suffix.lower() == ".md":
                files.append(candidate)

    return sorted(files, key=lambda p: p.relative_to(root_resolved).as_posix())


def parse_markdown_frontmatter(
    raw_text: str,
    *,
    source_label: str,
) -> tuple[dict[str, Any], str]:
    """Parse strict YAML frontmatter and Markdown body from a vault note."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if not lines or lines[0].strip() != "---":
        raise GuidevaultError(f"{source_label}: missing opening '---' YAML frontmatter delimiter.")

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break

    if closing_idx is None:
        raise GuidevaultError(f"{source_label}: missing closing '---' YAML frontmatter delimiter.")

    fm_text = "\n".join(lines[1:closing_idx])
    body_text = "\n".join(lines[closing_idx + 1 :])

    try:
        parsed: Any = yaml.load(fm_text, Loader=_UniqueKeySafeLoader)  # noqa: S506
    except (yaml.YAMLError, ValueError) as exc:
        raise GuidevaultError(f"{source_label}: invalid YAML frontmatter: {exc}") from exc

    if not isinstance(parsed, dict):
        raise GuidevaultError(f"{source_label}: YAML frontmatter must be a mapping.")

    typed_dict = cast(dict[Any, Any], parsed)
    if any(not isinstance(k, str) for k in typed_dict):
        raise GuidevaultError(f"{source_label}: YAML frontmatter keys must be strings.")

    return cast(dict[str, Any], typed_dict), body_text


def load_guidance_card_file(vault_root: Path, file_path: Path) -> GuidanceCard:
    """Load and strictly validate a single Guidance Card file."""
    root_resolved = vault_root.resolve()
    file_resolved = ensure_within_vault(root_resolved, file_path)
    rel = file_resolved.relative_to(root_resolved).as_posix()
    raw_text = file_resolved.read_text(encoding="utf-8")
    fm_data, body = parse_markdown_frontmatter(raw_text, source_label=rel)
    try:
        fm = GuidanceCardFrontmatter.model_validate(fm_data)
    except ValidationError as exc:
        raise GuidevaultError(f"{rel}: invalid Guidance Card frontmatter: {exc}") from exc

    return GuidanceCard(
        id=fm.id,
        title=fm.title,
        domain=fm.domain,
        tags=fm.tags,
        status=fm.status,
        applies_to=fm.applies_to,
        priority=fm.priority,
        source_retro=fm.source_retro,
        body=body,
        relative_path=rel,
    )


def load_guidance_cards(vault_root: Path | str) -> tuple[GuidanceCard, ...]:
    """Load and validate all Guidance Cards from <vault-root>/guidance/ (never inbox/)."""
    root = Path(vault_root)
    cards: list[GuidanceCard] = []
    seen_ids: dict[str, str] = {}
    for md_file in _iter_markdown_files_fenced(root, "guidance"):
        card = load_guidance_card_file(root, md_file)
        if card.id in seen_ids:
            raise GuidevaultError(
                f"Duplicate Guidance Card id {card.id!r} in {card.relative_path!r} "
                f"(already defined in {seen_ids[card.id]!r})."
            )
        seen_ids[card.id] = card.relative_path or md_file.name
        cards.append(card)
    return tuple(sorted(cards, key=lambda c: c.id))


def load_world_facts(vault_root: Path | str) -> tuple[WorldFact, ...]:
    """Load and validate all World Facts from <vault-root>/world/."""
    root = Path(vault_root).resolve()
    facts: list[WorldFact] = []
    seen_ids: dict[str, str] = {}
    for md_file in _iter_markdown_files_fenced(root, "world"):
        rel = md_file.relative_to(root).as_posix()
        fm_data, body = parse_markdown_frontmatter(
            md_file.read_text(encoding="utf-8"),
            source_label=rel,
        )
        try:
            fm = WorldFactFrontmatter.model_validate(fm_data)
        except ValidationError as exc:
            raise GuidevaultError(f"{rel}: invalid World Fact frontmatter: {exc}") from exc
        if fm.id in seen_ids:
            raise GuidevaultError(
                f"Duplicate World Fact id {fm.id!r} in {rel!r} "
                f"(already defined in {seen_ids[fm.id]!r})."
            )
        seen_ids[fm.id] = rel
        facts.append(
            WorldFact(
                id=fm.id,
                title=fm.title,
                domain=fm.domain,
                tags=fm.tags,
                source=fm.source,
                body=body,
                relative_path=rel,
            )
        )
    return tuple(sorted(facts, key=lambda f: f.id))


def load_incident_retros(vault_root: Path | str) -> tuple[IncidentRetro, ...]:
    """Load and validate all Incident Retros from <vault-root>/retros/."""
    root = Path(vault_root).resolve()
    retros: list[IncidentRetro] = []
    seen_ids: dict[str, str] = {}
    for md_file in _iter_markdown_files_fenced(root, "retros"):
        rel = md_file.relative_to(root).as_posix()
        fm_data, body = parse_markdown_frontmatter(
            md_file.read_text(encoding="utf-8"),
            source_label=rel,
        )
        try:
            fm = IncidentRetroFrontmatter.model_validate(fm_data)
        except ValidationError as exc:
            raise GuidevaultError(f"{rel}: invalid Incident Retro frontmatter: {exc}") from exc
        if fm.id in seen_ids:
            raise GuidevaultError(
                f"Duplicate Incident Retro id {fm.id!r} in {rel!r} "
                f"(already defined in {seen_ids[fm.id]!r})."
            )
        seen_ids[fm.id] = rel
        retros.append(
            IncidentRetro(
                id=fm.id,
                title=fm.title,
                domain=fm.domain,
                tags=fm.tags,
                severity=fm.severity,
                root_cause=fm.root_cause,
                occurred_at_utc=fm.occurred_at_utc,
                related_cards=fm.related_cards,
                body=body,
                relative_path=rel,
            )
        )
    return tuple(sorted(retros, key=lambda r: r.id))


_LEDGER_LOCKS_GUARD = threading.Lock()
_LEDGER_LOCKS: dict[Path, threading.Lock] = {}


def _get_ledger_thread_lock(ledger_path: Path) -> threading.Lock:
    key = ledger_path.resolve(strict=False)
    with _LEDGER_LOCKS_GUARD:
        lock = _LEDGER_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LEDGER_LOCKS[key] = lock
        return lock


@contextmanager
def _locked_ledger_file(ledger_path: Path, *, mode: str) -> Generator[BinaryIO, None, None]:
    """Acquire per-path thread lock and POSIX advisory flock over the ledger fd."""
    thread_lock = _get_ledger_thread_lock(ledger_path)
    is_exclusive = "+" in mode or "w" in mode or "a" in mode
    with thread_lock, ledger_path.open(mode) as fh:
        binary_fh = cast(BinaryIO, fh)
        if _fcntl is not None:
            lock_op = _fcntl.LOCK_EX if is_exclusive else _fcntl.LOCK_SH
            _fcntl.flock(binary_fh.fileno(), lock_op)
        try:
            yield binary_fh
        finally:
            if is_exclusive:
                binary_fh.flush()
            if _fcntl is not None:
                _fcntl.flock(binary_fh.fileno(), _fcntl.LOCK_UN)


def _split_physical_jsonl_lines(raw_text: str) -> list[str]:
    """Split JSONL text strictly on physical LF boundaries (never Unicode U+2028/U+2029)."""
    if raw_text == "":
        return []
    if raw_text.endswith("\r\n"):
        trimmed = raw_text[:-2]
    elif raw_text.endswith("\n"):
        trimmed = raw_text[:-1]
    else:
        trimmed = raw_text
    return [line[:-1] if line.endswith("\r") else line for line in trimmed.split("\n")]


def _parse_approvals_bytes(raw_bytes: bytes) -> tuple[ApprovalRecord, ...]:
    """Decode and strictly validate physical JSONL Approval Records."""
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TamperOrUnapprovedError(f"state/approvals.jsonl: invalid UTF-8: {exc}") from exc
    if raw_text == "":
        return ()

    records: list[ApprovalRecord] = []
    for lineno, line in enumerate(_split_physical_jsonl_lines(raw_text), start=1):
        if not line.strip():
            raise TamperOrUnapprovedError(
                f"state/approvals.jsonl:{lineno}: empty or whitespace-only JSONL line."
            )
        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TamperOrUnapprovedError(
                f"state/approvals.jsonl:{lineno}: malformed JSONL record: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise TamperOrUnapprovedError(
                f"state/approvals.jsonl:{lineno}: Approval Record must be a JSON object."
            )
        try:
            record = ApprovalRecord.model_validate(payload)
        except ValidationError as exc:
            raise TamperOrUnapprovedError(
                f"state/approvals.jsonl:{lineno}: invalid Approval Record schema: {exc}"
            ) from exc
        records.append(record)

    return tuple(records)


def load_approvals(vault_root: Path | str) -> tuple[ApprovalRecord, ...]:
    """Read append-only state/approvals.jsonl, failing closed on any malformed line."""
    root = Path(vault_root)
    ledger_path = root / APPROVALS_REL_PATH
    if not ledger_path.exists() and not ledger_path.is_symlink():
        return ()

    resolved_ledger = ensure_within_vault(root, ledger_path)
    with _locked_ledger_file(resolved_ledger, mode="rb") as fh:
        raw_bytes = fh.read()
    return _parse_approvals_bytes(raw_bytes)


def latest_approvals(records: Sequence[ApprovalRecord]) -> dict[str, ApprovalRecord]:
    """Return authoritative latest Approval Record per card_id."""
    latest: dict[str, ApprovalRecord] = {}
    for record in records:
        latest[record.card_id] = record
    return latest


def append_approval(
    vault_root: Path | str,
    *,
    card_id: str,
    spec_hash: str,
    approved_by: str,
    action: ApprovalAction,
    note: str = "",
    approved_at_utc: str | None = None,
) -> ApprovalRecord:
    """Serialize validate -> inspect trailing LF -> append across threads and processes."""
    root = Path(vault_root)
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    ensure_within_vault(root, state_dir)

    ledger_path = root / APPROVALS_REL_PATH
    resolved_ledger = ensure_within_vault(root, ledger_path)

    timestamp = approved_at_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    record = ApprovalRecord(
        card_id=card_id,
        spec_hash=spec_hash,
        approved_by=approved_by,
        approved_at_utc=timestamp,
        action=action,
        note=note,
    )

    with _locked_ledger_file(resolved_ledger, mode="a+b") as fh:
        fh.seek(0)
        existing_bytes = fh.read()
        # Validate current on-disk ledger fail-closed under the exclusive lock.
        _parse_approvals_bytes(existing_bytes)

        needs_leading_lf = bool(existing_bytes) and not existing_bytes.endswith(b"\n")
        prefix = b"\n" if needs_leading_lf else b""
        payload = prefix + record.model_dump_json().encode("utf-8") + b"\n"
        fh.seek(0, os.SEEK_END)
        fh.write(payload)
        fh.flush()
    return record


def verify_active_cards(
    cards: Sequence[GuidanceCard],
    approvals: Mapping[str, ApprovalRecord],
) -> tuple[GuidanceCard, ...]:
    """Fail-closed SHA-256 gate over all status: active Guidance Cards."""
    verified: list[GuidanceCard] = []
    for card in sorted(cards, key=lambda c: c.id):
        if card.status is not GuidanceCardStatus.ACTIVE:
            continue
        latest = approvals.get(card.id)
        if latest is None:
            raise TamperOrUnapprovedError(
                f"Active Guidance Card {card.id!r} has no Approval Record in state/approvals.jsonl."
            )
        if latest.action is not ApprovalAction.APPROVE:
            raise TamperOrUnapprovedError(
                f"Active Guidance Card {card.id!r} is revoked (latest action: {latest.action})."
            )
        actual_hash = card.spec_hash
        if latest.spec_hash != actual_hash:
            raise TamperOrUnapprovedError(
                f"Active Guidance Card {card.id!r} spec_hash mismatch "
                f"(approved {latest.spec_hash[:12]}..., actual {actual_hash[:12]}...)."
            )
        verified.append(card)
    return tuple(verified)


def load_verified_active_cards(vault_root: Path | str) -> tuple[GuidanceCard, ...]:
    """Load guidance/ + state/approvals.jsonl and verify every active card (never loads inbox/)."""
    root = Path(vault_root)
    cards = load_guidance_cards(root)
    approvals = latest_approvals(load_approvals(root))
    return verify_active_cards(cards, approvals)


__all__ = [
    "APPROVALS_REL_PATH",
    "DEFAULT_VAULT_RULES_CONTENT",
    "VAULT_FOLDERS",
    "VAULT_RULES_FILENAME",
    "append_approval",
    "compute_spec_hash",
    "ensure_within_vault",
    "init_vault",
    "latest_approvals",
    "load_approvals",
    "load_guidance_card_file",
    "load_guidance_cards",
    "load_incident_retros",
    "load_verified_active_cards",
    "load_world_facts",
    "normalize_markdown_body",
    "parse_markdown_frontmatter",
    "safe_load_unique_yaml",
    "scan_path_fence",
    "verify_active_cards",
]
