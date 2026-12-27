"""Five fail-closed lint guards for Guidance Vault integrity and hygiene."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from guidevault.errors import GuidevaultError, TamperOrUnapprovedError
from guidevault.models import (
    ApprovalAction,
    GuidanceCard,
    GuidanceCardFrontmatter,
    GuidanceCardStatus,
    IncidentRetroFrontmatter,
    WorldFactFrontmatter,
)
from guidevault.vault import (
    latest_approvals,
    load_approvals,
    parse_markdown_frontmatter,
    scan_path_fence,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")

_FORBIDDEN_DB_SUFFIXES: frozenset[str] = frozenset({".sqlite", ".sqlite3", ".db"})
_ALLOWED_ENV_FILENAMES: frozenset[str] = frozenset({".env.example"})

# Patterns assembled via concatenation so this module never self-triggers clean-room checks.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google-api-key", re.compile(r"\bAI" + r"za[0-9A-Za-z_-]{35}\b")),
    (
        "github-token",
        re.compile(r"\b(?:gh" + r"p_|gh" + r"o_|github_" + r"pat_)[0-9A-Za-z_]{16,}\b"),
    ),
    ("sk-api-key", re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{20,}\b")),
    ("aws-access-key", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}\b")),
    (
        "private-key-header",
        re.compile(r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "gcp-adc-file",
        re.compile(r"application_" + r"default_credentials\.json", re.IGNORECASE),
    ),
    ("vertex-init", re.compile(r"\bvertex" + r"ai\.init\b")),
    ("aiplatform-init", re.compile(r"\bai" + r"platform\.init\b")),
    ("macos-home-path", re.compile(r"(?<!\w)/" + r"Users/")),
    ("linux-home-path", re.compile(r"(?<!\w)/" + r"home/")),
    ("windows-home-path", re.compile(r"\b[A-Za-z]:\\" + r"Users\\")),
)

_NON_EMPTY_ENV_ASSIGN_RE = re.compile(
    r"\b(GEMINI_"
    + r"API_KEY|GOOGLE_"
    + r"APPLICATION_CREDENTIALS)\s*[:=]\s*(\"[^\"]*\"|'[^']*'|[^\s#]+)"
)

# Guard 4: Parametric rule scanner patterns (applied strictly to guidance/ cards).
_VOLATILE_CURRENCY_RE = re.compile(
    r"(?:[$€£]\s*\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?"
    r"|\b(?:USD|EUR|GBP)\s+\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?)\b"
)
_VOLATILE_TOTAL_ASSERTION_RE = re.compile(
    r"\b(?:total|sum|revenue|gmv|arr|mrr|balance|net\s+sales|gross\s+sales)\b"
    r"[^.\n]{0,35}(?:\b(?:is|was|equals)\b|(?<![<>!=])=(?!=))\s*[$€£]?\s*(\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_THRESHOLD_QUALIFIER_BEFORE_TOTAL_RE = re.compile(
    r"\b(?:minimum|min|maximum|max|threshold|cap|capped|limit|eligibility|shipping)\b"
    r"[^.\n]{0,25}\b(?:total|sum|order|amount|value|spend)\b",
    re.IGNORECASE,
)
_THRESHOLD_CONTEXT_RE = re.compile(
    r"(?:>=|<=|>|<|\b(?:above|below|over|under|exceeding|exceeds|at\s+least|at\s+most|"
    r"up\s+to|minimum|min|maximum|max|cap|capped\s+at|limit|threshold|tier|bracket|"
    r"floor|ceiling|requires?\s+approval|qualif(?:y|ies)\s+for|free\s+shipping|"
    r"shipping\s+threshold|eligible\s+for|sla|discount|tax|fee|tolerance|between)\b)",
    re.IGNORECASE,
)
_SNAPSHOT_RESULT_CUE_RE = re.compile(
    r"\b(?:q[1-4]|fy\s*\d{2,4}|20\d{2}|was|were|actual|observed|snapshot|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"regional\s+(?:conversion|retention|churn|sales|revenue|metrics?|results?)|"
    r"expected\s+(?:total|revenue|output|result|quarterly)|"
    r"for\s+(?:emea|apac|amer|na|latam|us|eu|uk|north\s+america|europe))\b",
    re.IGNORECASE,
)
_PROCEDURAL_PCT_RULE_RE = re.compile(
    r"(?:\bround\b[^.\n]{0,40}\bto\s+(?:the\s+)?nearest\s+\d+(?:\.\d+)?%"
    r"|\b(?:clamp|cap|bound|clip|scale|normalize|floor|ceil(?:ing)?)\b"
    r"[^.\n]{0,40}\b(?:to|between|at|within)\s+\d+(?:\.\d+)?%"
    r"|\bbetween\s+\d+(?:\.\d+)?%\s+and\s+\d+(?:\.\d+)?%"
    r"|\bfrom\s+\d+(?:\.\d+)?%\s+to\s+\d+(?:\.\d+)?%"
    r"|\bwithin\s+[+-]?\d+(?:\.\d+)?%)",
    re.IGNORECASE,
)
_LABELED_PCT_PAIR_RE = re.compile(r"\b([A-Z][A-Za-z0-9_-]{1,24})\s*(?:[:=]|\s)\s*\d+(?:\.\d+)?%")
_NON_ENTITY_PCT_LABELS: frozenset[str] = frozenset(
    {
        "above",
        "and",
        "at",
        "below",
        "between",
        "bound",
        "cap",
        "ceiling",
        "clamp",
        "floor",
        "from",
        "max",
        "maximum",
        "min",
        "minimum",
        "nearest",
        "over",
        "round",
        "scale",
        "to",
        "under",
        "within",
    }
)
_PERCENT_LITERAL_RE = re.compile(r"\b\d+(?:\.\d+)?%")
_ENTITY_PCT_LINE_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])?\s*[A-Z][A-Za-z0-9 _-]{1,40}\s*(?:[:|]|[-\u2013\u2014])\s*"
    r"\d+(?:\.\d+)?%"
)
_RANKED_LIST_LINE_RE = re.compile(
    r"^\s*\d+[.)]\s+[A-Z][^\n]{1,60}"
    r"(?:\s*[-\u2013\u2014:]\s*[$€£]?\s*\d[\d,]*(?:\.\d+)?|\s*\([$€£]?\s*\d[\d,]*(?:\.\d+)?\))\s*$"
)
_RANKED_TOP_N_INLINE_RE = re.compile(
    r"\btop[\s-]?\d+\s+[A-Za-z_][A-Za-z0-9_\s-]{1,30}\s+(?:are|were|:)\s+[A-Z][^.\n]+,\s*[A-Z]",
    re.IGNORECASE,
)
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_TABLE_NUMERIC_CELL_RE = re.compile(r"^\s*[$€£]?\s*-?\d[\d,]*(?:\.\d+)?%?\s*$")
_POLICY_TABLE_HEADER_RE = re.compile(
    r"\b(?:tier|sla|threshold|limit|limits|min|minimum|max|maximum|cap|window|days|hours|"
    r"minutes|seconds|timeout|retry|retries|rule|status|level|severity|priority|bucket|"
    r"bracket|cutoff|fee|discount|plan|approval|quota|budget|eligibility|shipping|"
    r"policy|min_order|max_order|order_threshold|tax_rate|discount_rate|commission_rate|"
    r"fee_rate)\b",
    re.IGNORECASE,
)
_SNAPSHOT_TABLE_HEADER_RE = re.compile(
    r"\b(?:region|country|market|territory|segment|channel|quarter|month|year|date|period|"
    r"customer|client|account|product|merchant|vendor|store|company|rank|revenue|sales|"
    r"gmv|total_revenue|net_revenue|gross_revenue|arr|mrr|profit|spend|actual|expected_output|"
    r"expected_result|balance|conversion|conversion_rate|repeat_rate|retention|churn|"
    r"ctr|cvr|aov|ltv|clicks|impressions|visits|sessions|orders|units|volume|score)\b",
    re.IGNORECASE,
)
_PINNED_SNAPSHOT_KEY_RE = re.compile(
    r'"(?:expected_rows|expected_output|expected_result|pinned_result|snapshot_date)"\s*:',
    re.IGNORECASE,
)


class LintViolation(BaseModel):
    """Single fail-closed diagnostic emitted by guidevault lint."""

    model_config = _STRICT_CONFIG

    guard: str
    path: str
    message: str
    line: int | None = None

    def format_diagnostic(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"[{self.guard}] {loc}: {self.message}"


class LintReport(BaseModel):
    """Structured result of running all 5 fail-closed lint guards."""

    model_config = _STRICT_CONFIG

    violations: tuple[LintViolation, ...]

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0


def _load_env_denylist() -> list[str]:
    raw = os.environ.get("GUIDEVAULT_CLEANROOM_DENYLIST", "")
    return [term.strip() for term in raw.split(",") if term.strip()]


def _iter_safe_vault_files(vault_root: Path, escaped_paths: set[str]) -> list[Path]:
    """Enumerate regular files inside vault_root without crossing escaping symlinks."""
    root_resolved = vault_root.resolve()
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        base = Path(dirpath)
        dirnames.sort()
        filenames.sort()

        safe_dirs: list[str] = []
        for dirname in dirnames:
            entry = base / dirname
            rel = entry.relative_to(root_resolved).as_posix()
            if rel in escaped_paths or entry.is_symlink():
                continue
            safe_dirs.append(dirname)
        dirnames[:] = safe_dirs

        for filename in filenames:
            entry = base / filename
            rel = entry.relative_to(root_resolved).as_posix()
            if rel in escaped_paths:
                continue
            if entry.is_symlink():
                target = entry.resolve(strict=False)
                if not target.is_relative_to(root_resolved):
                    continue
            if entry.is_file():
                files.append(entry)
    return sorted(files, key=lambda p: p.relative_to(root_resolved).as_posix())


def _is_zero_literal(numeric_text: str) -> bool:
    cleaned = numeric_text.replace(",", "").strip()
    try:
        return float(cleaned) == 0.0
    except ValueError:
        return False


def _is_policy_definition_table(header_line: str) -> bool:
    """Return True when Markdown table headers clearly describe policy tiers/SLAs/thresholds."""
    headers = [cell.strip() for cell in header_line.strip().strip("|").split("|") if cell.strip()]
    if not headers:
        return False
    normalized_headers = [h.replace("-", " ").replace("_", " ") for h in headers]
    if any(
        _SNAPSHOT_TABLE_HEADER_RE.search(raw) or _SNAPSHOT_TABLE_HEADER_RE.search(norm)
        for raw, norm in zip(headers, normalized_headers, strict=True)
    ):
        return False
    return any(
        _POLICY_TABLE_HEADER_RE.search(raw) or _POLICY_TABLE_HEADER_RE.search(norm)
        for raw, norm in zip(headers, normalized_headers, strict=True)
    )


def _scan_parametric_card(card: GuidanceCard) -> list[LintViolation]:
    """Guard 4: reject volatile totals, ranked Top-N answer lists, or pinned snapshots."""
    violations: list[LintViolation] = []
    rel = card.relative_path or f"guidance/{card.id}.md"
    lines = card.body.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    # Pass 1: Classify whole Markdown tables BEFORE scanning individual currency/numeric cells.
    policy_table_lines: set[int] = set()
    snapshot_table_lines: set[int] = set()
    idx = 0
    while idx + 1 < len(lines):
        if "|" in lines[idx] and _TABLE_SEP_RE.match(lines[idx + 1]):
            header_line = lines[idx]
            table_start = idx + 1  # 1-based line number
            numeric_rows = 0
            multi_pct_rows = 0
            row_idx = idx + 2
            while row_idx < len(lines) and "|" in lines[row_idx] and lines[row_idx].strip():
                row_text = lines[row_idx]
                cells = [cell.strip() for cell in row_text.strip().strip("|").split("|")]
                if any(_TABLE_NUMERIC_CELL_RE.match(cell) for cell in cells):
                    numeric_rows += 1
                if len(_PERCENT_LITERAL_RE.findall(row_text)) >= 2:
                    multi_pct_rows += 1
                row_idx += 1
            table_line_range = range(idx + 1, row_idx + 1)  # 1-based inclusive
            is_policy_table = _is_policy_definition_table(header_line)
            if is_policy_table:
                policy_table_lines.update(table_line_range)
            elif numeric_rows >= 2 or multi_pct_rows >= 1:
                snapshot_table_lines.update(table_line_range)
                violations.append(
                    LintViolation(
                        guard="parametric_rule",
                        path=rel,
                        line=table_start,
                        message="Pinned numeric result table snapshot detected in Guidance Card.",
                    )
                )
            idx = row_idx
            continue
        idx += 1

    # Pass 2: Scan non-table lines with policy/threshold sentence context classified FIRST.
    ranked_streak = 0
    ranked_start_line = 0
    pct_entity_streak = 0
    pct_entity_start_line = 0

    for line_no, line in enumerate(lines, start=1):
        if line_no in policy_table_lines or line_no in snapshot_table_lines:
            if ranked_streak >= 2:
                violations.append(
                    LintViolation(
                        guard="parametric_rule",
                        path=rel,
                        line=ranked_start_line,
                        message="Fixed ranked Top-N entity-value list detected in Guidance Card.",
                    )
                )
            ranked_streak = 0
            if pct_entity_streak >= 2:
                violations.append(
                    LintViolation(
                        guard="parametric_rule",
                        path=rel,
                        line=pct_entity_start_line,
                        message=(
                            "Pinned regional/entity percentage snapshot detected in Guidance Card."
                        ),
                    )
                )
            pct_entity_streak = 0
            continue

        has_threshold_ctx = bool(_THRESHOLD_CONTEXT_RE.search(line))
        has_snapshot_cue = bool(_SNAPSHOT_RESULT_CUE_RE.search(line))
        is_threshold_total_rule = bool(_THRESHOLD_QUALIFIER_BEFORE_TOTAL_RE.search(line)) and (
            not has_snapshot_cue
        )

        volatile_assertion = (not is_threshold_total_rule) and any(
            not _is_zero_literal(match.group(1))
            for match in _VOLATILE_TOTAL_ASSERTION_RE.finditer(line)
        )
        if volatile_assertion:
            violations.append(
                LintViolation(
                    guard="parametric_rule",
                    path=rel,
                    line=line_no,
                    message="Hard-coded volatile aggregate total assertion detected.",
                )
            )
        if _VOLATILE_CURRENCY_RE.search(line) and (
            volatile_assertion
            or (not has_threshold_ctx)
            or (has_snapshot_cue and not is_threshold_total_rule)
        ):
            violations.append(
                LintViolation(
                    guard="parametric_rule",
                    path=rel,
                    line=line_no,
                    message="Hard-coded volatile currency total detected in Guidance Card.",
                )
            )
        if _RANKED_TOP_N_INLINE_RE.search(line):
            violations.append(
                LintViolation(
                    guard="parametric_rule",
                    path=rel,
                    line=line_no,
                    message="Fixed ranked Top-N entity answer list detected.",
                )
            )
        if _PINNED_SNAPSHOT_KEY_RE.search(line):
            violations.append(
                LintViolation(
                    guard="parametric_rule",
                    path=rel,
                    line=line_no,
                    message="Pinned result snapshot payload detected in Guidance Card.",
                )
            )

        # Multi-percentage regional/metric snapshot on a single line:
        # Observed/pinned entity/region/period percentage snapshots take strict precedence over
        # descriptive participles like "(rounded)" or "(clamped)"; only explicit imperative
        # formatting/range rules or policy thresholds are exempted.
        labeled_pct_pairs = [
            match.group(1)
            for match in _LABELED_PCT_PAIR_RE.finditer(line)
            if match.group(1).lower() not in _NON_ENTITY_PCT_LABELS
        ]
        has_observed_pct_snapshot = has_snapshot_cue or len(labeled_pct_pairs) >= 2
        has_procedural_pct_rule = bool(_PROCEDURAL_PCT_RULE_RE.search(line))
        if len(_PERCENT_LITERAL_RE.findall(line)) >= 2 and (
            has_observed_pct_snapshot or (not has_threshold_ctx and not has_procedural_pct_rule)
        ):
            violations.append(
                LintViolation(
                    guard="parametric_rule",
                    path=rel,
                    line=line_no,
                    message="Pinned multi-percentage metric snapshot detected in Guidance Card.",
                )
            )

        if _RANKED_LIST_LINE_RE.match(line):
            if ranked_streak == 0:
                ranked_start_line = line_no
            ranked_streak += 1
        else:
            if ranked_streak >= 2:
                violations.append(
                    LintViolation(
                        guard="parametric_rule",
                        path=rel,
                        line=ranked_start_line,
                        message="Fixed ranked Top-N entity-value list detected in Guidance Card.",
                    )
                )
            ranked_streak = 0

        if _ENTITY_PCT_LINE_RE.match(line) and not has_threshold_ctx:
            if pct_entity_streak == 0:
                pct_entity_start_line = line_no
            pct_entity_streak += 1
        else:
            if pct_entity_streak >= 2:
                violations.append(
                    LintViolation(
                        guard="parametric_rule",
                        path=rel,
                        line=pct_entity_start_line,
                        message=(
                            "Pinned regional/entity percentage snapshot detected in Guidance Card."
                        ),
                    )
                )
            pct_entity_streak = 0

    if ranked_streak >= 2:
        violations.append(
            LintViolation(
                guard="parametric_rule",
                path=rel,
                line=ranked_start_line,
                message="Fixed ranked Top-N entity-value list detected in Guidance Card.",
            )
        )
    if pct_entity_streak >= 2:
        violations.append(
            LintViolation(
                guard="parametric_rule",
                path=rel,
                line=pct_entity_start_line,
                message="Pinned regional/entity percentage snapshot detected in Guidance Card.",
            )
        )

    return violations


def _scan_cleanroom_and_secrets(
    vault_root: Path,
    safe_files: Sequence[Path],
    extra_denylist: Sequence[str],
) -> list[LintViolation]:
    """Guard 5: block secrets, tokens, DB blobs, .env files, home paths, and denylist terms."""
    violations: list[LintViolation] = []
    terms = [
        *[t.strip() for t in extra_denylist if t.strip()],
        *_load_env_denylist(),
    ]
    denylist_patterns = [(term, re.compile(re.escape(term), re.IGNORECASE)) for term in terms]

    for file_path in safe_files:
        rel = file_path.relative_to(vault_root).as_posix()
        name = file_path.name
        suffix = file_path.suffix.lower()

        if suffix in _FORBIDDEN_DB_SUFFIXES:
            violations.append(
                LintViolation(
                    guard="cleanroom_and_secrets",
                    path=rel,
                    message="Committed SQLite/DB binary artifact is forbidden.",
                )
            )
            continue

        if (name == ".env" or name.startswith(".env.")) and name not in _ALLOWED_ENV_FILENAMES:
            violations.append(
                LintViolation(
                    guard="cleanroom_and_secrets",
                    path=rel,
                    message="Committed environment secret file is forbidden.",
                )
            )
            continue

        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            violations.append(
                LintViolation(
                    guard="cleanroom_and_secrets",
                    path=rel,
                    message=f"Unable to read vault file: {exc}",
                )
            )
            continue

        if b"\x00" in raw_bytes:
            continue

        text = raw_bytes.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in _SECRET_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        LintViolation(
                            guard="cleanroom_and_secrets",
                            path=rel,
                            line=lineno,
                            message=f"Clean-room/secret rule '{rule_name}' matched.",
                        )
                    )
            for env_match in _NON_EMPTY_ENV_ASSIGN_RE.finditer(line):
                assigned = env_match.group(2).strip().strip("\"'")
                if assigned:
                    violations.append(
                        LintViolation(
                            guard="cleanroom_and_secrets",
                            path=rel,
                            line=lineno,
                            message=f"Non-empty secret env assignment '{env_match.group(1)}'.",
                        )
                    )
            for term, term_pattern in denylist_patterns:
                if term_pattern.search(line):
                    violations.append(
                        LintViolation(
                            guard="cleanroom_and_secrets",
                            path=rel,
                            line=lineno,
                            message=f"Clean-room denylist term '{term}' matched.",
                        )
                    )

    return violations


def lint_vault(
    vault_root: Path | str,
    *,
    extra_denylist: Sequence[str] = (),
    ignore_pending_approval_for: str | None = None,
) -> LintReport:
    """Run all 5 fail-closed lint guards over a Guidance Vault."""
    root = Path(vault_root)
    violations: list[LintViolation] = []

    if not root.is_dir():
        return LintReport(
            violations=(
                LintViolation(
                    guard="path_fence",
                    path=".",
                    message="Vault root directory does not exist.",
                ),
            )
        )

    root_resolved = root.resolve()

    # Guard 1: Path fence
    escaped = scan_path_fence(root_resolved)
    escaped_set = set(escaped)
    for rel in escaped:
        violations.append(
            LintViolation(
                guard="path_fence",
                path=rel,
                message="Symlink or path escapes <vault-root>.",
            )
        )

    safe_files = _iter_safe_vault_files(root_resolved, escaped_set)

    # Guard 2: Strict schema (extra="forbid") & unique IDs across vault folders
    seen_ids: dict[str, str] = {}
    parsed_cards: list[GuidanceCard] = []

    for file_path in safe_files:
        rel = file_path.relative_to(root_resolved).as_posix()
        parts = Path(rel).parts
        if not parts or file_path.suffix.lower() != ".md":
            continue
        folder = parts[0]
        if folder not in {"guidance", "world", "retros"}:
            continue

        try:
            fm_data, body = parse_markdown_frontmatter(
                file_path.read_text(encoding="utf-8"),
                source_label=rel,
            )
        except GuidevaultError as exc:
            violations.append(
                LintViolation(
                    guard="schema_and_ids",
                    path=rel,
                    message=exc.message,
                )
            )
            continue

        doc_id: str | None = None
        if folder == "guidance":
            try:
                fm = GuidanceCardFrontmatter.model_validate(fm_data)
            except ValidationError as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid Guidance Card schema: {exc}",
                    )
                )
                continue
            doc_id = fm.id
            if fm.source_retro is not None and (
                ".." in Path(fm.source_retro).parts or Path(fm.source_retro).is_absolute()
            ):
                violations.append(
                    LintViolation(
                        guard="path_fence",
                        path=rel,
                        message=f"source_retro {fm.source_retro!r} contains disallowed traversal.",
                    )
                )
            parsed_cards.append(
                GuidanceCard(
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
            )
        elif folder == "world":
            try:
                w_fm = WorldFactFrontmatter.model_validate(fm_data)
            except ValidationError as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid World Fact schema: {exc}",
                    )
                )
                continue
            doc_id = w_fm.id
        else:
            try:
                r_fm = IncidentRetroFrontmatter.model_validate(fm_data)
            except ValidationError as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid Incident Retro schema: {exc}",
                    )
                )
                continue
            doc_id = r_fm.id

        if doc_id in seen_ids:
            violations.append(
                LintViolation(
                    guard="schema_and_ids",
                    path=rel,
                    message=(
                        f"Duplicate vault id {doc_id!r} (already defined in {seen_ids[doc_id]})."
                    ),
                )
            )
        else:
            seen_ids[doc_id] = rel

    # Guard 3: Approval integrity (TAMPER_OR_UNAPPROVED)
    ledger_ok = True
    approvals_map = {}
    try:
        approvals_map = latest_approvals(load_approvals(root))
    except (TamperOrUnapprovedError, GuidevaultError) as exc:
        ledger_ok = False
        violations.append(
            LintViolation(
                guard="approval_integrity",
                path="state/approvals.jsonl",
                message=str(exc),
            )
        )

    if ledger_ok:
        for card in sorted(parsed_cards, key=lambda c: c.id):
            if card.status is not GuidanceCardStatus.ACTIVE:
                continue
            if ignore_pending_approval_for is not None and card.id == ignore_pending_approval_for:
                continue
            rel = card.relative_path or f"guidance/{card.id}.md"
            latest = approvals_map.get(card.id)
            if latest is None:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=rel,
                        message=(
                            f"TAMPER_OR_UNAPPROVED: active card {card.id!r} has no Approval Record."
                        ),
                    )
                )
            elif latest.action is not ApprovalAction.APPROVE:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=rel,
                        message=(
                            f"TAMPER_OR_UNAPPROVED: active card {card.id!r} "
                            f"is revoked (latest action: {latest.action})."
                        ),
                    )
                )
            elif latest.spec_hash != card.spec_hash:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=rel,
                        message=(
                            f"TAMPER_OR_UNAPPROVED: active card {card.id!r} spec_hash mismatch."
                        ),
                    )
                )

    # Guard 4: Parametric rule scanner (guidance/ cards only)
    for card in sorted(parsed_cards, key=lambda c: c.id):
        violations.extend(_scan_parametric_card(card))

    # Guard 5: Clean-room & secret scanner (entire vault)
    violations.extend(_scan_cleanroom_and_secrets(root_resolved, safe_files, extra_denylist))

    ordered = tuple(sorted(violations, key=lambda v: (v.guard, v.path, v.line or 0, v.message)))
    return LintReport(violations=ordered)


__all__ = [
    "LintReport",
    "LintViolation",
    "lint_vault",
]
