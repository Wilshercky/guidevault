"""Five fail-closed lint guards for Guidance Vault integrity and hygiene."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from guidevault.compiler import (
    extract_fenced_blocks,
    parse_review_note_invariants,
    parse_review_note_oracle,
)
from guidevault.errors import (
    CompileError,
    GuidevaultError,
    MissingDomainPackError,
    TamperOrUnapprovedError,
    UnknownCheckKindError,
)
from guidevault.models import (
    ApprovalAction,
    ChecksSpec,
    GuidanceCard,
    GuidanceCardFrontmatter,
    GuidanceCardStatus,
    IncidentRetroFrontmatter,
    ReviewNote,
    ReviewNoteFrontmatter,
    SweepProfile,
    WorldFactFrontmatter,
    is_sweep_profile_yaml_mapping,
)
from guidevault.registry import DomainPackRegistry
from guidevault.review_note import (
    find_missing_review_note_file_refs,
    parse_review_note_sections,
    validate_review_note_relpath_on_disk,
)
from guidevault.vault import (
    latest_approvals,
    load_approvals,
    parse_markdown_frontmatter,
    safe_load_unique_yaml,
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
    ("pii-email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("pii-ssn", re.compile(r"(?<![0-9A-Fa-f-])\d{3}-\d{2}-\d{4}(?![0-9A-Fa-f-])")),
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
    r'"?(?:expected_rows|expected_output|expected_result|pinned_result|snapshot_date)"?\s*:',
    re.IGNORECASE,
)

# Guard 4 M2 extensions: pinned filter/date/LIMIT literals & trace entity names.
_PINNED_SQL_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)
_POLICY_LIMIT_PREFIX_RE = re.compile(
    r"\b(?:rate|retry|retries|time|size|char|character|token|budget|credit|spend|"
    r"order|daily|monthly|weekly|annual|upper|lower|max|maximum|min|minimum|"
    r"approval|row|memory|timeout)\s+limit\s+\d+\b",
    re.IGNORECASE,
)
_PINNED_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b")
_PINNED_YEAR_MONTH_RE = re.compile(r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b")
_PINNED_QUARTER_YEAR_RE = re.compile(
    r"\b(?:Q[1-4]\s*[-/]?\s*(?:19|20)\d{2}|(?:19|20)\d{2}\s*[-/]?\s*Q[1-4]|FY\s*(?:19|20)?\d{2})\b",
    re.IGNORECASE,
)
_PINNED_MONTH_YEAR_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_PINNED_YEAR_FILTER_RE = re.compile(
    r"\b(?:year|order_date|created_at|updated_at|event_date|date|period|timestamp)"
    r"\s*(?:=|>=|<=|>|<|BETWEEN)\s*['\"]?(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_VOLATILE_FILTER_COLS = (
    r"(?:region|country|country_code|market|territory|customer|customer_name|customer_id|"
    r"client|client_name|client_id|account|account_name|account_id|merchant|merchant_name|"
    r"merchant_id|vendor|vendor_name|store|store_id|company|company_name|product|product_name|"
    r"product_id|sku|city|segment|channel|tenant_id|org_id|user_id)"
)
_PINNED_SQL_FILTER_RE = re.compile(
    rf"\b{_VOLATILE_FILTER_COLS}\s*"
    r"(?:(?:=|!=|<>|LIKE|ILIKE)\s*(?:'[^']+'|\"[^\"]+\"|\d+)"
    r"|IN\s*\(\s*(?:'[^']+'|\"[^\"]+\"|\d+))",
    re.IGNORECASE,
)
_PINNED_YAML_FILTER_RE = re.compile(
    rf"^\s*(?:-\s*)?{_VOLATILE_FILTER_COLS}\s*:\s*['\"]?"
    r"(?!\{\{|:|\$)[A-Za-z0-9][A-Za-z0-9 _.-]*['\"]?\s*$",
    re.IGNORECASE,
)
_PINNED_PROSE_REGION_RE = re.compile(
    r"\b(?i:filter(?:ed)?\s+(?:to|by|for|on)|only\s+(?:include|for|in)"
    r"|hardcode(?:d)?\s+(?:to|for)?)\s+(?i:region\s+|country\s+|market\s+)?"
    r"(?:EMEA|APAC|AMER|LATAM|NA|US|EU|UK)\b"
)
_CORP_ENTITY_NAME_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9&]+(?:\s+[A-Z][A-Za-z0-9&]+){0,3}\s+"
    r"(?:Corp\.?|Inc\.?|LLC|Ltd\.?|GmbH|PLC|Co\.?)\b"
)
_CONCRETE_ENTITY_ID_RE = re.compile(
    r"\b(?:cust|customer|acct|account|ord|order|merch|merchant|user|usr|tenant|org|inv|trace)"
    r"[_-]\d{2,}\b",
    re.IGNORECASE,
)
_PINNED_PROSE_ENTITY_RE = re.compile(
    r"\b(?i:for|exclude|include|only)\s+"
    r"(?i:customer|client|account|merchant|vendor|company)\s+"
    r"['\"]?([A-Z][A-Za-z0-9_-]{2,})['\"]?"
)
_NON_ENTITY_ACRONYMS: frozenset[str] = frozenset(
    {
        "API",
        "AOV",
        "ARR",
        "CSV",
        "CTR",
        "CVR",
        "GMV",
        "HTML",
        "ID",
        "JSON",
        "KPI",
        "LTV",
        "MRR",
        "SLA",
        "SQL",
        "URL",
        "UTC",
        "VIP",
        "YAML",
    }
)
_YAML_FENCE_OPEN_RE = re.compile(
    r"^[ \t]{0,3}(`{3,}|~{3,})[ \t]*(ya?ml)(?:[ \t]+([A-Za-z0-9_-]+))?[ \t]*$",
    re.IGNORECASE,
)


class LintSeverity(StrEnum):
    """Severity level for a guidevault lint diagnostic."""

    ERROR = "error"
    WARNING = "warning"


class LintViolation(BaseModel):
    """Single fail-closed or warn-only diagnostic emitted by guidevault lint."""

    model_config = _STRICT_CONFIG

    guard: str
    path: str
    message: str
    line: int | None = None
    severity: LintSeverity = LintSeverity.ERROR

    def format_diagnostic(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        if self.severity is LintSeverity.WARNING:
            return f"[WARNING][{self.guard}] {loc}: {self.message}"
        return f"[{self.guard}] {loc}: {self.message}"


class LintReport(BaseModel):
    """Structured result of running all 5 fail-closed lint guards."""

    model_config = _STRICT_CONFIG

    violations: tuple[LintViolation, ...]
    warnings: tuple[LintViolation, ...] = ()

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


def _is_sweep_profile_yaml(parsed: Any) -> bool:
    """Return True when parsed YAML strictly validates as a SweepProfile with >= 1 slice."""
    return is_sweep_profile_yaml_mapping(parsed)


def _is_invariant_yaml(parsed: Any) -> bool:
    """Return True when parsed YAML represents Property Invariant definition(s)."""
    items: list[Any] = cast(list[Any], parsed) if isinstance(parsed, list) else [parsed]
    if not items:
        return False
    for raw_item in items:
        if not isinstance(raw_item, dict):
            return False
        typed_item = cast(dict[Any, Any], raw_item)
        kind_val = typed_item.get("kind")
        if not isinstance(kind_val, str) or not kind_val.strip():
            return False
    return True


def _classify_fenced_yaml_blocks(
    lines: Sequence[str],
    *,
    allow_invariant_params: bool,
    allow_sweep_profile: bool,
) -> tuple[set[int], set[int]]:
    """Return 1-based line sets for permitted Sweep Profile slices and Invariant param blocks."""
    sweep_lines: set[int] = set()
    invariant_lines: set[int] = set()
    if not allow_invariant_params and not allow_sweep_profile:
        return sweep_lines, invariant_lines

    idx = 0
    while idx < len(lines):
        open_match = _YAML_FENCE_OPEN_RE.match(lines[idx])
        if open_match is None or not open_match.group(2):
            idx += 1
            continue
        fence_char = open_match.group(1)[0]
        fence_len = len(open_match.group(1))
        block_start = idx + 1
        end_idx = block_start
        while end_idx < len(lines):
            stripped = lines[end_idx].strip()
            if stripped.startswith(fence_char * fence_len) and stripped.strip(fence_char) == "":
                break
            end_idx += 1
        block_text = "\n".join(lines[block_start:end_idx])
        try:
            parsed: Any = yaml.safe_load(block_text)
        except yaml.YAMLError:
            parsed = None

        if allow_sweep_profile and _is_sweep_profile_yaml(parsed):
            # Only exempt lines inside the slices: section (never name:/description: headers).
            slices_start: int | None = None
            for scan_idx in range(block_start, end_idx):
                if re.match(r"^\s*slices\s*:", lines[scan_idx]):
                    slices_start = scan_idx + 1  # 1-based line number
                    break
            if slices_start is not None:
                sweep_lines.update(range(slices_start, end_idx + 1))
        elif allow_invariant_params and _is_invariant_yaml(parsed):
            invariant_lines.update(range(block_start + 1, end_idx + 1))

        idx = end_idx + 1

    return sweep_lines, invariant_lines


def _scan_parametric_text(
    text: str,
    *,
    rel: str,
    severity: LintSeverity = LintSeverity.ERROR,
    line_offset: int = 0,
    allow_invariant_params: bool = False,
    allow_sweep_profile: bool = False,
    subject_label: str = "Guidance Card",
) -> list[LintViolation]:
    """Guard 4: scan text for volatile totals, Top-N lists, entities, and pinned literals."""
    violations: list[LintViolation] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    def _emit(line_no: int, message: str) -> None:
        violations.append(
            LintViolation(
                guard="parametric_rule",
                path=rel,
                line=line_offset + line_no,
                message=message,
                severity=severity,
            )
        )

    sweep_lines, invariant_lines = _classify_fenced_yaml_blocks(
        lines,
        allow_invariant_params=allow_invariant_params,
        allow_sweep_profile=allow_sweep_profile,
    )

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
                _emit(
                    table_start,
                    f"Pinned numeric result table snapshot detected in {subject_label}.",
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
                _emit(
                    ranked_start_line,
                    f"Fixed ranked Top-N entity-value list detected in {subject_label}.",
                )
            ranked_streak = 0
            if pct_entity_streak >= 2:
                _emit(
                    pct_entity_start_line,
                    f"Pinned regional/entity percentage snapshot detected in {subject_label}.",
                )
            pct_entity_streak = 0
            continue

        in_sweep_block = line_no in sweep_lines
        in_invariant_block = line_no in invariant_lines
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
            _emit(line_no, "Hard-coded volatile aggregate total assertion detected.")
        if _VOLATILE_CURRENCY_RE.search(line) and (
            volatile_assertion
            or (not has_threshold_ctx)
            or (has_snapshot_cue and not is_threshold_total_rule)
        ):
            _emit(line_no, f"Hard-coded volatile currency total detected in {subject_label}.")
        if _RANKED_TOP_N_INLINE_RE.search(line):
            _emit(line_no, "Fixed ranked Top-N entity answer list detected.")
        if _PINNED_SNAPSHOT_KEY_RE.search(line):
            _emit(line_no, f"Pinned result snapshot payload detected in {subject_label}.")

        # Multi-percentage regional/metric snapshot on a single line:
        # Observed/pinned entity/region/period percentage snapshots take strict precedence over
        # descriptive participles like "(rounded)" or "(clamped)"; only explicit imperative
        # formatting/range rules, policy thresholds, or invariant schema bounds are exempted.
        labeled_pct_pairs = [
            match.group(1)
            for match in _LABELED_PCT_PAIR_RE.finditer(line)
            if match.group(1).lower() not in _NON_ENTITY_PCT_LABELS
        ]
        has_observed_pct_snapshot = has_snapshot_cue or len(labeled_pct_pairs) >= 2
        has_procedural_pct_rule = bool(_PROCEDURAL_PCT_RULE_RE.search(line))
        if len(_PERCENT_LITERAL_RE.findall(line)) >= 2 and (
            has_observed_pct_snapshot
            or (not has_threshold_ctx and not has_procedural_pct_rule and not in_invariant_block)
        ):
            _emit(line_no, f"Pinned multi-percentage metric snapshot detected in {subject_label}.")

        # Corporate trace entity names are never permitted in rules (even inside Sweep Profiles).
        if _CORP_ENTITY_NAME_RE.search(line):
            _emit(line_no, f"Trace entity name detected in {subject_label}.")

        # New M2 checks: pinned LIMIT, date/period, filter literals & concrete entity IDs
        # (synthetic slice inputs inside Sweep Profile slices are exempted).
        if not in_sweep_block:
            if _PINNED_SQL_LIMIT_RE.search(line) and not _POLICY_LIMIT_PREFIX_RE.search(line):
                _emit(line_no, f"Pinned numeric LIMIT literal detected in {subject_label}.")

            if (
                _PINNED_ISO_DATE_RE.search(line)
                or _PINNED_YEAR_MONTH_RE.search(line)
                or _PINNED_QUARTER_YEAR_RE.search(line)
                or _PINNED_MONTH_YEAR_RE.search(line)
                or _PINNED_YEAR_FILTER_RE.search(line)
            ):
                _emit(line_no, f"Pinned date or period literal detected in {subject_label}.")

            if (
                _PINNED_SQL_FILTER_RE.search(line)
                or _PINNED_YAML_FILTER_RE.search(line)
                or _PINNED_PROSE_REGION_RE.search(line)
            ):
                _emit(line_no, f"Pinned filter literal detected in {subject_label}.")

            prose_entity_match = _PINNED_PROSE_ENTITY_RE.search(line)
            has_prose_entity = (
                prose_entity_match is not None
                and prose_entity_match.group(1) not in _NON_ENTITY_ACRONYMS
            )
            if _CONCRETE_ENTITY_ID_RE.search(line) or has_prose_entity:
                _emit(line_no, f"Trace entity name or concrete ID detected in {subject_label}.")

        if _RANKED_LIST_LINE_RE.match(line):
            if ranked_streak == 0:
                ranked_start_line = line_no
            ranked_streak += 1
        else:
            if ranked_streak >= 2:
                _emit(
                    ranked_start_line,
                    f"Fixed ranked Top-N entity-value list detected in {subject_label}.",
                )
            ranked_streak = 0

        if _ENTITY_PCT_LINE_RE.match(line) and not has_threshold_ctx:
            if pct_entity_streak == 0:
                pct_entity_start_line = line_no
            pct_entity_streak += 1
        else:
            if pct_entity_streak >= 2:
                _emit(
                    pct_entity_start_line,
                    f"Pinned regional/entity percentage snapshot detected in {subject_label}.",
                )
            pct_entity_streak = 0

    if ranked_streak >= 2:
        _emit(
            ranked_start_line,
            f"Fixed ranked Top-N entity-value list detected in {subject_label}.",
        )
    if pct_entity_streak >= 2:
        _emit(
            pct_entity_start_line,
            f"Pinned regional/entity percentage snapshot detected in {subject_label}.",
        )

    return violations


def _scan_parametric_card(card: GuidanceCard) -> list[LintViolation]:
    """Guard 4: reject volatile totals, ranked Top-N answer lists, or pinned snapshots."""
    rel = card.relative_path or f"guidance/{card.id}.md"
    return _scan_parametric_text(
        card.body,
        rel=rel,
        severity=LintSeverity.ERROR,
        line_offset=0,
        allow_invariant_params=False,
        allow_sweep_profile=False,
        subject_label="Guidance Card",
    )


def _scan_parametric_review_note(
    note: ReviewNote,
) -> tuple[list[LintViolation], list[LintViolation]]:
    """Split Guard 4 for Review Notes: warn-only in Section 1, hard-fail in Sections 2-4."""
    rel = note.relative_path or f"inbox/{note.frontmatter.target_card_id}.md"
    sec = note.sections

    warnings = _scan_parametric_text(
        sec.what_went_wrong.content,
        rel=rel,
        severity=LintSeverity.WARNING,
        line_offset=sec.what_went_wrong.content_start_line - 1,
        allow_invariant_params=False,
        allow_sweep_profile=False,
        subject_label="Review Note Section 1",
    )

    errors: list[LintViolation] = []
    errors.extend(
        _scan_parametric_text(
            sec.general_rule.content,
            rel=rel,
            severity=LintSeverity.ERROR,
            line_offset=sec.general_rule.content_start_line - 1,
            allow_invariant_params=False,
            allow_sweep_profile=False,
            subject_label="Review Note Section 2",
        )
    )
    errors.extend(
        _scan_parametric_text(
            sec.property_invariants.content,
            rel=rel,
            severity=LintSeverity.ERROR,
            line_offset=sec.property_invariants.content_start_line - 1,
            allow_invariant_params=True,
            allow_sweep_profile=True,
            subject_label="Review Note Section 3",
        )
    )
    errors.extend(
        _scan_parametric_text(
            sec.dynamic_oracle.content,
            rel=rel,
            severity=LintSeverity.ERROR,
            line_offset=sec.dynamic_oracle.content_start_line - 1,
            allow_invariant_params=False,
            allow_sweep_profile=True,
            subject_label="Review Note Section 4",
        )
    )
    return errors, warnings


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
    registry: DomainPackRegistry | None = None,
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

    # Guard 2: Strict schema (extra="forbid") & unique IDs across vault folders (+ inbox/)
    seen_ids: dict[str, str] = {}
    parsed_cards: list[GuidanceCard] = []
    parsed_review_notes: list[ReviewNote] = []
    parsed_checks: list[tuple[str, ChecksSpec]] = []
    warnings: list[LintViolation] = []

    for file_path in safe_files:
        rel = file_path.relative_to(root_resolved).as_posix()
        parts = Path(rel).parts
        if not parts:
            continue
        folder = parts[0]

        # Validate world/sweeps/*.yaml files strictly
        if (
            folder == "world"
            and len(parts) == 3
            and parts[1] == "sweeps"
            and file_path.suffix.lower() == ".yaml"
        ):
            if file_path.is_symlink():
                violations.append(
                    LintViolation(
                        guard="path_fence",
                        path=rel,
                        message="Sweep Profile file in world/sweeps/ must not be a symlink.",
                    )
                )
                continue
            try:
                raw_sweep: Any = safe_load_unique_yaml(file_path.read_text(encoding="utf-8"))
                candidate_sw: Any
                if isinstance(raw_sweep, dict) and "sweep_profile" in raw_sweep:
                    typed_sw = cast(dict[Any, Any], raw_sweep)
                    if set(typed_sw.keys()) != {"sweep_profile"}:
                        raise ValueError("Unexpected keys alongside 'sweep_profile'.")
                    candidate_sw = typed_sw["sweep_profile"]
                else:
                    candidate_sw = cast(Any, raw_sweep)
                sw_profile = SweepProfile.model_validate(candidate_sw)
                if sw_profile.name != file_path.stem:
                    raise ValueError(
                        f"Sweep Profile name {sw_profile.name!r} != filename {file_path.stem!r}."
                    )
                if not sw_profile.slices:
                    raise ValueError("Sweep Profile must contain at least one slice.")
            except (yaml.YAMLError, ValidationError, ValueError) as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid Sweep Profile YAML: {exc}",
                    )
                )
            continue

        # Validate evalsets/*.checks.json files strictly
        if folder == "evalsets" and file_path.name.endswith(".checks.json"):
            if file_path.is_symlink():
                violations.append(
                    LintViolation(
                        guard="path_fence",
                        path=rel,
                        message="Compiled checks.json in evalsets/ must not be a symlink.",
                    )
                )
                continue
            expected_card_id = file_path.name[: -len(".checks.json")]
            try:
                raw_checks: Any = json.loads(file_path.read_text(encoding="utf-8"))
                checks_spec = ChecksSpec.model_validate(raw_checks)
                if checks_spec.card_id != expected_card_id:
                    raise ValueError(
                        f"card_id {checks_spec.card_id!r} != filename {expected_card_id!r}."
                    )
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid checks.json schema: {exc}",
                    )
                )
                continue
            paired_evalset = root_resolved / "evalsets" / f"{expected_card_id}.evalset.json"
            if not paired_evalset.is_file() or paired_evalset.is_symlink():
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=(
                            f"Missing paired evalsets/{expected_card_id}.evalset.json for {rel}."
                        ),
                    )
                )
            else:
                try:
                    raw_evalset: Any = json.loads(paired_evalset.read_text(encoding="utf-8"))
                    if not isinstance(raw_evalset, dict):
                        raise ValueError("evalset.json must be a JSON object.")
                    typed_evalset = cast(dict[Any, Any], raw_evalset)
                    if typed_evalset.get("eval_set_id") != checks_spec.eval_set_id:
                        raise ValueError("eval_set_id mismatch with checks.json.")
                    raw_cases = typed_evalset.get("eval_cases")
                    if not isinstance(raw_cases, list):
                        raise ValueError("evalset.json 'eval_cases' must be a list.")
                    eval_cases_list = cast(list[Any], raw_cases)
                    if len(eval_cases_list) != len(checks_spec.cases):
                        raise ValueError(
                            f"eval_cases count ({len(eval_cases_list)}) differs from "
                            f"checks.json cases ({len(checks_spec.cases)})."
                        )
                    for ec_item, chk_case in zip(
                        eval_cases_list,
                        checks_spec.cases,
                        strict=True,
                    ):
                        if not isinstance(ec_item, dict):
                            raise ValueError("eval_cases entries must be JSON objects.")
                        ec_dict = cast(dict[Any, Any], ec_item)
                        if ec_dict.get("eval_id") != chk_case.eval_id:
                            raise ValueError(
                                f"eval_id mismatch: evalset has {ec_dict.get('eval_id')!r}, "
                                f"checks.json has {chk_case.eval_id!r}."
                            )
                        conv = ec_dict.get("conversation")
                        if not isinstance(conv, list):
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} must contain exactly one "
                                "conversation turn."
                            )
                        conv_list = cast(list[Any], conv)
                        if len(conv_list) != 1 or not isinstance(conv_list[0], dict):
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} must contain exactly one "
                                "conversation turn."
                            )
                        conv0 = cast(dict[Any, Any], conv_list[0])
                        uc = conv0.get("user_content")
                        if not isinstance(uc, dict):
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} missing user_content."
                            )
                        uc_dict = cast(dict[Any, Any], uc)
                        if uc_dict.get("role") != "user":
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} user_content.role must be 'user'."
                            )
                        uc_parts = uc_dict.get("parts")
                        if not isinstance(uc_parts, list):
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} user_content.parts must contain "
                                "exactly one text part."
                            )
                        uc_parts_list = cast(list[Any], uc_parts)
                        if len(uc_parts_list) != 1 or not isinstance(uc_parts_list[0], dict):
                            raise ValueError(
                                f"eval_case {chk_case.eval_id!r} user_content.parts must contain "
                                "exactly one text part."
                            )
                        uc_part0 = cast(dict[Any, Any], uc_parts_list[0])
                        if (
                            set(uc_part0.keys()) != {"text"}
                            or uc_part0.get("text") != chk_case.user_prompt
                        ):
                            raise ValueError(
                                f"Expanded user prompt drift for eval_id {chk_case.eval_id!r} "
                                "between evalset.json and checks.json."
                            )
                except (json.JSONDecodeError, ValueError) as exc:
                    violations.append(
                        LintViolation(
                            guard="schema_and_ids",
                            path=f"evalsets/{expected_card_id}.evalset.json",
                            message=f"Invalid paired evalset.json: {exc}",
                        )
                    )
            parsed_checks.append((rel, checks_spec))
            continue

        if file_path.suffix.lower() != ".md":
            continue
        if folder not in {"guidance", "world", "retros", "inbox"}:
            continue

        raw_text = file_path.read_text(encoding="utf-8")
        try:
            fm_data, body = parse_markdown_frontmatter(
                raw_text,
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

        if folder == "inbox":
            if file_path.is_symlink():
                violations.append(
                    LintViolation(
                        guard="path_fence",
                        path=rel,
                        message="Review Note in inbox/ must not be a symlink.",
                    )
                )
            # Guard 1: validate trace_html & source_retro relative paths and symlinks on disk.
            trace_html_raw = fm_data.get("trace_html")
            trace_html_path_bad = False
            if isinstance(trace_html_raw, str):
                try:
                    validate_review_note_relpath_on_disk(
                        root_resolved,
                        trace_html_raw,
                        field_name="trace_html",
                        require_traces_html=True,
                    )
                except GuidevaultError as exc:
                    trace_html_path_bad = True
                    violations.append(
                        LintViolation(
                            guard="path_fence",
                            path=rel,
                            message=exc.message,
                        )
                    )

            source_retro_raw = fm_data.get("source_retro")
            source_retro_path_bad = False
            if isinstance(source_retro_raw, str):
                try:
                    validate_review_note_relpath_on_disk(
                        root_resolved,
                        source_retro_raw,
                        field_name="source_retro",
                        require_traces_html=False,
                    )
                except GuidevaultError as exc:
                    source_retro_path_bad = True
                    violations.append(
                        LintViolation(
                            guard="path_fence",
                            path=rel,
                            message=exc.message,
                        )
                    )

            fm_for_schema = dict(fm_data)
            if trace_html_path_bad:
                fm_for_schema["trace_html"] = None
            if source_retro_path_bad:
                fm_for_schema["source_retro"] = None

            try:
                rn_fm = ReviewNoteFrontmatter.model_validate(fm_for_schema)
            except ValidationError as exc:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=f"Invalid Review Note schema: {exc}",
                    )
                )
                continue

            # Check explicit file references (trace_html & path-form source_retro) exist on disk.
            missing_file_refs = find_missing_review_note_file_refs(root_resolved, rn_fm)
            for ref_msg in missing_file_refs:
                if rn_fm.status is GuidanceCardStatus.ACTIVE:
                    violations.append(
                        LintViolation(
                            guard="schema_and_ids",
                            path=rel,
                            message=ref_msg,
                            severity=LintSeverity.ERROR,
                        )
                    )
                else:
                    warnings.append(
                        LintViolation(
                            guard="schema_and_ids",
                            path=rel,
                            message=ref_msg,
                            severity=LintSeverity.WARNING,
                        )
                    )

            norm_lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            body_start = 1
            for idx_line in range(1, len(norm_lines)):
                if norm_lines[idx_line].strip() == "---":
                    body_start = idx_line + 2
                    break

            try:
                sections = parse_review_note_sections(
                    body,
                    source_label=rel,
                    body_start_line=body_start,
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

            note = ReviewNote(
                frontmatter=rn_fm,
                sections=sections,
                body=body,
                relative_path=rel,
            )
            if rn_fm.status is GuidanceCardStatus.ACTIVE and not note.is_promotion_ready:
                violations.append(
                    LintViolation(
                        guard="schema_and_ids",
                        path=rel,
                        message=(
                            "Active Review Note requires a non-empty General rule (Section 2) "
                            "and >= 1 Property Invariant (Section 3) or Dynamic Oracle (Section 4)."
                        ),
                    )
                )

            # N3: Validate explicitly tagged `yaml invariants` / `yaml oracle` blocks if present
            structured_diags = _lint_explicit_structured_blocks(note, registry=registry)
            for diag_msg in structured_diags:
                if rn_fm.status is GuidanceCardStatus.ACTIVE:
                    violations.append(
                        LintViolation(
                            guard="schema_and_ids",
                            path=rel,
                            message=diag_msg,
                            severity=LintSeverity.ERROR,
                        )
                    )
                else:
                    warnings.append(
                        LintViolation(
                            guard="schema_and_ids",
                            path=rel,
                            message=diag_msg,
                            severity=LintSeverity.WARNING,
                        )
                    )
            parsed_review_notes.append(note)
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

        cards_by_id = {c.id: c for c in parsed_cards}
        for checks_rel, checks_spec in sorted(parsed_checks, key=lambda item: item[0]):
            if (
                ignore_pending_approval_for is not None
                and checks_spec.card_id == ignore_pending_approval_for
            ):
                continue
            target_card = cards_by_id.get(checks_spec.card_id)
            latest = approvals_map.get(checks_spec.card_id)
            if target_card is None:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=checks_rel,
                        message=(
                            f"STALE_EVAL_SPEC: Guidance Card {checks_spec.card_id!r} "
                            "not found in guidance/."
                        ),
                    )
                )
            elif target_card.status is not GuidanceCardStatus.ACTIVE:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=checks_rel,
                        message=(
                            f"STALE_EVAL_SPEC: Guidance Card {checks_spec.card_id!r} "
                            f"is not active (status={target_card.status})."
                        ),
                    )
                )
            elif latest is None or latest.action is not ApprovalAction.APPROVE:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=checks_rel,
                        message=(
                            f"STALE_EVAL_SPEC: Guidance Card {checks_spec.card_id!r} "
                            "has no active approve Approval Record."
                        ),
                    )
                )
            elif latest.spec_hash != target_card.spec_hash:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=checks_rel,
                        message=(
                            f"STALE_EVAL_SPEC: Guidance Card {checks_spec.card_id!r} "
                            "on disk differs from its latest approved spec_hash."
                        ),
                    )
                )
            elif checks_spec.card_spec_hash != latest.spec_hash:
                violations.append(
                    LintViolation(
                        guard="approval_integrity",
                        path=checks_rel,
                        message=(
                            f"STALE_EVAL_SPEC: checks.json card_spec_hash "
                            f"({checks_spec.card_spec_hash[:12]}...) differs from latest active "
                            f"Approval Record ({latest.spec_hash[:12]}...)."
                        ),
                    )
                )
            else:
                has_self_guidance = False
                for inv in checks_spec.property_invariants:
                    if (
                        inv.kind == "core.guidance_injected"
                        and str(inv.params.get("card_id", "")).strip() == checks_spec.card_id
                    ):
                        has_self_guidance = True
                        if inv.params.get("spec_hash") != latest.spec_hash:
                            violations.append(
                                LintViolation(
                                    guard="approval_integrity",
                                    path=checks_rel,
                                    message=(
                                        f"STALE_EVAL_SPEC: invariant {inv.id!r} "
                                        "pins stale spec_hash."
                                    ),
                                )
                            )
                            break
                if not has_self_guidance:
                    violations.append(
                        LintViolation(
                            guard="approval_integrity",
                            path=checks_rel,
                            message=(
                                "STALE_EVAL_SPEC: checks.json is missing required self-card "
                                "'core.guidance_injected' invariant."
                            ),
                        )
                    )

    # Guard 4: Parametric rule scanner (guidance/ cards + split severity on inbox/ Review Notes)
    for card in sorted(parsed_cards, key=lambda c: c.id):
        violations.extend(_scan_parametric_card(card))

    for note in sorted(parsed_review_notes, key=lambda n: n.relative_path or ""):
        note_errors, note_warnings = _scan_parametric_review_note(note)
        violations.extend(note_errors)
        warnings.extend(note_warnings)

    # Guard 5: Clean-room & secret scanner (entire vault, including Review Note Section 1)
    violations.extend(_scan_cleanroom_and_secrets(root_resolved, safe_files, extra_denylist))

    ordered_violations = tuple(
        sorted(violations, key=lambda v: (v.guard, v.path, v.line or 0, v.message))
    )
    ordered_warnings = tuple(
        sorted(warnings, key=lambda v: (v.guard, v.path, v.line or 0, v.message))
    )
    return LintReport(violations=ordered_violations, warnings=ordered_warnings)


def _lint_explicit_structured_blocks(
    note: ReviewNote,
    *,
    registry: DomainPackRegistry | None = None,
) -> list[str]:
    """Validate explicitly tagged yaml invariants / yaml oracle blocks via DomainPackRegistry."""
    diags: list[str] = []
    loc = note.relative_path or note.frontmatter.target_card_id
    domain = note.frontmatter.domain

    sec3_has_tagged = False
    try:
        sec3_blocks = extract_fenced_blocks(
            note.sections.property_invariants.content,
            source_label=f"{loc} Section 3",
        )
        sec3_has_tagged = any(
            len(b.tokens) == 2 and b.tokens[0] in {"yaml", "yml"} and b.tokens[1] == "invariants"
            for b in sec3_blocks
        )
    except CompileError as exc:
        if "invariants" in note.sections.property_invariants.content.lower():
            diags.append(exc.message)

    sec4_has_tagged = False
    try:
        sec4_blocks = extract_fenced_blocks(
            note.sections.dynamic_oracle.content,
            source_label=f"{loc} Section 4",
        )
        sec4_has_tagged = any(
            len(b.tokens) == 2 and b.tokens[0] in {"yaml", "yml"} and b.tokens[1] == "oracle"
            for b in sec4_blocks
        )
    except CompileError as exc:
        if "oracle" in note.sections.dynamic_oracle.content.lower():
            diags.append(exc.message)

    if not sec3_has_tagged and not sec4_has_tagged:
        return diags

    effective_registry = registry if registry is not None else DomainPackRegistry()

    if sec3_has_tagged:
        try:
            invariants = parse_review_note_invariants(note)
        except CompileError as exc:
            diags.append(exc.message)
        else:
            for inv in invariants:
                try:
                    checker = effective_registry.resolve_invariant_checker(
                        inv.kind,
                        domain=domain,
                    )
                    checker.validate_params(inv.params)
                except (UnknownCheckKindError, MissingDomainPackError, ValidationError) as exc:
                    diags.append(f"Invalid Section 3 invariant {inv.id!r} ({inv.kind}): {exc}")

    if sec4_has_tagged:
        try:
            oracle = parse_review_note_oracle(note)
        except CompileError as exc:
            diags.append(exc.message)
        else:
            if oracle is not None:
                try:
                    runner = effective_registry.resolve_oracle_runner(
                        oracle.kind,
                        domain=domain,
                    )
                    runner.validate_spec(oracle.spec)
                except (UnknownCheckKindError, MissingDomainPackError, ValidationError) as exc:
                    diags.append(f"Invalid Section 4 Dynamic Oracle ({oracle.kind}): {exc}")

    return diags


scan_parametric_text = _scan_parametric_text

__all__ = [
    "LintReport",
    "LintSeverity",
    "LintViolation",
    "lint_vault",
    "scan_parametric_text",
]
