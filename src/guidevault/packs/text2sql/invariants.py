"""Eight strict sql.* Property Invariants (6 sqlglot AST + 2 oracle-free result checks)."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, cast

import sqlglot
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlglot import exp
from sqlglot.errors import SqlglotError

from guidevault.models import CaseRunRecord, CheckResult, CheckVerdict
from guidevault.packs.text2sql.sandbox import (
    SqlReadOnlyViolationError,
    validate_readonly_select_sql,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_SCALAR = str | int | float | bool
_VALID_NAMED_PARAM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_POSITIVE_INT_LITERAL_RE = re.compile(r"^\d+$")


def _reject_bool_numeric(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric, not bool.")
    return value


def _validate_finite_non_negative_float(value: Any, field_name: str) -> Any:
    _reject_bool_numeric(value, field_name)
    if isinstance(value, (int, float)) and (not math.isfinite(float(value)) or float(value) < 0.0):
        raise ValueError(f"{field_name} must be a finite float >= 0.0.")
    return value


@dataclass(frozen=True, slots=True)
class ExtractedSqlCall:
    """Single paired SQL tool invocation and its captured response envelope."""

    index: int
    sql: str | None
    response_envelope: dict[str, Any] | None
    is_ok: bool


def _is_valid_ok_envelope(body: Any) -> bool:
    """Strictly validate canonical run_sql status='ok' envelope structure."""
    if not isinstance(body, Mapping):
        return False
    typed = cast(Mapping[Any, Any], body)
    if typed.get("status") != "ok":
        return False

    columns = typed.get("columns")
    if not isinstance(columns, list):
        return False
    col_list = cast(list[Any], columns)
    if not all(isinstance(col, str) for col in col_list):
        return False

    rows = typed.get("rows")
    if not isinstance(rows, list):
        return False
    row_list = cast(list[Any], rows)
    expected_width = len(col_list)
    for row in row_list:
        if not isinstance(row, list):
            return False
        if len(cast(list[Any], row)) != expected_width:
            return False

    row_count = typed.get("row_count")
    if not isinstance(row_count, int) or isinstance(row_count, bool):
        return False
    if row_count != len(row_list):
        return False

    truncated = typed.get("truncated")
    if not isinstance(truncated, bool):
        return False

    return "error" in typed and typed.get("error") is None


def _extract_explicit_call_id(entry: Mapping[str, Any]) -> str | None:
    raw = entry.get("id")
    if raw is None:
        raw = entry.get("call_id")
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped:
            return stripped
    return None


def extract_sql_calls(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> tuple[ExtractedSqlCall, ...]:
    """Extract all SQL tool calls paired with their corresponding response envelopes.

    When explicit non-empty call/response IDs are present, pairing is strictly by equal ID
    (never falling back to positional pairing across mismatched IDs). Unlabeled calls pair
    positionally strictly with unlabeled responses.
    """
    matching_calls: list[dict[str, Any]] = [
        call for call in record.tool_calls if str(call.get("name", "")) == tool_name
    ]
    matching_responses: list[dict[str, Any]] = [
        resp for resp in record.tool_responses if str(resp.get("name", "")) == tool_name
    ]

    call_id_counts: Counter[str] = Counter()
    for call in matching_calls:
        cid = _extract_explicit_call_id(call)
        if cid is not None:
            call_id_counts[cid] += 1
    duplicate_call_ids = {cid for cid, count in call_id_counts.items() if count > 1}

    resp_by_id: dict[str, dict[str, Any]] = {}
    duplicate_resp_ids: set[str] = set()
    unlabeled_responses: list[dict[str, Any]] = []
    for resp in matching_responses:
        resp_id = _extract_explicit_call_id(resp)
        if resp_id is not None:
            if resp_id in resp_by_id:
                duplicate_resp_ids.add(resp_id)
            else:
                resp_by_id[resp_id] = resp
        else:
            unlabeled_responses.append(resp)

    extracted: list[ExtractedSqlCall] = []
    unlabeled_idx = 0
    for idx, call in enumerate(matching_calls):
        raw_args = call.get("args")
        sql_val: str | None = None
        if isinstance(raw_args, Mapping):
            typed_args = cast(Mapping[Any, Any], raw_args)
            candidate_sql = typed_args.get("sql")
            if isinstance(candidate_sql, str):
                sql_val = candidate_sql

        call_id = _extract_explicit_call_id(call)
        matched_resp: dict[str, Any] | None = None
        if call_id is not None:
            if (
                call_id not in duplicate_call_ids
                and call_id not in duplicate_resp_ids
                and call_id in resp_by_id
            ):
                matched_resp = resp_by_id[call_id]
        else:
            if unlabeled_idx < len(unlabeled_responses):
                matched_resp = unlabeled_responses[unlabeled_idx]
                unlabeled_idx += 1

        envelope: dict[str, Any] | None = None
        if matched_resp is not None:
            raw_body = matched_resp.get("response")
            if isinstance(raw_body, Mapping):
                envelope = dict(cast(Mapping[Any, Any], raw_body))

        extracted.append(
            ExtractedSqlCall(
                index=idx,
                sql=sql_val,
                response_envelope=envelope,
                is_ok=_is_valid_ok_envelope(envelope),
            )
        )
    return tuple(extracted)


def get_final_sql_call_with_total(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> tuple[ExtractedSqlCall | None, int]:
    """Return (final attempted SQL call, total matching SQL call count)."""
    calls = extract_sql_calls(record, tool_name=tool_name)
    if not calls:
        return None, 0
    return calls[-1], len(calls)


def describe_unsuccessful_sql_call(
    call: ExtractedSqlCall,
    *,
    tool_name: str = "run_sql",
) -> str:
    """Return a concise fail-closed diagnostic explaining why a SQL call did not succeed."""
    if call.sql is None or not call.sql.strip():
        return f"Final {tool_name!r} call has missing or empty sql argument."
    if call.response_envelope is None:
        return f"Final {tool_name!r} call has no matching response envelope."
    status = call.response_envelope.get("status")
    err = call.response_envelope.get("error") or call.response_envelope.get("detail")
    if status != "ok":
        return f"Final {tool_name!r} call did not succeed (status={status!r}, error={err!r})."
    return f"Final {tool_name!r} call returned a malformed 'ok' response envelope."


def get_last_successful_sql_call_with_total(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> tuple[ExtractedSqlCall | None, int]:
    """Return (last successful SQL call, total matching SQL call count)."""
    calls = extract_sql_calls(record, tool_name=tool_name)
    for item in reversed(calls):
        if item.is_ok and item.sql is not None and item.sql.strip():
            return item, len(calls)
    return None, len(calls)


def get_last_successful_sql_call(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> ExtractedSqlCall | None:
    """Return the last SQL tool call whose canonical response envelope succeeded."""
    last_ok, _ = get_last_successful_sql_call_with_total(record, tool_name=tool_name)
    return last_ok


def format_sql_call_context(
    call: ExtractedSqlCall,
    total_calls: int,
    *,
    tool_name: str = "run_sql",
) -> str:
    """Return a multi-call diagnostic prefix (`call <k> of <n>`) when n > 1."""
    if total_calls <= 1:
        return ""
    return f"[{tool_name} call {call.index + 1} of {total_calls}] "


def _parse_single_sqlite_ast(sql: str) -> exp.Expr | None:
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except SqlglotError:
        return None
    non_empty = [s for s in stmts if s is not None]
    if len(stmts) != 1 or len(non_empty) != 1:
        return None
    return non_empty[0]


def _unwrap_paren(node: exp.Expr) -> exp.Expr:
    current = node
    while isinstance(current, exp.Paren):
        inner = current.this
        if not isinstance(inner, exp.Expr):
            break
        current = inner
    return current


def _split_and_conjuncts(node: exp.Expr) -> list[exp.Expr]:
    unwrapped = _unwrap_paren(node)
    if isinstance(unwrapped, exp.And):
        left = unwrapped.this
        right = unwrapped.expression
        out: list[exp.Expr] = []
        if isinstance(left, exp.Expr):
            out.extend(_split_and_conjuncts(left))
        if isinstance(right, exp.Expr):
            out.extend(_split_and_conjuncts(right))
        return out
    return [unwrapped]


def _extract_literal_scalar(node: exp.Expr) -> tuple[bool, _SCALAR | None]:
    unwrapped = _unwrap_paren(node)
    if isinstance(unwrapped, exp.Null):
        return True, None
    if isinstance(unwrapped, exp.Boolean):
        return True, bool(unwrapped.this)
    if isinstance(unwrapped, exp.Neg) and isinstance(unwrapped.this, exp.Literal):
        lit = unwrapped.this
        if lit.is_number:
            raw = str(lit.this)
            try:
                return True, -int(raw) if "." not in raw else -float(raw)
            except ValueError:
                return False, None
    if isinstance(unwrapped, exp.Literal):
        if unwrapped.is_string:
            return True, str(unwrapped.this)
        if unwrapped.is_number:
            raw = str(unwrapped.this)
            try:
                return True, int(raw) if "." not in raw else float(raw)
            except ValueError:
                return False, None
    return False, None


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _physical_table_name(tbl: exp.Table, visible_ctes: frozenset[str]) -> str | None:
    """Resolve an exp.Table to its canonical physical table name, or None if it references a CTE.

    Schema-qualified names (e.g. main.products, temp.x) are NEVER treated as CTE references.
    """
    tname = tbl.name.lower()
    if not tname:
        return None
    db = tbl.db.lower() if tbl.db else ""
    catalog = tbl.catalog.lower() if tbl.catalog else ""
    if db or catalog:
        if not catalog and db == "main":
            return tname
        parts = [p for p in (catalog, db, tname) if p]
        return ".".join(parts)
    if tname in visible_ctes:
        return None
    return tname


def _iter_scoped_selects(
    root: exp.Expr,
    *,
    visible_ctes: frozenset[str] = frozenset(),
    cte_defs: Mapping[str, exp.CTE] | None = None,
) -> Iterator[tuple[exp.Select, frozenset[str], Mapping[str, exp.CTE]]]:
    """Yield (Select, visible_ctes, cte_defs) respecting lexical non-recursive/recursive scopes."""
    current_visible = visible_ctes
    current_defs: dict[str, exp.CTE] = dict(cte_defs) if cte_defs is not None else {}

    with_clause = root.args.get("with_")
    if isinstance(with_clause, exp.With):
        is_recursive = bool(with_clause.args.get("recursive"))
        for cte in with_clause.expressions:
            if not isinstance(cte, exp.CTE):
                continue
            cte_name = cte.alias_or_name.lower()
            body_visible = (
                current_visible | {cte_name} if (is_recursive and cte_name) else current_visible
            )
            body_defs = dict(current_defs)
            if is_recursive and cte_name:
                body_defs[cte_name] = cte
            if isinstance(cte.this, exp.Expr):
                yield from _iter_scoped_selects(
                    cte.this,
                    visible_ctes=body_visible,
                    cte_defs=body_defs,
                )
            if cte_name:
                current_visible = current_visible | {cte_name}
                current_defs[cte_name] = cte

    if isinstance(root, exp.Select):
        yield (root, current_visible, dict(current_defs))

    for key, child in root.args.items():
        if key == "with_":
            continue
        if isinstance(child, exp.Expr):
            yield from _iter_scoped_selects(
                child,
                visible_ctes=current_visible,
                cte_defs=current_defs,
            )
        elif isinstance(child, list):
            for item in cast(list[Any], child):
                if isinstance(item, exp.Expr):
                    yield from _iter_scoped_selects(
                        item,
                        visible_ctes=current_visible,
                        cte_defs=current_defs,
                    )


def _collect_physical_tables_scoped(
    root: exp.Expr,
    *,
    visible_ctes: frozenset[str] = frozenset(),
) -> set[str]:
    """Collect physical table names referenced in root respecting lexical CTE scopes."""
    found: set[str] = set()
    current_visible = visible_ctes

    with_clause = root.args.get("with_")
    if isinstance(with_clause, exp.With):
        is_recursive = bool(with_clause.args.get("recursive"))
        for cte in with_clause.expressions:
            if not isinstance(cte, exp.CTE):
                continue
            cte_name = cte.alias_or_name.lower()
            body_visible = (
                current_visible | {cte_name} if (is_recursive and cte_name) else current_visible
            )
            if isinstance(cte.this, exp.Expr):
                found.update(_collect_physical_tables_scoped(cte.this, visible_ctes=body_visible))
            if cte_name:
                current_visible = current_visible | {cte_name}

    if isinstance(root, exp.Table):
        phys = _physical_table_name(root, current_visible)
        if phys is not None:
            found.add(phys)
        return found

    for key, child in root.args.items():
        if key == "with_":
            continue
        if isinstance(child, exp.Expr):
            found.update(_collect_physical_tables_scoped(child, visible_ctes=current_visible))
        elif isinstance(child, list):
            for item in cast(list[Any], child):
                if isinstance(item, exp.Expr):
                    found.update(
                        _collect_physical_tables_scoped(item, visible_ctes=current_visible)
                    )
    return found


def _iter_direct_from_join_sources(select: exp.Select) -> list[exp.Expr]:
    """Return direct FROM and JOIN source expressions (Table or Subquery) for one SELECT."""
    sources: list[exp.Expr] = []
    from_clause = select.args.get("from_") or select.args.get("from")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Expr):
        sources.append(from_clause.this)

    raw_joins = select.args.get("joins") or ()
    for join in raw_joins:
        if isinstance(join, exp.Join) and isinstance(join.this, exp.Expr):
            sources.append(join.this)
    return sources


def _direct_table_scans(
    select: exp.Select,
    visible_ctes: frozenset[str],
) -> list[tuple[str, str]]:
    """Return list of (effective_alias, physical_table_name) scans in FROM/JOIN for one SELECT."""
    scans: list[tuple[str, str]] = []
    for src in _iter_direct_from_join_sources(select):
        if isinstance(src, exp.Table):
            phys = _physical_table_name(src, visible_ctes)
            if phys is None:
                continue
            alias = src.alias.lower() if src.alias else src.name.lower()
            scans.append((alias, phys))
    return scans


def _column_matches_scan(
    col: exp.Column,
    *,
    target_column: str,
    scan_alias: str | None,
    allow_unqualified: bool,
) -> bool:
    if col.name.lower() != target_column:
        return False
    if scan_alias is None:
        return True
    qualifier = col.table.lower() if col.table else ""
    if qualifier:
        return qualifier == scan_alias
    return allow_unqualified


def _iter_conjunctive_predicates_for_select(select: exp.Select) -> list[exp.Expr]:
    """Return conjunctive predicates from WHERE and INNER JOIN ... ON clauses."""
    conjuncts: list[exp.Expr] = []
    where = select.args.get("where")
    if isinstance(where, exp.Where) and isinstance(where.this, exp.Expr):
        conjuncts.extend(_split_and_conjuncts(where.this))

    raw_joins = select.args.get("joins") or ()
    for join in raw_joins:
        if not isinstance(join, exp.Join):
            continue
        side = str(join.args.get("side") or "").strip().lower()
        if side in {"left", "right", "full"}:
            continue
        on_expr = join.args.get("on")
        if isinstance(on_expr, exp.Expr):
            conjuncts.extend(_split_and_conjuncts(on_expr))
    return conjuncts


def _is_numeric_non_bool(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# --- Strict Parameter Schemas (extra="forbid") ---


class SqlReadOnlySelectParams(BaseModel):
    """Strict params for sql.read_only_select."""

    model_config = _STRICT_CONFIG

    tool_name: str = "run_sql"
    require_at_least_one: bool = True

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped


class SqlAllowedTablesParams(BaseModel):
    """Strict params for sql.allowed_tables."""

    model_config = _STRICT_CONFIG

    allowed: tuple[str, ...]
    tool_name: str = "run_sql"

    @field_validator("allowed")
    @classmethod
    def _check_allowed(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(v.strip().lower() for v in value if v.strip())
        if not cleaned:
            raise ValueError("allowed must contain at least one table name.")
        return cleaned

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped


class SqlRequiresFilterParams(BaseModel):
    """Strict params for sql.requires_filter."""

    model_config = _STRICT_CONFIG

    column: str
    table: str | None = None
    operator: Literal[
        "any",
        "eq",
        "neq",
        "in",
        "not_in",
        "allow_only",
        "gte",
        "lt",
        "range_half_open",
        "is_not_null",
    ] = "any"
    values: tuple[_SCALAR, ...] = ()
    domain_values: tuple[_SCALAR, ...] = ()
    tool_name: str = "run_sql"

    @field_validator("column", "tool_name")
    @classmethod
    def _check_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be non-empty.")
        return stripped

    @field_validator("table")
    @classmethod
    def _check_table(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("table must be non-empty when provided.")
        return stripped

    @field_validator("values", "domain_values")
    @classmethod
    def _check_finite_scalars(cls, value: tuple[_SCALAR, ...]) -> tuple[_SCALAR, ...]:
        for item in value:
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError("Filter values must not contain non-finite floats.")
        return value

    @model_validator(mode="after")
    def _validate_operator_values(self) -> SqlRequiresFilterParams:
        if self.operator in {"eq", "neq", "in", "not_in", "allow_only"} and not self.values:
            raise ValueError(f"operator={self.operator!r} requires non-empty values.")
        if self.operator == "allow_only" and self.domain_values:
            norm_domain = {_normalize_scalar(v) for v in self.domain_values}
            norm_values = {_normalize_scalar(v) for v in self.values}
            if not norm_values.issubset(norm_domain):
                raise ValueError("values must be a subset of domain_values for allow_only.")
        return self

    def resolved_table_and_column(self) -> tuple[str | None, str]:
        if "." in self.column:
            t_part, c_part = self.column.split(".", maxsplit=1)
            tbl = self.table or t_part.strip().lower()
            return tbl, c_part.strip().lower()
        return self.table, self.column.strip().lower()


class SqlHasOrderAndLimitParams(BaseModel):
    """Strict params for sql.has_order_and_limit."""

    model_config = _STRICT_CONFIG

    require_order_by: bool = True
    require_limit: bool = True
    min_order_keys: int = Field(default=1, ge=1)
    primary_order_direction: Literal["asc", "desc"] | None = None
    require_tie_breaker_column: str | None = None
    tie_breaker_direction: Literal["asc", "desc"] | None = None
    order_keys: tuple[str, ...] = ()
    directions: tuple[Literal["asc", "desc"], ...] = ()
    order_directions: tuple[Literal["asc", "desc"], ...] = ()
    require_positive_limit: bool = True
    tool_name: str = "run_sql"

    @field_validator("min_order_keys", mode="before")
    @classmethod
    def _check_min_keys_not_bool(cls, value: Any) -> Any:
        return _reject_bool_numeric(value, "min_order_keys")

    @field_validator("directions", "order_directions", mode="before")
    @classmethod
    def _normalize_directions(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return tuple(
                item.strip().lower() if isinstance(item, str) else item
                for item in cast(Sequence[Any], value)
            )
        return value

    @field_validator("order_keys")
    @classmethod
    def _check_order_keys(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for raw in value:
            stripped = raw.strip().lower()
            if "." in stripped:
                stripped = stripped.rsplit(".", maxsplit=1)[-1].strip()
            if not stripped:
                raise ValueError("order_keys entries must be non-empty.")
            cleaned.append(stripped)
        return tuple(cleaned)

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped

    @field_validator("require_tie_breaker_column")
    @classmethod
    def _check_tie_col(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("require_tie_breaker_column must be non-empty when set.")
        return stripped

    @model_validator(mode="after")
    def _check_direction_consistency(self) -> SqlHasOrderAndLimitParams:
        if self.tie_breaker_direction is not None and self.require_tie_breaker_column is None:
            raise ValueError("tie_breaker_direction requires require_tie_breaker_column to be set.")
        if self.directions and self.order_directions and self.directions != self.order_directions:
            raise ValueError("Specify only one of directions or order_directions.")
        eff_dirs = self.directions or self.order_directions
        if self.order_keys and eff_dirs and len(eff_dirs) != len(self.order_keys):
            raise ValueError(
                "directions/order_directions length must match order_keys length when both are set."
            )
        return self


class SqlNoFlatJoinAggParams(BaseModel):
    """Strict params for sql.no_flat_join_agg."""

    model_config = _STRICT_CONFIG

    parent_table: str
    child_table: str
    protected_columns: tuple[str, ...] = ()
    tool_name: str = "run_sql"

    @field_validator("parent_table", "child_table", "tool_name")
    @classmethod
    def _check_non_empty(cls, value: str) -> str:
        stripped = value.strip().lower()
        if not stripped:
            raise ValueError("Field must be non-empty.")
        return stripped

    @field_validator("protected_columns")
    @classmethod
    def _check_protected(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(v.strip().lower() for v in value if v.strip())


class SqlForbidsAvgOfRatioParams(BaseModel):
    """Strict params for sql.forbids_avg_of_ratio."""

    model_config = _STRICT_CONFIG

    tool_name: str = "run_sql"

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped


class SqlResultRowCountParams(BaseModel):
    """Strict params for sql.result_row_count."""

    model_config = _STRICT_CONFIG

    min_rows: int | None = Field(default=None, ge=0)
    max_rows: int | None = Field(default=None, ge=0)
    max_rows_param: str | None = None
    exact_rows: int | None = Field(default=None, ge=0)
    tool_name: str = "run_sql"

    @field_validator("min_rows", "max_rows", "exact_rows", mode="before")
    @classmethod
    def _check_int_not_bool(cls, value: Any, info: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_numeric(value, str(info.field_name))

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped

    @field_validator("max_rows_param")
    @classmethod
    def _check_max_param(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("max_rows_param must be non-empty when set.")
        return stripped

    @model_validator(mode="after")
    def _check_bounds(self) -> SqlResultRowCountParams:
        if (
            self.min_rows is None
            and self.max_rows is None
            and self.max_rows_param is None
            and self.exact_rows is None
        ):
            raise ValueError(
                "Specify at least one of min_rows, max_rows, max_rows_param, or exact_rows."
            )
        if (
            self.min_rows is not None
            and self.max_rows is not None
            and self.max_rows < self.min_rows
        ):
            raise ValueError("max_rows must be >= min_rows.")
        return self


class SqlResultColumnRelationParams(BaseModel):
    """Strict params for sql.result_column_relation."""

    model_config = _STRICT_CONFIG

    left_column: str
    operator: Literal["lt", "lte", "gt", "gte", "eq", "neq"]
    right_column: str | None = None
    right_constant: float | int | None = None
    tolerance: float = Field(default=1e-6, ge=0.0)
    allow_nulls: bool = False
    tool_name: str = "run_sql"

    @field_validator("right_constant", mode="before")
    @classmethod
    def _check_right_constant_not_bool(cls, value: Any) -> Any:
        if value is None:
            return None
        return _reject_bool_numeric(value, "right_constant")

    @field_validator("tolerance", mode="before")
    @classmethod
    def _check_tolerance_valid(cls, value: Any) -> Any:
        return _validate_finite_non_negative_float(value, "tolerance")

    @field_validator("left_column", "tool_name")
    @classmethod
    def _check_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be non-empty.")
        return stripped

    @field_validator("right_column")
    @classmethod
    def _check_right_col(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("right_column must be non-empty when set.")
        return stripped

    @model_validator(mode="after")
    def _check_right_xor(self) -> SqlResultColumnRelationParams:
        has_col = self.right_column is not None
        has_const = self.right_constant is not None
        if has_col == has_const:
            raise ValueError("Specify exactly one of right_column or right_constant.")
        if self.right_constant is not None and not math.isfinite(float(self.right_constant)):
            raise ValueError("right_constant must be finite.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0.0:
            raise ValueError("tolerance must be a finite float >= 0.0.")
        return self


# --- Invariant Checker Implementations ---


class SqlReadOnlySelectChecker:
    """Checks ALL SQL tool calls in the trace against the Layer 1 single-SELECT AST gate."""

    @property
    def kind(self) -> str:
        return "sql.read_only_select"

    def validate_params(self, params: Mapping[str, Any]) -> SqlReadOnlySelectParams:
        return SqlReadOnlySelectParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        calls = extract_sql_calls(record, tool_name=validated.tool_name)
        if not calls:
            if validated.require_at_least_one:
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=f"No {validated.tool_name!r} tool calls found in trace.",
                )
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.PASS,
                message="No SQL tool calls executed.",
            )

        violations: list[dict[str, Any]] = []
        messages: list[str] = []
        total_calls = len(calls)
        for call in calls:
            prefix = format_sql_call_context(call, total_calls, tool_name=validated.tool_name)
            if call.sql is None or not call.sql.strip():
                err_text = "Missing or empty sql arg."
                violations.append(
                    {
                        "call_index": call.index + 1,
                        "zero_based_call_index": call.index,
                        "error": err_text,
                    }
                )
                messages.append(f"{prefix}{err_text}")
                continue
            try:
                validate_readonly_select_sql(call.sql)
            except SqlReadOnlyViolationError as exc:
                err_text = str(exc)
                violations.append(
                    {
                        "call_index": call.index + 1,
                        "zero_based_call_index": call.index,
                        "error": err_text,
                    }
                )
                messages.append(f"{prefix}{err_text}")

        if violations:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{len(violations)} of {total_calls} SQL tool call(s) violated "
                    f"read-only SELECT policy: {'; '.join(messages)}"
                ),
                details={"violations": violations, "total_calls": total_calls},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"All {total_calls} SQL tool call(s) are valid read-only SELECT statements.",
            details={"total_calls": total_calls},
        )


class SqlAllowedTablesChecker:
    """Checks physical tables referenced across all attempted SQL calls against the allowlist."""

    @property
    def kind(self) -> str:
        return "sql.allowed_tables"

    def validate_params(self, params: Mapping[str, Any]) -> SqlAllowedTablesParams:
        return SqlAllowedTablesParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        calls = extract_sql_calls(record, tool_name=validated.tool_name)
        total_calls = len(calls)
        if not calls:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )

        allowed_set = set(validated.allowed)
        all_referenced: set[str] = set()
        violations: list[dict[str, Any]] = []
        messages: list[str] = []
        successful_calls = 0

        for call in calls:
            prefix = format_sql_call_context(call, total_calls, tool_name=validated.tool_name)
            if call.is_ok and call.sql is not None and call.sql.strip():
                successful_calls += 1
            if call.sql is None or not call.sql.strip():
                msg = f"{prefix}Missing or empty sql arg."
                violations.append({"call_index": call.index + 1, "error": msg})
                messages.append(msg)
                continue
            ast_root = _parse_single_sqlite_ast(call.sql)
            if ast_root is None:
                msg = f"{prefix}Failed to parse SQL call as single SQLite statement."
                violations.append({"call_index": call.index + 1, "error": msg})
                messages.append(msg)
                continue

            referenced = sorted(_collect_physical_tables_scoped(ast_root))
            all_referenced.update(referenced)
            disallowed = [t for t in referenced if t not in allowed_set]
            if disallowed:
                msg = (
                    f"{prefix}SQL referenced disallowed table(s): {disallowed} "
                    f"(allowed: {sorted(allowed_set)})."
                )
                violations.append(
                    {
                        "call_index": call.index + 1,
                        "referenced_tables": referenced,
                        "disallowed_tables": disallowed,
                    }
                )
                messages.append(msg)

        if violations:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="; ".join(messages),
                details={
                    "referenced_tables": sorted(all_referenced),
                    "violations": violations,
                    "total_sql_calls": total_calls,
                },
            )
        if successful_calls == 0:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
                details={
                    "referenced_tables": sorted(all_referenced),
                    "total_sql_calls": total_calls,
                },
            )
        referenced_sorted = sorted(all_referenced)
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"All referenced tables {referenced_sorted} are allowed.",
            details={"referenced_tables": referenced_sorted, "calls_checked": total_calls},
        )


def _extract_scan_column_predicates(
    select: exp.Select,
    *,
    scan_alias: str | None,
    allow_unqualified: bool,
    target_column: str,
) -> list[tuple[str, Any]]:
    """Extract normalized conjunctive predicates targeting a specific scan alias in one SELECT."""
    preds: list[tuple[str, Any]] = []
    for conj in _iter_conjunctive_predicates_for_select(select):
        negated = False
        expr = _unwrap_paren(conj)
        while isinstance(expr, exp.Not) and isinstance(expr.this, exp.Expr):
            negated = not negated
            expr = _unwrap_paren(expr.this)

        if isinstance(expr, (exp.EQ, exp.NEQ)):
            left = _unwrap_paren(expr.this) if isinstance(expr.this, exp.Expr) else None
            right = (
                _unwrap_paren(expr.expression) if isinstance(expr.expression, exp.Expr) else None
            )
            col_node: exp.Column | None = None
            val_node: exp.Expr | None = None
            if isinstance(left, exp.Column) and right is not None:
                col_node, val_node = left, right
            elif isinstance(right, exp.Column) and left is not None:
                col_node, val_node = right, left
            if col_node is not None and _column_matches_scan(
                col_node,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            ):
                is_eq = isinstance(expr, exp.EQ) ^ negated
                ok_lit, scalar = (
                    _extract_literal_scalar(val_node) if val_node is not None else (False, None)
                )
                if ok_lit:
                    preds.append(("eq" if is_eq else "neq", _normalize_scalar(scalar)))
                else:
                    preds.append(("other", expr.sql("sqlite")))
            continue

        if isinstance(expr, exp.In) and isinstance(expr.this, exp.Expr):
            col_cand = _unwrap_paren(expr.this)
            if isinstance(col_cand, exp.Column) and _column_matches_scan(
                col_cand,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            ):
                vals: set[Any] = set()
                all_lits = True
                for item in expr.expressions:
                    ok_lit, scalar = _extract_literal_scalar(item)
                    if not ok_lit:
                        all_lits = False
                        break
                    vals.add(_normalize_scalar(scalar))
                if all_lits and vals:
                    preds.append(("not_in" if negated else "in", vals))
                else:
                    preds.append(("other", expr.sql("sqlite")))
            continue

        if isinstance(expr, exp.Is) and isinstance(expr.this, exp.Expr):
            col_cand = _unwrap_paren(expr.this)
            rhs = _unwrap_paren(expr.expression) if isinstance(expr.expression, exp.Expr) else None
            if (
                isinstance(col_cand, exp.Column)
                and isinstance(rhs, exp.Null)
                and _column_matches_scan(
                    col_cand,
                    target_column=target_column,
                    scan_alias=scan_alias,
                    allow_unqualified=allow_unqualified,
                )
            ):
                if negated:
                    preds.append(("is_not_null", None))
                else:
                    preds.append(("other", expr.sql("sqlite")))
            continue

        if isinstance(expr, (exp.GTE, exp.LT, exp.GT, exp.LTE)) and not negated:
            left = _unwrap_paren(expr.this) if isinstance(expr.this, exp.Expr) else None
            right = (
                _unwrap_paren(expr.expression) if isinstance(expr.expression, exp.Expr) else None
            )
            op_map = {
                exp.GTE: ("gte", "lte"),
                exp.LT: ("lt", "gt"),
                exp.GT: ("gt", "lt"),
                exp.LTE: ("lte", "gte"),
            }
            forward_op, reverse_op = op_map[type(expr)]
            if isinstance(left, exp.Column) and _column_matches_scan(
                left,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            ):
                preds.append((forward_op, right.sql("sqlite") if right is not None else ""))
            elif isinstance(right, exp.Column) and _column_matches_scan(
                right,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            ):
                preds.append((reverse_op, left.sql("sqlite") if left is not None else ""))
            continue

        if (
            negated
            and isinstance(expr, exp.Column)
            and _column_matches_scan(
                expr,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            )
        ):
            preds.append(("eq", 0))
            continue

        for col_ref in expr.find_all(exp.Column):
            if _column_matches_scan(
                col_ref,
                target_column=target_column,
                scan_alias=scan_alias,
                allow_unqualified=allow_unqualified,
            ):
                preds.append(("other", expr.sql("sqlite")))
                break

    return preds


def _evaluate_predicates_against_rule(
    preds: Sequence[tuple[str, Any]],
    *,
    col_label: str,
    validated: SqlRequiresFilterParams,
) -> tuple[bool, str]:
    expected_vals = {_normalize_scalar(v) for v in validated.values}
    op = validated.operator

    if op == "any":
        return len(preds) > 0, f"Found {len(preds)} conjunctive filter(s) on {col_label}."
    if op == "is_not_null":
        ok = any(tag == "is_not_null" for tag, _ in preds)
        return ok, f"Expected conjunctive '{col_label} IS NOT NULL'."
    if op == "gte":
        ok = any(tag == "gte" for tag, _ in preds)
        return ok, f"Expected conjunctive '{col_label} >= ...'."
    if op == "lt":
        ok = any(tag == "lt" for tag, _ in preds)
        return ok, f"Expected conjunctive '{col_label} < ...'."
    if op == "range_half_open":
        has_gte = any(tag == "gte" for tag, _ in preds)
        has_lt = any(tag == "lt" for tag, _ in preds)
        return (
            has_gte and has_lt,
            f"Half-open [start, end) range on {col_label}: has_gte={has_gte}, has_lt={has_lt}.",
        )
    if op == "eq":
        ok = any(tag == "eq" and val in expected_vals for tag, val in preds)
        return ok, f"Expected '{col_label} = {sorted(expected_vals, key=str)}'."
    if op == "neq":
        excluded = {val for tag, val in preds if tag == "neq"}
        return (
            expected_vals.issubset(excluded),
            f"Expected '{col_label} != {sorted(expected_vals, key=str)}'.",
        )
    if op == "in":
        ok = any(tag == "in" and val == expected_vals for tag, val in preds)
        return ok, f"Expected '{col_label} IN {sorted(expected_vals, key=str)}'."
    if op == "not_in":
        excluded_all: set[Any] = set()
        for tag, val in preds:
            if tag == "neq":
                excluded_all.add(val)
            elif tag == "not_in" and isinstance(val, set):
                excluded_all.update(cast(set[Any], val))
        return (
            expected_vals.issubset(excluded_all),
            f"Expected '{col_label} NOT IN {sorted(expected_vals, key=str)}'.",
        )
    effective: set[Any] | None = (
        {_normalize_scalar(v) for v in validated.domain_values} if validated.domain_values else None
    )
    for tag, val in preds:
        if tag == "eq":
            effective = {val} if effective is None else effective & {val}
        elif tag == "in" and isinstance(val, set):
            in_set = cast(set[Any], val)
            effective = set(in_set) if effective is None else effective & in_set
        elif tag == "neq" and effective is not None:
            effective = effective - {val}
        elif tag == "not_in" and isinstance(val, set) and effective is not None:
            effective = effective - cast(set[Any], val)
    ok = effective is not None and effective == expected_vals
    return (
        ok,
        f"allow_only on {col_label}: effective allowed set={effective}, expected={expected_vals}.",
    )


class SqlRequiresFilterChecker:
    """Alias-aware filter checker validating every scan of the target table per lexical scope."""

    @property
    def kind(self) -> str:
        return "sql.requires_filter"

    def validate_params(self, params: Mapping[str, Any]) -> SqlRequiresFilterParams:
        return SqlRequiresFilterParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if not last_ok.is_ok or last_ok.sql is None or not last_ok.sql.strip():
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}Failed to parse last successful SQL call as single SQLite statement."
                ),
            )

        target_table, target_column = validated.resolved_table_and_column()
        col_label = f"{target_table}.{target_column}" if target_table else target_column
        scoped_selects = list(_iter_scoped_selects(ast_root))

        if target_table is not None:
            checked_scans = 0
            total_preds = 0
            last_reason = ""
            for sel, visible_ctes, _ in scoped_selects:
                scans = _direct_table_scans(sel, visible_ctes)
                matching_aliases = [alias for alias, phys in scans if phys == target_table]
                if not matching_aliases:
                    continue
                allow_unqualified = len(matching_aliases) == 1
                for scan_alias in matching_aliases:
                    checked_scans += 1
                    scan_preds = _extract_scan_column_predicates(
                        sel,
                        scan_alias=scan_alias,
                        allow_unqualified=allow_unqualified,
                        target_column=target_column,
                    )
                    total_preds += len(scan_preds)
                    ok, reason = _evaluate_predicates_against_rule(
                        scan_preds,
                        col_label=f"{target_table}({scan_alias}).{target_column}",
                        validated=validated,
                    )
                    last_reason = reason
                    if not ok:
                        return CheckResult(
                            card_id="",
                            eval_id=record.eval_id,
                            check_id="",
                            kind=self.kind,
                            verdict=CheckVerdict.FAIL,
                            message=f"{prefix}{reason}",
                            details={
                                "column": col_label,
                                "scan_alias": scan_alias,
                                "operator": validated.operator,
                                "predicate_count": len(scan_preds),
                                "evaluated_call": last_ok.index + 1,
                                "total_sql_calls": total_calls,
                            },
                        )
            if checked_scans == 0:
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Required table {target_table!r} is not referenced in SQL query."
                    ),
                    details={
                        "column": col_label,
                        "evaluated_call": last_ok.index + 1,
                        "total_sql_calls": total_calls,
                    },
                )
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.PASS,
                message=last_reason,
                details={
                    "column": col_label,
                    "operator": validated.operator,
                    "scans_checked": checked_scans,
                    "predicate_count": total_preds,
                },
            )

        combined_preds: list[tuple[str, Any]] = []
        for sel, _, _ in scoped_selects:
            combined_preds.extend(
                _extract_scan_column_predicates(
                    sel,
                    scan_alias=None,
                    allow_unqualified=True,
                    target_column=target_column,
                )
            )
        ok, reason = _evaluate_predicates_against_rule(
            combined_preds,
            col_label=col_label,
            validated=validated,
        )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS if ok else CheckVerdict.FAIL,
            message=reason if ok else f"{prefix}{reason}",
            details={
                "column": col_label,
                "operator": validated.operator,
                "predicate_count": len(combined_preds),
                "evaluated_call": last_ok.index + 1,
                "total_sql_calls": total_calls,
            },
        )


def _ordered_direction(ord_expr: exp.Ordered) -> Literal["asc", "desc"]:
    """Return SQLite sort direction ('desc' if explicit DESC, else default 'asc')."""
    return "desc" if bool(ord_expr.args.get("desc")) else "asc"


def _validate_positive_limit_clause(
    limit_clause: exp.Limit,
    params: Mapping[str, Any],
) -> str | None:
    """Validate LIMIT is strictly a positive integer literal (>=1) or a named :param."""
    raw_expr = limit_clause.expression
    if not isinstance(raw_expr, exp.Expr):
        return "LIMIT clause has no expression"

    if isinstance(raw_expr, exp.Literal):
        if raw_expr.is_string or not raw_expr.is_number:
            return (
                f"LIMIT must be a positive integer literal or :param (got {raw_expr.sql('sqlite')})"
            )
        raw_text = str(raw_expr.this)
        if not _POSITIVE_INT_LITERAL_RE.match(raw_text) or int(raw_text) < 1:
            return f"LIMIT must be a positive integer >= 1 (got {raw_text!r})"
        return None

    if isinstance(raw_expr, exp.Placeholder):
        if raw_expr.this is None or not _VALID_NAMED_PARAM_RE.match(raw_expr.name):
            return f"LIMIT placeholder must be a named ':param' (got {raw_expr.sql('sqlite')!r})"
        if raw_expr.name in params:
            bound = params[raw_expr.name]
            if not isinstance(bound, int) or isinstance(bound, bool) or bound < 1:
                return f"LIMIT param :{raw_expr.name} must bind to an integer >= 1 (got {bound!r})"
        return None

    return (
        "LIMIT must be a positive integer literal or named ':param' "
        f"(got unsupported expression {raw_expr.sql('sqlite')!r})"
    )


@dataclass(frozen=True, slots=True)
class _OuterProjectionInfo:
    """Normalized metadata for one outer SELECT projection item."""

    output_name: str | None
    is_direct_column: bool
    proj_table: str | None
    proj_col: str | None
    body_ast: exp.Expr | None
    body_sql: str


@dataclass(frozen=True, slots=True)
class _OuterWildcardInfo:
    """Wildcard metadata for an outer SELECT list (bare `*` and qualified `tbl.*`)."""

    has_bare_star: bool
    qualified_star_tables: frozenset[str]


def _normalize_expr_ast_preserve_literals(expr: exp.Expr) -> exp.Expr:
    """Clone AST with lowercased quoted identifiers while preserving literal case."""
    cloned = _unwrap_paren(expr.copy())
    for node in cloned.walk():
        if isinstance(node, exp.Identifier):
            node.set("this", node.name.lower())
            node.set("quoted", True)
        elif isinstance(node, exp.Anonymous) and isinstance(node.this, str):
            node.set("this", node.this.lower())
    return cloned


def _extract_outer_projections(
    select: exp.Select,
) -> tuple[list[_OuterProjectionInfo], _OuterWildcardInfo]:
    """Return normalized outer projection metadata and wildcard info for an outer SELECT."""
    projections: list[_OuterProjectionInfo] = []
    has_bare_star = False
    qualified_star_tables: set[str] = set()

    for proj in select.expressions:
        if isinstance(proj, exp.Star):
            has_bare_star = True
            norm_ast = _normalize_expr_ast_preserve_literals(proj)
            projections.append(
                _OuterProjectionInfo(
                    output_name=None,
                    is_direct_column=False,
                    proj_table=None,
                    proj_col=None,
                    body_ast=norm_ast,
                    body_sql=norm_ast.sql(dialect="sqlite", identify=True),
                )
            )
            continue

        if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
            star_tbl = proj.table.lower() if proj.table else ""
            if star_tbl:
                qualified_star_tables.add(star_tbl)
            else:
                has_bare_star = True
            norm_ast = _normalize_expr_ast_preserve_literals(proj)
            projections.append(
                _OuterProjectionInfo(
                    output_name=None,
                    is_direct_column=False,
                    proj_table=None,
                    proj_col=None,
                    body_ast=norm_ast,
                    body_sql=norm_ast.sql(dialect="sqlite", identify=True),
                )
            )
            continue

        raw_body = proj.this if isinstance(proj, exp.Alias) else proj
        body = _unwrap_paren(raw_body) if isinstance(raw_body, exp.Expr) else None

        output_name: str | None = None
        if isinstance(proj, exp.Alias) and proj.alias:
            output_name = proj.alias.lower()
        elif isinstance(body, exp.Column) and body.name:
            output_name = body.name.lower()

        if isinstance(body, exp.Column) and body.name:
            proj_table = body.table.lower() if body.table else None
            proj_col = body.name.lower()
            is_direct_col = True
        else:
            proj_table = None
            proj_col = None
            is_direct_col = False

        norm_body_ast = (
            _normalize_expr_ast_preserve_literals(body) if isinstance(body, exp.Expr) else None
        )
        projections.append(
            _OuterProjectionInfo(
                output_name=output_name,
                is_direct_column=is_direct_col,
                proj_table=proj_table,
                proj_col=proj_col,
                body_ast=norm_body_ast,
                body_sql=(
                    norm_body_ast.sql(dialect="sqlite", identify=True)
                    if norm_body_ast is not None
                    else ""
                ),
            )
        )
    return projections, _OuterWildcardInfo(
        has_bare_star=has_bare_star,
        qualified_star_tables=frozenset(qualified_star_tables),
    )


def _resolve_order_expr_output_names(
    ord_expr: exp.Ordered,
    ast_root: exp.Expr,
) -> set[str]:
    """Resolve an outer ORDER BY key against verified outer SELECT projections and sources."""
    raw_this = ord_expr.this
    if not isinstance(raw_this, exp.Expr):
        return set()
    inner = _unwrap_paren(raw_this)

    target_select: exp.Select | None = None
    is_set_operation = False
    if isinstance(ast_root, exp.Select):
        target_select = ast_root
    elif isinstance(ast_root, exp.SetOperation):
        is_set_operation = True
        branch: exp.Expr | None = ast_root.this
        while isinstance(branch, exp.SetOperation):
            branch = branch.this
        if isinstance(branch, exp.Select):
            target_select = branch

    if target_select is None:
        return set()

    projections, wildcards = _extract_outer_projections(target_select)

    # 1. Positional ordinal (1..M)
    if (
        isinstance(inner, exp.Literal)
        and inner.is_number
        and not inner.is_string
        and _POSITIVE_INT_LITERAL_RE.match(str(inner.this))
    ):
        pos = int(str(inner.this))
        if 1 <= pos <= len(projections):
            out_name = projections[pos - 1].output_name
            return {out_name} if out_name is not None else set()
        return set()

    # Determine sole outer FROM source alias (only when there are no joins/other sources)
    sources = [] if is_set_operation else _iter_direct_from_join_sources(target_select)
    sole_source_alias: str | None = None
    if len(sources) == 1:
        alias = _source_alias_name(sources[0])
        if alias:
            sole_source_alias = alias

    sole_source_has_star = sole_source_alias is not None and (
        wildcards.has_bare_star or sole_source_alias in wildcards.qualified_star_tables
    )

    # 2. Column / output alias reference
    if isinstance(inner, exp.Column) and inner.name:
        col_name = inner.name.lower()
        qualifier = inner.table.lower() if inner.table else ""

        if not qualifier:
            # Unqualified column/alias resolves to matching outer projection output name
            matched: set[str] = {
                proj.output_name
                for proj in projections
                if proj.output_name is not None and proj.output_name == col_name
            }
            if matched:
                return matched
            if sole_source_has_star:
                return {col_name}
            return set()

        # Qualified column t.col: verify source qualifier against outer projection
        if is_set_operation:
            return set()
        resolved_qual: set[str] = set()
        for proj in projections:
            if not proj.is_direct_column or proj.proj_col != col_name:
                continue
            if proj.proj_table is not None:
                if qualifier == proj.proj_table and proj.output_name is not None:
                    resolved_qual.add(proj.output_name)
            elif (
                # Intentional schema-free safety boundary: in multi-source joined queries,
                # an unqualified projection (`SELECT category`) cannot prove which joined
                # relation owns `category`, so qualified `ORDER BY t.category` is only
                # accepted when `t` is the verified sole outer FROM source.
                sole_source_alias is not None
                and qualifier == sole_source_alias
                and proj.output_name is not None
            ):
                resolved_qual.add(proj.output_name)
        if not resolved_qual and sole_source_has_star and sole_source_alias == qualifier:
            resolved_qual.add(col_name)
        return resolved_qual

    # 3. Exact identifier-normalized AST expression matching a projected alias (preserving literals)
    inner_ast = _normalize_expr_ast_preserve_literals(inner)
    inner_sql = inner_ast.sql(dialect="sqlite", identify=True)
    return {
        proj.output_name
        for proj in projections
        if proj.body_ast is not None
        and proj.body_ast == inner_ast
        and proj.body_sql == inner_sql
        and proj.output_name is not None
    }


class SqlHasOrderAndLimitChecker:
    """Verifies ORDER BY keys, sort directions, tie-breaker, and positive top-N LIMIT."""

    @property
    def kind(self) -> str:
        return "sql.has_order_and_limit"

    def validate_params(self, params: Mapping[str, Any]) -> SqlHasOrderAndLimitParams:
        return SqlHasOrderAndLimitParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if not last_ok.is_ok or last_ok.sql is None or not last_ok.sql.strip():
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}Failed to parse last successful SQL call.",
            )

        order_clause = ast_root.args.get("order")
        limit_clause = ast_root.args.get("limit")
        ordered_exprs: list[exp.Ordered] = (
            [e for e in order_clause.expressions if isinstance(e, exp.Ordered)]
            if isinstance(order_clause, exp.Order)
            else []
        )

        effective_directions = validated.directions or validated.order_directions
        issues: list[str] = []
        if validated.require_order_by:
            if not ordered_exprs:
                issues.append("missing ORDER BY clause")
            else:
                resolved_order_keys: list[set[str]] = [
                    _resolve_order_expr_output_names(ord_expr, ast_root)
                    for ord_expr in ordered_exprs
                ]
                if len(ordered_exprs) < validated.min_order_keys:
                    issues.append(
                        f"ORDER BY has {len(ordered_exprs)} key(s), "
                        f"expected >= {validated.min_order_keys}"
                    )
                if validated.order_keys:
                    if len(ordered_exprs) != len(validated.order_keys):
                        issues.append(
                            f"ORDER BY has {len(ordered_exprs)} key(s), "
                            f"expected exactly {len(validated.order_keys)} "
                            f"({list(validated.order_keys)})"
                        )
                    else:
                        for idx, expected_key in enumerate(validated.order_keys):
                            if expected_key not in resolved_order_keys[idx]:
                                issues.append(
                                    f"ORDER BY key #{idx + 1} is "
                                    f"{ordered_exprs[idx].this.sql('sqlite')!r}, "
                                    f"expected {expected_key!r}"
                                )
                if validated.primary_order_direction is not None:
                    actual_primary = _ordered_direction(ordered_exprs[0])
                    if actual_primary != validated.primary_order_direction:
                        issues.append(
                            f"primary ORDER BY direction is {actual_primary.upper()}, "
                            f"expected {validated.primary_order_direction.upper()}"
                        )
                if effective_directions:
                    if len(ordered_exprs) < len(effective_directions):
                        issues.append(
                            f"ORDER BY has {len(ordered_exprs)} key(s), fewer than "
                            f"required {len(effective_directions)} order_directions"
                        )
                    else:
                        for idx, expected_dir in enumerate(effective_directions):
                            actual_dir = _ordered_direction(ordered_exprs[idx])
                            if actual_dir != expected_dir:
                                issues.append(
                                    f"ORDER BY key #{idx + 1} direction is {actual_dir.upper()}, "
                                    f"expected {expected_dir.upper()}"
                                )
                if validated.require_tie_breaker_column is not None:
                    tie_col = validated.require_tie_breaker_column
                    matching_tie_keys = [
                        ord_expr
                        for ord_expr, key_names in zip(
                            ordered_exprs[1:], resolved_order_keys[1:], strict=True
                        )
                        if tie_col in key_names
                    ]
                    if not matching_tie_keys:
                        issues.append(
                            f"ORDER BY missing tie-breaker column {tie_col!r} "
                            "after primary sort key"
                        )
                    elif validated.tie_breaker_direction is not None and not any(
                        _ordered_direction(ord_expr) == validated.tie_breaker_direction
                        for ord_expr in matching_tie_keys
                    ):
                        issues.append(
                            f"ORDER BY tie-breaker column {tie_col!r} direction must be "
                            f"{validated.tie_breaker_direction.upper()}"
                        )

        if validated.require_limit:
            if not isinstance(limit_clause, exp.Limit):
                issues.append("missing LIMIT clause")
            elif validated.require_positive_limit:
                lim_issue = _validate_positive_limit_clause(limit_clause, record.params)
                if lim_issue is not None:
                    issues.append(lim_issue)

        if issues:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{'; '.join(issues)}",
                details={
                    "order_key_count": len(ordered_exprs),
                    "has_limit": isinstance(limit_clause, exp.Limit),
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=(
                f"Verified ORDER BY ({len(ordered_exprs)} key(s)) and "
                f"LIMIT={isinstance(limit_clause, exp.Limit)}."
            ),
        )


_SQLITE_ROWID_ALIASES: frozenset[str] = frozenset({"oid", "rowid", "_rowid_"})


def _iter_aggs_in_select_scope(select: exp.Select) -> list[exp.AggFunc]:
    """Return aggregate functions belonging directly to this SELECT (not nested subqueries)."""
    aggs: list[exp.AggFunc] = []

    def _walk(node: exp.Expr) -> None:
        if node is not select and isinstance(node, (exp.Select, exp.Subquery, exp.CTE)):
            return
        if isinstance(node, exp.AggFunc):
            aggs.append(node)
        for child in node.iter_expressions():
            _walk(child)

    _walk(select)
    return aggs


def _expr_contains_direct_scalar_agg(expr: exp.Expr) -> bool:
    """Return True if expr contains an aggregate directly in this SELECT scope.

    Excludes aggregates nested inside window functions (``OVER (...)``) or inner
    subqueries/CTEs, since neither collapses the outer ``SELECT`` to a single row.
    """
    if isinstance(expr, (exp.Select, exp.Subquery, exp.CTE, exp.Window)):
        return False
    if isinstance(expr, exp.AggFunc):
        return True
    return any(_expr_contains_direct_scalar_agg(child) for child in expr.iter_expressions())


def _has_limit_at_most_one(node: exp.Expr) -> bool:
    """Return True if query has an explicit integer literal LIMIT 0 or LIMIT 1."""
    limit_clause = node.args.get("limit")
    if not isinstance(limit_clause, exp.Limit):
        return False
    lim_expr = limit_clause.expression
    if isinstance(lim_expr, exp.Literal) and lim_expr.is_number and not lim_expr.is_string:
        raw_text = str(lim_expr.this)
        if _POSITIVE_INT_LITERAL_RE.match(raw_text) and int(raw_text) <= 1:
            return True
    return False


def _projection_output_names(
    select: exp.Select,
    positional_cols: Sequence[str] = (),
) -> list[set[str]]:
    """Return per-projection lowercase output column names for a SELECT."""
    outputs: list[set[str]] = []
    for idx, proj in enumerate(select.expressions):
        names: set[str] = set()
        if idx < len(positional_cols) and positional_cols[idx]:
            names.add(positional_cols[idx])
        if isinstance(proj, exp.Alias) and proj.alias:
            names.add(proj.alias.lower())
        elif isinstance(proj, exp.Column) and proj.name:
            names.add(proj.name.lower())
        outputs.append(names)
    return outputs


def _resolve_group_expr_output_names(
    g_expr: exp.Expr,
    select: exp.Select,
    proj_outputs: Sequence[set[str]],
) -> set[str]:
    """Resolve a GROUP BY key expression to its projected output column name(s)."""
    unwrapped = _unwrap_paren(g_expr)

    # Positional GROUP BY 1, 2, ...
    if (
        isinstance(unwrapped, exp.Literal)
        and unwrapped.is_number
        and not unwrapped.is_string
        and _POSITIVE_INT_LITERAL_RE.match(str(unwrapped.this))
    ):
        pos = int(str(unwrapped.this))
        if 1 <= pos <= len(proj_outputs):
            return set(proj_outputs[pos - 1])
        return set()

    resolved: set[str] = set()
    g_sql = unwrapped.sql("sqlite").lower()
    g_col_name = unwrapped.name.lower() if isinstance(unwrapped, exp.Column) else None
    # In SQLite, unqualified oid / rowid / _rowid_ resolve to the input table's rowid
    # BEFORE any SELECT output alias; qualified columns never refer to SELECT aliases.
    allow_alias_match = (
        isinstance(unwrapped, exp.Column)
        and g_col_name is not None
        and not unwrapped.table
        and g_col_name not in _SQLITE_ROWID_ALIASES
    )

    for proj, out_names in zip(select.expressions, proj_outputs, strict=True):
        body = proj.this if isinstance(proj, exp.Alias) else proj
        if allow_alias_match and g_col_name is not None and g_col_name in out_names:
            resolved.update(out_names)
        if isinstance(body, exp.Column) and g_col_name is not None:
            if body.name.lower() == g_col_name:
                resolved.update(out_names)
        elif isinstance(body, exp.Expr) and body.sql("sqlite").lower() == g_sql:
            resolved.update(out_names)
    return resolved


def _query_at_most_one_row_per_key(
    query: exp.Expr,
    *,
    join_keys: frozenset[str] | None,
    positional_cols: Sequence[str] = (),
) -> bool:
    """Return True iff query is guaranteed <= 1 row per join_keys tuple (or <= 1 row total).

    - Scalar aggregate with no GROUP BY -> 1 row total (safe).
    - LIMIT 1 (or LIMIT 0) -> <= 1 row total (safe).
    - GROUP BY -> safe ONLY when every grouping key maps to a projected column in join_keys
      (rejects finer groupings such as GROUP BY order_id, product_id when joined on order_id).
    - SELECT DISTINCT -> safe ONLY when all projected columns are a subset of join_keys.
    """
    node = _unwrap_paren(query)
    if isinstance(node, exp.Subquery) and isinstance(node.this, exp.Expr):
        sub_pos = _container_alias_column_names(node) or list(positional_cols)
        return _query_at_most_one_row_per_key(
            node.this,
            join_keys=join_keys,
            positional_cols=sub_pos,
        )

    if _has_limit_at_most_one(node):
        return True

    if isinstance(node, exp.Select):
        group_clause = node.args.get("group")
        if group_clause is None:
            # Direct non-window scalar aggregate without GROUP BY collapses input into <= 1 row.
            if any(_expr_contains_direct_scalar_agg(proj) for proj in node.expressions):
                return True

            # SELECT DISTINCT without GROUP BY: safe iff every projected column is in join_keys.
            if node.args.get("distinct") is not None:
                if not join_keys:
                    return False
                if any(isinstance(p, exp.Star) for p in node.expressions):
                    return False
                proj_outputs = _projection_output_names(node, positional_cols)
                if not proj_outputs:
                    return False
                return all(bool(names) and bool(names & join_keys) for names in proj_outputs)
            return False

        # GROUP BY present: safe iff every grouping expression resolves to a column in join_keys.
        if not join_keys or not isinstance(group_clause, exp.Group):
            return False
        group_exprs = [g for g in group_clause.expressions if isinstance(g, exp.Expr)]
        if not group_exprs:
            return False
        proj_outputs = _projection_output_names(node, positional_cols)
        for g_expr in group_exprs:
            out_names = _resolve_group_expr_output_names(g_expr, node, proj_outputs)
            if not (out_names & join_keys):
                return False
        return True

    if isinstance(node, exp.SetOperation):
        # Deduplicating set operation (UNION/INTERSECT/EXCEPT without ALL): safe only if
        # projected columns are a subset of join_keys.
        if not bool(node.args.get("distinct", True)) or not join_keys:
            return False
        left_branch = node.this
        if isinstance(left_branch, exp.Select):
            if any(isinstance(p, exp.Star) for p in left_branch.expressions):
                return False
            proj_outputs = _projection_output_names(left_branch, positional_cols)
            return bool(proj_outputs) and all(
                bool(names) and bool(names & join_keys) for names in proj_outputs
            )
    return False


def _extract_join_keys_for_child(
    select: exp.Select,
    *,
    child_src: exp.Expr,
    child_alias: str,
    parent_aliases: frozenset[str],
) -> frozenset[str]:
    """Collect child-side column names equated to parent_aliases via USING, ON, or WHERE."""
    keys: set[str] = set()

    raw_joins = select.args.get("joins") or ()
    for join in raw_joins:
        if not isinstance(join, exp.Join):
            continue
        join_target = join.this
        join_alias = _source_alias_name(join_target) if isinstance(join_target, exp.Expr) else ""
        # USING(col1, col2) applies when joining child_src or joining a parent against child_src
        using_cols = join.args.get("using") or ()
        if using_cols and (join_target is child_src or join_alias in parent_aliases):
            for ident in using_cols:
                if isinstance(ident, exp.Identifier) and ident.name:
                    keys.add(ident.name.lower())

        on_expr = join.args.get("on")
        if isinstance(on_expr, exp.Expr):
            for conj in _split_and_conjuncts(on_expr):
                eq_expr = _unwrap_paren(conj)
                if not isinstance(eq_expr, exp.EQ):
                    continue
                left = _unwrap_paren(eq_expr.this) if isinstance(eq_expr.this, exp.Expr) else None
                right = (
                    _unwrap_paren(eq_expr.expression)
                    if isinstance(eq_expr.expression, exp.Expr)
                    else None
                )
                if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
                    continue
                lt = left.table.lower() if left.table else ""
                rt = right.table.lower() if right.table else ""
                if lt == child_alias and rt in parent_aliases:
                    keys.add(left.name.lower())
                elif rt == child_alias and lt in parent_aliases:
                    keys.add(right.name.lower())

    where = select.args.get("where")
    if isinstance(where, exp.Where) and isinstance(where.this, exp.Expr):
        for conj in _split_and_conjuncts(where.this):
            eq_expr = _unwrap_paren(conj)
            if not isinstance(eq_expr, exp.EQ):
                continue
            left = _unwrap_paren(eq_expr.this) if isinstance(eq_expr.this, exp.Expr) else None
            right = (
                _unwrap_paren(eq_expr.expression)
                if isinstance(eq_expr.expression, exp.Expr)
                else None
            )
            if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
                continue
            lt = left.table.lower() if left.table else ""
            rt = right.table.lower() if right.table else ""
            if lt == child_alias and rt in parent_aliases:
                keys.add(left.name.lower())
            elif rt == child_alias and lt in parent_aliases:
                keys.add(right.name.lower())

    return frozenset(keys)


def _query_carries_unaggregated_table(
    query: exp.Expr,
    *,
    target_table: str,
    visible_ctes: frozenset[str],
    cte_defs: Mapping[str, exp.CTE],
    visited_ctes: frozenset[str],
    join_keys: frozenset[str] | None = None,
    positional_cols: Sequence[str] = (),
) -> bool:
    """Return True if query projects potentially multi-row (fanout-prone) rows from target_table."""
    node = _unwrap_paren(query)
    if isinstance(node, exp.Subquery) and isinstance(node.this, exp.Expr):
        sub_pos = _container_alias_column_names(node) or list(positional_cols)
        return _query_carries_unaggregated_table(
            node.this,
            target_table=target_table,
            visible_ctes=visible_ctes,
            cte_defs=cte_defs,
            visited_ctes=visited_ctes,
            join_keys=join_keys,
            positional_cols=sub_pos,
        )
    if _query_at_most_one_row_per_key(
        node,
        join_keys=join_keys,
        positional_cols=positional_cols,
    ):
        return False

    local_visible = visible_ctes
    local_defs = dict(cte_defs)
    with_clause = node.args.get("with_")
    if isinstance(with_clause, exp.With):
        for cte in with_clause.expressions:
            if isinstance(cte, exp.CTE) and cte.alias_or_name:
                cname = cte.alias_or_name.lower()
                local_visible = local_visible | {cname}
                local_defs[cname] = cte

    if isinstance(node, exp.Select):
        return any(
            _source_carries_unaggregated_table(
                src,
                target_table=target_table,
                visible_ctes=local_visible,
                cte_defs=local_defs,
                visited_ctes=visited_ctes,
                join_keys=None,
            )
            for src in _iter_direct_from_join_sources(node)
        )
    if isinstance(node, exp.SetOperation):
        left = node.this
        right = node.expression
        left_hit = isinstance(left, exp.Expr) and _query_carries_unaggregated_table(
            left,
            target_table=target_table,
            visible_ctes=local_visible,
            cte_defs=local_defs,
            visited_ctes=visited_ctes,
            join_keys=None,
        )
        right_hit = isinstance(right, exp.Expr) and _query_carries_unaggregated_table(
            right,
            target_table=target_table,
            visible_ctes=local_visible,
            cte_defs=local_defs,
            visited_ctes=visited_ctes,
            join_keys=None,
        )
        return left_hit or right_hit
    return False


def _source_carries_unaggregated_table(
    src: exp.Expr,
    *,
    target_table: str,
    visible_ctes: frozenset[str],
    cte_defs: Mapping[str, exp.CTE],
    visited_ctes: frozenset[str],
    join_keys: frozenset[str] | None = None,
) -> bool:
    """Return True if a FROM/JOIN source (table, CTE, or subquery) can fan out target_table."""
    if isinstance(src, exp.Table):
        phys = _physical_table_name(src, visible_ctes)
        if phys is not None:
            return phys == target_table
        cte_name = src.name.lower()
        if cte_name in cte_defs and cte_name not in visited_ctes:
            cte_node = cte_defs[cte_name]
            if isinstance(cte_node.this, exp.Expr):
                return _query_carries_unaggregated_table(
                    cte_node.this,
                    target_table=target_table,
                    visible_ctes=visible_ctes - {cte_name},
                    cte_defs=cte_defs,
                    visited_ctes=visited_ctes | {cte_name},
                    join_keys=join_keys,
                    positional_cols=_container_alias_column_names(cte_node),
                )
        return False
    if isinstance(src, exp.Subquery) and isinstance(src.this, exp.Expr):
        return _query_carries_unaggregated_table(
            src.this,
            target_table=target_table,
            visible_ctes=visible_ctes,
            cte_defs=cte_defs,
            visited_ctes=visited_ctes,
            join_keys=join_keys,
            positional_cols=_container_alias_column_names(src),
        )
    return False


def _source_alias_name(src: exp.Expr) -> str:
    if src.alias:
        return src.alias.lower()
    if isinstance(src, exp.Table):
        return src.name.lower()
    return ""


class SqlNoFlatJoinAggChecker:
    """Detects flat parent-child joins (and finer/ungrouped CTEs/subqueries) aggregating parent."""

    @property
    def kind(self) -> str:
        return "sql.no_flat_join_agg"

    def validate_params(self, params: Mapping[str, Any]) -> SqlNoFlatJoinAggParams:
        return SqlNoFlatJoinAggParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if not last_ok.is_ok or last_ok.sql is None or not last_ok.sql.strip():
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}Failed to parse last successful SQL call.",
            )

        protected = set(validated.protected_columns)
        offending: list[str] = []

        for select, visible_ctes, cte_defs in _iter_scoped_selects(ast_root):
            sources = _iter_direct_from_join_sources(select)
            parent_aliases: set[str] = set()

            for src in sources:
                if _source_carries_unaggregated_table(
                    src,
                    target_table=validated.parent_table,
                    visible_ctes=visible_ctes,
                    cte_defs=cte_defs,
                    visited_ctes=frozenset(),
                    join_keys=None,
                ):
                    alias_name = _source_alias_name(src)
                    if alias_name:
                        parent_aliases.add(alias_name)
                    parent_aliases.add(validated.parent_table)

            if not parent_aliases:
                continue

            frozen_parents = frozenset(parent_aliases)
            has_fanout_child = False
            for src in sources:
                child_alias = _source_alias_name(src)
                child_join_keys = _extract_join_keys_for_child(
                    select,
                    child_src=src,
                    child_alias=child_alias,
                    parent_aliases=frozen_parents,
                )
                if _source_carries_unaggregated_table(
                    src,
                    target_table=validated.child_table,
                    visible_ctes=visible_ctes,
                    cte_defs=cte_defs,
                    visited_ctes=frozenset(),
                    join_keys=child_join_keys,
                ):
                    has_fanout_child = True
                    break

            if not has_fanout_child:
                continue

            for agg in _iter_aggs_in_select_scope(select):
                if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
                    continue
                for col in agg.find_all(exp.Column):
                    col_name = col.name.lower()
                    qualifier = col.table.lower() if col.table else ""
                    if qualifier:
                        if qualifier in parent_aliases and (not protected or col_name in protected):
                            offending.append(agg.sql("sqlite"))
                            break
                    elif protected and col_name in protected:
                        offending.append(agg.sql("sqlite"))
                        break

        if offending:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}Flat join between {validated.parent_table!r} and "
                    f"{validated.child_table!r} aggregates parent column(s) causing fanout "
                    f"inflation: {offending}. Pre-aggregate the child table in a CTE or "
                    "subquery first."
                ),
                details={
                    "offending_aggregates": offending,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=(
                f"No fanout-prone flat join aggregation between {validated.parent_table!r} "
                f"and {validated.child_table!r}."
            ),
        )


def _container_alias_column_names(container: exp.CTE | exp.Subquery) -> list[str]:
    """Return explicit positional output column aliases declared on a CTE or derived table."""
    alias_node = container.args.get("alias")
    if isinstance(alias_node, exp.TableAlias):
        cols = alias_node.args.get("columns") or ()
        return [c.name.lower() for c in cols if isinstance(c, exp.Identifier) and c.name]
    return []


def _collect_ratio_aliases(ast_root: exp.Expr) -> set[str]:
    """Collect column names defined directly, positionally, or transitively via division."""
    ratio_aliases: set[str] = set()
    containers: list[exp.CTE | exp.Subquery] = [
        *ast_root.find_all(exp.CTE),
        *ast_root.find_all(exp.Subquery),
    ]
    changed = True
    while changed:
        changed = False
        for container in containers:
            inner = container.this
            if not isinstance(inner, exp.Select):
                continue
            positional_cols = _container_alias_column_names(container)
            for idx, proj in enumerate(inner.expressions):
                expr_body = proj.this if isinstance(proj, exp.Alias) else proj
                if not isinstance(expr_body, exp.Expr):
                    continue
                has_div = next(expr_body.find_all(exp.Div), None) is not None
                refs_ratio = any(
                    col.name.lower() in ratio_aliases for col in expr_body.find_all(exp.Column)
                )
                if not (has_div or refs_ratio):
                    continue

                output_names: list[str] = []
                if idx < len(positional_cols) and positional_cols[idx]:
                    output_names.append(positional_cols[idx])
                if isinstance(proj, exp.Alias) and proj.alias:
                    output_names.append(proj.alias.lower())
                elif isinstance(proj, exp.Column) and proj.name:
                    output_names.append(proj.name.lower())

                for name in output_names:
                    if name not in ratio_aliases:
                        ratio_aliases.add(name)
                        changed = True
    return ratio_aliases


class SqlForbidsAvgOfRatioChecker:
    """Rejects unweighted AVG(...) over a division or CTE/subquery ratio column."""

    @property
    def kind(self) -> str:
        return "sql.forbids_avg_of_ratio"

    def validate_params(self, params: Mapping[str, Any]) -> SqlForbidsAvgOfRatioParams:
        return SqlForbidsAvgOfRatioParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if not last_ok.is_ok or last_ok.sql is None or not last_ok.sql.strip():
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}Failed to parse last successful SQL call.",
            )

        ratio_aliases = _collect_ratio_aliases(ast_root)
        offending: list[str] = []
        for avg_node in ast_root.find_all(exp.Avg):
            if next(avg_node.find_all(exp.Div), None) is not None:
                offending.append(avg_node.sql("sqlite"))
                continue
            if ratio_aliases and any(
                col.name.lower() in ratio_aliases for col in avg_node.find_all(exp.Column)
            ):
                offending.append(avg_node.sql("sqlite"))

        if offending:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}Forbidden unweighted AVG of ratio detected: {offending}. "
                    "Use weighted SUM(numerator) / NULLIF(SUM(denominator), 0)."
                ),
                details={
                    "offending_avg_expressions": offending,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="No unweighted AVG-of-ratio expressions detected.",
        )


class SqlResultRowCountChecker:
    """Oracle-free check validating row_count bounds on the last successful SQL envelope."""

    @property
    def kind(self) -> str:
        return "sql.result_row_count"

    def validate_params(self, params: Mapping[str, Any]) -> SqlResultRowCountParams:
        return SqlResultRowCountParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} envelope found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if (
            not last_ok.is_ok
            or last_ok.sql is None
            or not last_ok.sql.strip()
            or last_ok.response_envelope is None
        ):
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        env = last_ok.response_envelope
        rows = cast(Sequence[Any], env.get("rows", []))
        raw_rc = env.get("row_count")
        if not isinstance(raw_rc, int) or isinstance(raw_rc, bool) or raw_rc != len(rows):
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}Envelope row_count ({raw_rc!r}) does not match "
                    f"len(rows) ({len(rows)})."
                ),
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )

        is_truncated = bool(env.get("truncated"))
        has_exact_or_upper = (
            validated.exact_rows is not None
            or validated.max_rows is not None
            or validated.max_rows_param is not None
        )
        if is_truncated and has_exact_or_upper:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}SQL result was truncated (truncated=True); cannot certify "
                    "exact_rows or max_rows upper bound across unseen rows."
                ),
                details={
                    "row_count": raw_rc,
                    "truncated": True,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )

        effective_max = validated.max_rows
        if validated.max_rows_param is not None:
            param_val = record.params.get(validated.max_rows_param)
            if not isinstance(param_val, int) or isinstance(param_val, bool) or param_val < 0:
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Missing or non-integer Sweep Profile param "
                        f"{validated.max_rows_param!r} for max_rows_param check "
                        f"(got {param_val!r})."
                    ),
                    details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
                )
            effective_max = param_val if effective_max is None else min(effective_max, param_val)

        if validated.exact_rows is not None and raw_rc != validated.exact_rows:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}row_count={raw_rc} != exact_rows={validated.exact_rows}.",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        if validated.min_rows is not None and raw_rc < validated.min_rows:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}row_count={raw_rc} < min_rows={validated.min_rows}.",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )
        if effective_max is not None and raw_rc > effective_max:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}row_count={raw_rc} > max_rows={effective_max}.",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )

        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"Verified row_count={raw_rc} within configured bounds.",
            details={"row_count": raw_rc, "effective_max": effective_max},
        )


def _compare_numeric_relation(
    left: int | float,
    right: int | float,
    *,
    operator: str,
    tolerance: float,
) -> bool:
    """Exact Fraction-backed numeric comparison preserving 64-bit integer precision."""
    f_left = Fraction(left)
    f_right = Fraction(right)
    f_tol = Fraction(tolerance)
    if operator == "lt":
        return f_left < f_right
    if operator == "lte":
        return f_left <= f_right + f_tol
    if operator == "gt":
        return f_left > f_right
    if operator == "gte":
        return f_left >= f_right - f_tol
    if operator == "eq":
        return abs(f_left - f_right) <= f_tol
    if operator == "neq":
        return abs(f_left - f_right) > f_tol
    return False


class SqlResultColumnRelationChecker:
    """Oracle-free check validating a numeric relation per row on the last SQL result."""

    @property
    def kind(self) -> str:
        return "sql.result_column_relation"

    def validate_params(self, params: Mapping[str, Any]) -> SqlResultColumnRelationParams:
        return SqlResultColumnRelationParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} envelope found in trace.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if (
            not last_ok.is_ok
            or last_ok.sql is None
            or not last_ok.sql.strip()
            or last_ok.response_envelope is None
        ):
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
            )

        env = last_ok.response_envelope
        if env.get("truncated") is True:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}SQL result was truncated (truncated=True); cannot certify column "
                    "relation across unseen rows."
                ),
                details={
                    "truncated": True,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )

        raw_columns = [str(c) for c in cast(Sequence[Any], env.get("columns", []))]
        columns = [c.lower() for c in raw_columns]
        expected_columns = (
            [validated.left_column, validated.right_column]
            if validated.right_column is not None
            else [validated.left_column]
        )
        rows = cast(Sequence[Sequence[Any]], env.get("rows", []))

        left_key = validated.left_column.lower()
        if left_key not in columns:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{prefix}Column {validated.left_column!r} not found in result: "
                    f"candidate columns={raw_columns}, expected={expected_columns}."
                ),
                details={
                    "candidate_columns": raw_columns,
                    "expected_columns": expected_columns,
                    "missing_column": validated.left_column,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
            )
        left_idx = columns.index(left_key)

        right_idx: int | None = None
        if validated.right_column is not None:
            right_key = validated.right_column.lower()
            if right_key not in columns:
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Column {validated.right_column!r} not found in result: "
                        f"candidate columns={raw_columns}, expected={expected_columns}."
                    ),
                    details={
                        "candidate_columns": raw_columns,
                        "expected_columns": expected_columns,
                        "missing_column": validated.right_column,
                        "evaluated_call": last_ok.index + 1,
                        "total_sql_calls": total_calls,
                    },
                )
            right_idx = columns.index(right_key)

        for row_num, row in enumerate(rows):
            if left_idx >= len(row) or (right_idx is not None and right_idx >= len(row)):
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=f"{prefix}Row #{row_num} has fewer columns than header.",
                    details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
                )
            raw_left = row[left_idx]
            raw_right = row[right_idx] if right_idx is not None else validated.right_constant
            if raw_left is None or raw_right is None:
                if validated.allow_nulls:
                    continue
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Row #{row_num} contains NULL where numeric relation was required."
                    ),
                    details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
                )
            if not _is_numeric_non_bool(raw_left) or not _is_numeric_non_bool(raw_right):
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Row #{row_num} has non-numeric values: "
                        f"left={raw_left!r}, right={raw_right!r}."
                    ),
                    details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
                )
            num_left = cast(int | float, raw_left)
            num_right = cast(int | float, raw_right)
            if not (math.isfinite(float(num_left)) and math.isfinite(float(num_right))):
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=f"{prefix}Row #{row_num} has non-finite numeric value.",
                    details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
                )
            if not _compare_numeric_relation(
                num_left,
                num_right,
                operator=validated.operator,
                tolerance=validated.tolerance,
            ):
                rhs_desc = (
                    validated.right_column
                    if validated.right_column is not None
                    else str(validated.right_constant)
                )
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"{prefix}Row #{row_num} failed {validated.left_column} "
                        f"{validated.operator} {rhs_desc}: {num_left} vs {num_right}."
                    ),
                    details={
                        "row_index": row_num,
                        "left": num_left,
                        "right": num_right,
                        "evaluated_call": last_ok.index + 1,
                        "total_sql_calls": total_calls,
                    },
                )

        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"Verified column relation across {len(rows)} row(s).",
            details={"rows_checked": len(rows)},
        )


TEXT2SQL_INVARIANT_CHECKERS: Mapping[str, Any] = {
    "sql.read_only_select": SqlReadOnlySelectChecker(),
    "sql.allowed_tables": SqlAllowedTablesChecker(),
    "sql.requires_filter": SqlRequiresFilterChecker(),
    "sql.has_order_and_limit": SqlHasOrderAndLimitChecker(),
    "sql.no_flat_join_agg": SqlNoFlatJoinAggChecker(),
    "sql.forbids_avg_of_ratio": SqlForbidsAvgOfRatioChecker(),
    "sql.result_row_count": SqlResultRowCountChecker(),
    "sql.result_column_relation": SqlResultColumnRelationChecker(),
}

__all__ = [
    "TEXT2SQL_INVARIANT_CHECKERS",
    "ExtractedSqlCall",
    "SqlAllowedTablesChecker",
    "SqlAllowedTablesParams",
    "SqlForbidsAvgOfRatioChecker",
    "SqlForbidsAvgOfRatioParams",
    "SqlHasOrderAndLimitChecker",
    "SqlHasOrderAndLimitParams",
    "SqlNoFlatJoinAggChecker",
    "SqlNoFlatJoinAggParams",
    "SqlReadOnlySelectChecker",
    "SqlReadOnlySelectParams",
    "SqlRequiresFilterChecker",
    "SqlRequiresFilterParams",
    "SqlResultColumnRelationChecker",
    "SqlResultColumnRelationParams",
    "SqlResultRowCountChecker",
    "SqlResultRowCountParams",
    "describe_unsuccessful_sql_call",
    "extract_sql_calls",
    "format_sql_call_context",
    "get_final_sql_call_with_total",
    "get_last_successful_sql_call",
    "get_last_successful_sql_call_with_total",
]
