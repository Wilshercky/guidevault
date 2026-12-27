"""Eight strict sql.* Property Invariants (6 sqlglot AST + 2 oracle-free result checks)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class ExtractedSqlCall:
    """Single paired SQL tool invocation and its captured response envelope."""

    index: int
    sql: str | None
    response_envelope: dict[str, Any] | None
    is_ok: bool


def _is_valid_ok_envelope(body: Any) -> bool:
    if not isinstance(body, Mapping):
        return False
    typed = cast(Mapping[Any, Any], body)
    return (
        typed.get("status") == "ok"
        and isinstance(typed.get("columns"), list)
        and isinstance(typed.get("rows"), list)
    )


def extract_sql_calls(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> tuple[ExtractedSqlCall, ...]:
    """Extract all SQL tool calls paired with their corresponding response envelopes."""
    matching_calls: list[dict[str, Any]] = [
        call for call in record.tool_calls if str(call.get("name", "")) == tool_name
    ]
    matching_responses: list[dict[str, Any]] = [
        resp for resp in record.tool_responses if str(resp.get("name", "")) == tool_name
    ]

    resp_by_id: dict[str, dict[str, Any]] = {}
    for resp in matching_responses:
        call_id = resp.get("id") or resp.get("call_id")
        if isinstance(call_id, str) and call_id:
            resp_by_id[call_id] = resp

    extracted: list[ExtractedSqlCall] = []
    for idx, call in enumerate(matching_calls):
        raw_args = call.get("args")
        sql_val: str | None = None
        if isinstance(raw_args, Mapping):
            typed_args = cast(Mapping[Any, Any], raw_args)
            candidate_sql = typed_args.get("sql")
            if isinstance(candidate_sql, str):
                sql_val = candidate_sql

        call_id = call.get("id") or call.get("call_id")
        matched_resp: dict[str, Any] | None = None
        if isinstance(call_id, str) and call_id in resp_by_id:
            matched_resp = resp_by_id[call_id]
        elif idx < len(matching_responses):
            matched_resp = matching_responses[idx]

        envelope: dict[str, Any] | None = None
        if matched_resp is not None:
            raw_body = matched_resp.get("response")
            if isinstance(raw_body, Mapping):
                envelope = dict(cast(Mapping[str, Any], raw_body))

        extracted.append(
            ExtractedSqlCall(
                index=idx,
                sql=sql_val,
                response_envelope=envelope,
                is_ok=_is_valid_ok_envelope(envelope),
            )
        )
    return tuple(extracted)


def get_last_successful_sql_call(
    record: CaseRunRecord,
    *,
    tool_name: str = "run_sql",
) -> ExtractedSqlCall | None:
    """Return the last SQL tool call whose response envelope succeeded (status == 'ok')."""
    calls = extract_sql_calls(record, tool_name=tool_name)
    for item in reversed(calls):
        if item.is_ok and item.sql is not None and item.sql.strip():
            return item
    return None


def _parse_single_sqlite_ast(sql: str) -> exp.Expr | None:
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except SqlglotError:
        return None
    non_empty = [s for s in stmts if s is not None]
    if len(stmts) != 1 or len(non_empty) != 1:
        return None
    return non_empty[0]


def _collect_cte_names(root: exp.Expr) -> set[str]:
    names: set[str] = set()
    for cte in root.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            names.add(alias.lower())
    return names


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


def _direct_table_sources(select: exp.Select, cte_names: set[str]) -> dict[str, str]:
    """Return mapping of lowercase alias/name -> lowercase physical table name for a SELECT."""
    alias_to_table: dict[str, str] = {}
    sources: list[exp.Expr] = []

    from_clause = select.args.get("from_") or select.args.get("from")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Expr):
        sources.append(from_clause.this)

    raw_joins = select.args.get("joins") or ()
    for join in raw_joins:
        if isinstance(join, exp.Join) and isinstance(join.this, exp.Expr):
            sources.append(join.this)

    for src in sources:
        if isinstance(src, exp.Table):
            tname = src.name.lower()
            if not tname or tname in cte_names:
                continue
            alias = src.alias.lower() if src.alias else tname
            alias_to_table[alias] = tname
            alias_to_table.setdefault(tname, tname)
    return alias_to_table


def _column_matches_target(
    col: exp.Column,
    *,
    target_column: str,
    target_table: str | None,
    alias_map: Mapping[str, str],
) -> bool:
    if col.name.lower() != target_column:
        return False
    if target_table is None:
        return True
    qualifier = col.table.lower() if col.table else ""
    if qualifier:
        return alias_map.get(qualifier, qualifier) == target_table
    # Unqualified column matches if the target table is present in this SELECT's direct tables.
    return target_table in set(alias_map.values())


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
        # Only INNER (or default unspecified) joins filter outer rows via ON predicates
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
    require_tie_breaker_column: str | None = None
    tool_name: str = "run_sql"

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
        for call in calls:
            if call.sql is None or not call.sql.strip():
                violations.append({"call_index": call.index, "error": "Missing or empty sql arg."})
                continue
            try:
                validate_readonly_select_sql(call.sql)
            except SqlReadOnlyViolationError as exc:
                violations.append({"call_index": call.index, "error": str(exc)})

        if violations:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"{len(violations)} of {len(calls)} SQL tool call(s) violated "
                    f"read-only SELECT policy: {violations}"
                ),
                details={"violations": violations, "total_calls": len(calls)},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"All {len(calls)} SQL tool call(s) are valid read-only SELECT statements.",
            details={"total_calls": len(calls)},
        )


class SqlAllowedTablesChecker:
    """Checks physical tables referenced by the last successful SQL call against allowlist."""

    @property
    def kind(self) -> str:
        return "sql.allowed_tables"

    def validate_params(self, params: Mapping[str, Any]) -> SqlAllowedTablesParams:
        return SqlAllowedTablesParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Failed to parse last successful SQL call as single SQLite statement.",
            )

        cte_names = _collect_cte_names(ast_root)
        referenced = sorted(
            {
                tbl.name.lower()
                for tbl in ast_root.find_all(exp.Table)
                if tbl.name and tbl.name.lower() not in cte_names
            }
        )
        allowed_set = set(validated.allowed)
        disallowed = [t for t in referenced if t not in allowed_set]
        if disallowed:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"SQL referenced disallowed table(s): {disallowed} "
                    f"(allowed: {sorted(allowed_set)})."
                ),
                details={"referenced_tables": referenced, "disallowed_tables": disallowed},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"All referenced tables {referenced} are allowed.",
            details={"referenced_tables": referenced},
        )


def _extract_select_column_predicates(
    select: exp.Select,
    *,
    cte_names: set[str],
    target_table: str | None,
    target_column: str,
) -> list[tuple[str, Any]]:
    """Extract normalized conjunctive predicates on (target_table, target_column) for one SELECT."""
    alias_map = _direct_table_sources(select, cte_names)
    preds: list[tuple[str, Any]] = []
    for conj in _iter_conjunctive_predicates_for_select(select):
        negated = False
        expr = _unwrap_paren(conj)
        while isinstance(expr, exp.Not) and isinstance(expr.this, exp.Expr):
            negated = not negated
            expr = _unwrap_paren(expr.this)

        # Column = Literal  or  Literal = Column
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
            if col_node is not None and _column_matches_target(
                col_node,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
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

        # Column IN (lit1, lit2, ...)  or  Column NOT IN (...)
        if isinstance(expr, exp.In) and isinstance(expr.this, exp.Expr):
            col_cand = _unwrap_paren(expr.this)
            if isinstance(col_cand, exp.Column) and _column_matches_target(
                col_cand,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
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

        # Column IS NOT NULL
        if isinstance(expr, exp.Is) and isinstance(expr.this, exp.Expr):
            col_cand = _unwrap_paren(expr.this)
            rhs = _unwrap_paren(expr.expression) if isinstance(expr.expression, exp.Expr) else None
            if (
                isinstance(col_cand, exp.Column)
                and isinstance(rhs, exp.Null)
                and _column_matches_target(
                    col_cand,
                    target_column=target_column,
                    target_table=target_table,
                    alias_map=alias_map,
                )
            ):
                if negated:
                    preds.append(("is_not_null", None))
                else:
                    preds.append(("other", expr.sql("sqlite")))
            continue

        # Range comparisons: >=, <, >, <= (handles swapped operand order too)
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
            if isinstance(left, exp.Column) and _column_matches_target(
                left,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
            ):
                preds.append((forward_op, right.sql("sqlite") if right is not None else ""))
            elif isinstance(right, exp.Column) and _column_matches_target(
                right,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
            ):
                preds.append((reverse_op, left.sql("sqlite") if left is not None else ""))
            continue

        # NOT col (boolean shorthand for col = 0 in SQLite)
        if (
            negated
            and isinstance(expr, exp.Column)
            and _column_matches_target(
                expr,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
            )
        ):
            preds.append(("eq", 0))
            continue

        # Fallback: any other conjunctive predicate directly referencing target column
        # (e.g. BETWEEN, LIKE, etc. — satisfies operator="any", NOT range_half_open)
        for col_ref in expr.find_all(exp.Column):
            if _column_matches_target(
                col_ref,
                target_column=target_column,
                target_table=target_table,
                alias_map=alias_map,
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
    # allow_only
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
    """Alias-aware filter checker supporting allow_only enum equivalence & half-open ranges."""

    @property
    def kind(self) -> str:
        return "sql.requires_filter"

    def validate_params(self, params: Mapping[str, Any]) -> SqlRequiresFilterParams:
        return SqlRequiresFilterParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Failed to parse last successful SQL call as single SQLite statement.",
            )

        target_table, target_column = validated.resolved_table_and_column()
        col_label = f"{target_table}.{target_column}" if target_table else target_column
        cte_names = _collect_cte_names(ast_root)
        all_selects = list(ast_root.find_all(exp.Select))

        if target_table is not None:
            # Every SELECT directly scanning target_table must satisfy the filter
            # (prevents a filtered subquery or CTE from masking an unfiltered outer scan).
            scanning_selects = [
                sel
                for sel in all_selects
                if target_table in set(_direct_table_sources(sel, cte_names).values())
            ]
            if not scanning_selects:
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=f"Required table {target_table!r} is not referenced in SQL query.",
                )
            total_preds = 0
            last_reason = ""
            for sel in scanning_selects:
                sel_preds = _extract_select_column_predicates(
                    sel,
                    cte_names=cte_names,
                    target_table=target_table,
                    target_column=target_column,
                )
                total_preds += len(sel_preds)
                ok, reason = _evaluate_predicates_against_rule(
                    sel_preds,
                    col_label=col_label,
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
                        message=reason,
                        details={
                            "column": col_label,
                            "operator": validated.operator,
                            "predicate_count": len(sel_preds),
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
                    "predicate_count": total_preds,
                },
            )

        combined_preds: list[tuple[str, Any]] = []
        for sel in all_selects:
            combined_preds.extend(
                _extract_select_column_predicates(
                    sel,
                    cte_names=cte_names,
                    target_table=None,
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
            message=reason,
            details={
                "column": col_label,
                "operator": validated.operator,
                "predicate_count": len(combined_preds),
            },
        )


class SqlHasOrderAndLimitChecker:
    """Verifies outermost query has deterministic ORDER BY (plus optional tie-breaker) & LIMIT."""

    @property
    def kind(self) -> str:
        return "sql.has_order_and_limit"

    def validate_params(self, params: Mapping[str, Any]) -> SqlHasOrderAndLimitParams:
        return SqlHasOrderAndLimitParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Failed to parse last successful SQL call.",
            )

        order_clause = ast_root.args.get("order")
        limit_clause = ast_root.args.get("limit")
        ordered_exprs: list[exp.Ordered] = (
            [e for e in order_clause.expressions if isinstance(e, exp.Ordered)]
            if isinstance(order_clause, exp.Order)
            else []
        )

        issues: list[str] = []
        if validated.require_order_by:
            if not ordered_exprs:
                issues.append("missing ORDER BY clause")
            elif len(ordered_exprs) < validated.min_order_keys:
                issues.append(
                    f"ORDER BY has {len(ordered_exprs)} key(s), "
                    f"expected >= {validated.min_order_keys}"
                )
            if validated.require_tie_breaker_column is not None and ordered_exprs:
                tie_col = validated.require_tie_breaker_column
                secondary_cols = {
                    col.name.lower()
                    for ord_expr in ordered_exprs[1:]
                    for col in ord_expr.find_all(exp.Column)
                }
                if tie_col not in secondary_cols:
                    issues.append(
                        f"ORDER BY missing tie-breaker column {tie_col!r} after primary sort key"
                    )

        if validated.require_limit and not isinstance(limit_clause, exp.Limit):
            issues.append("missing LIMIT clause")

        if issues:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="; ".join(issues),
                details={
                    "order_key_count": len(ordered_exprs),
                    "has_limit": limit_clause is not None,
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
                f"LIMIT={limit_clause is not None}."
            ),
        )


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


class SqlNoFlatJoinAggChecker:
    """Detects flat parent-child joins aggregating parent columns without pre-aggregation."""

    @property
    def kind(self) -> str:
        return "sql.no_flat_join_agg"

    def validate_params(self, params: Mapping[str, Any]) -> SqlNoFlatJoinAggParams:
        return SqlNoFlatJoinAggParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Failed to parse last successful SQL call.",
            )

        cte_names = _collect_cte_names(ast_root)
        protected = set(validated.protected_columns)
        offending: list[str] = []

        for select in ast_root.find_all(exp.Select):
            alias_map = _direct_table_sources(select, cte_names)
            tables_in_scope = set(alias_map.values())
            if validated.parent_table not in tables_in_scope or (
                validated.child_table not in tables_in_scope
            ):
                continue

            for agg in _iter_aggs_in_select_scope(select):
                # COUNT(DISTINCT ...) on parent key is fanout-safe
                if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
                    continue
                for col in agg.find_all(exp.Column):
                    col_name = col.name.lower()
                    qualifier = col.table.lower() if col.table else ""
                    resolved_tbl = alias_map.get(qualifier, qualifier) if qualifier else None
                    if resolved_tbl == validated.parent_table:
                        if not protected or col_name in protected:
                            offending.append(agg.sql("sqlite"))
                            break
                    elif resolved_tbl is None and protected and col_name in protected:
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
                    f"Flat join between {validated.parent_table!r} and {validated.child_table!r} "
                    f"aggregates parent column(s) causing fanout inflation: {offending}. "
                    "Pre-aggregate the child table in a CTE or subquery first."
                ),
                details={"offending_aggregates": offending},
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


def _collect_ratio_aliases(ast_root: exp.Expr) -> set[str]:
    """Collect column aliases defined directly or transitively via division in CTEs/subqueries."""
    ratio_aliases: set[str] = set()
    containers = [*ast_root.find_all(exp.CTE), *ast_root.find_all(exp.Subquery)]
    changed = True
    while changed:
        changed = False
        for container in containers:
            inner = container.this
            if not isinstance(inner, exp.Select):
                continue
            for proj in inner.expressions:
                if not isinstance(proj, exp.Alias):
                    continue
                alias_name = proj.alias.lower()
                if not alias_name or alias_name in ratio_aliases:
                    continue
                has_div = next(proj.this.find_all(exp.Div), None) is not None
                refs_ratio = any(
                    col.name.lower() in ratio_aliases for col in proj.this.find_all(exp.Column)
                )
                if has_div or refs_ratio:
                    ratio_aliases.add(alias_name)
                    changed = True
    return ratio_aliases


class SqlForbidsAvgOfRatioChecker:
    """Rejects unweighted AVG(...) over a division or CTE-derived ratio column."""

    @property
    def kind(self) -> str:
        return "sql.forbids_avg_of_ratio"

    def validate_params(self, params: Mapping[str, Any]) -> SqlForbidsAvgOfRatioParams:
        return SqlForbidsAvgOfRatioParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found in trace.",
            )
        ast_root = _parse_single_sqlite_ast(last_ok.sql)
        if ast_root is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Failed to parse last successful SQL call.",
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
                    f"Forbidden unweighted AVG of ratio detected: {offending}. "
                    "Use weighted SUM(numerator) / NULLIF(SUM(denominator), 0)."
                ),
                details={"offending_avg_expressions": offending},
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
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.response_envelope is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} envelope found in trace.",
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
                message=f"Envelope row_count ({raw_rc!r}) does not match len(rows) ({len(rows)}).",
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
                        f"Missing or non-integer Sweep Profile param {validated.max_rows_param!r} "
                        f"for max_rows_param check (got {param_val!r})."
                    ),
                )
            effective_max = param_val if effective_max is None else min(effective_max, param_val)

        if validated.exact_rows is not None and raw_rc != validated.exact_rows:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"row_count={raw_rc} != exact_rows={validated.exact_rows}.",
            )
        if validated.min_rows is not None and raw_rc < validated.min_rows:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"row_count={raw_rc} < min_rows={validated.min_rows}.",
            )
        if effective_max is not None and raw_rc > effective_max:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"row_count={raw_rc} > max_rows={effective_max}.",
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
    left: float,
    right: float,
    *,
    operator: str,
    tolerance: float,
) -> bool:
    if operator == "lt":
        return left < right
    if operator == "lte":
        return left <= right + tolerance
    if operator == "gt":
        return left > right
    if operator == "gte":
        return left >= right - tolerance
    if operator == "eq":
        return abs(left - right) <= tolerance
    if operator == "neq":
        return abs(left - right) > tolerance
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
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.response_envelope is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} envelope found in trace.",
            )

        env = last_ok.response_envelope
        columns = [str(c).lower() for c in cast(Sequence[Any], env.get("columns", []))]
        rows = cast(Sequence[Sequence[Any]], env.get("rows", []))

        left_key = validated.left_column.lower()
        if left_key not in columns:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"Column {validated.left_column!r} not found in result columns {columns}.",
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
                        f"Column {validated.right_column!r} not found in result columns {columns}."
                    ),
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
                    message=f"Row #{row_num} has fewer columns than header.",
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
                    message=f"Row #{row_num} contains NULL where numeric relation was required.",
                )
            if not _is_numeric_non_bool(raw_left) or not _is_numeric_non_bool(raw_right):
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=(
                        f"Row #{row_num} has non-numeric values: "
                        f"left={raw_left!r}, right={raw_right!r}."
                    ),
                )
            f_left = float(raw_left)
            f_right = float(raw_right)
            if not (math.isfinite(f_left) and math.isfinite(f_right)):
                return CheckResult(
                    card_id="",
                    eval_id=record.eval_id,
                    check_id="",
                    kind=self.kind,
                    verdict=CheckVerdict.FAIL,
                    message=f"Row #{row_num} has non-finite numeric value.",
                )
            if not _compare_numeric_relation(
                f_left,
                f_right,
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
                        f"Row #{row_num} failed {validated.left_column} {validated.operator} "
                        f"{rhs_desc}: {f_left} vs {f_right}."
                    ),
                    details={"row_index": row_num, "left": f_left, "right": f_right},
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
    "extract_sql_calls",
    "get_last_successful_sql_call",
]
