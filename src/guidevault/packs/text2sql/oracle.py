"""Re-executed read-only SQLite Dynamic Oracle (sql.sqlite_query)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlglot import exp

from guidevault.errors import MissingSweepParamError
from guidevault.models import CaseRunRecord, CheckResult, CheckVerdict
from guidevault.packs.text2sql.invariants import get_last_successful_sql_call
from guidevault.packs.text2sql.sandbox import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TIMEOUT_MS,
    SqlReadOnlyViolationError,
    execute_readonly_sql,
    validate_readonly_select_sql,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_VALID_COMPARISONS: frozenset[str] = frozenset({"exact_ordered", "unordered"})


class SqliteQueryOracleSpec(BaseModel):
    """Strict spec schema for sql.sqlite_query Dynamic Oracle."""

    model_config = _STRICT_CONFIG

    sql: str
    db_path: str | None = None
    column_match: Literal["positional", "by_name"] = "positional"
    tool_name: str = "run_sql"
    timeout_ms: int = Field(default=DEFAULT_TIMEOUT_MS, ge=1, le=60_000)
    max_rows: int = Field(default=DEFAULT_MAX_ROWS, ge=1, le=100_000)

    @field_validator("sql")
    @classmethod
    def _validate_oracle_sql(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Oracle SQL must be non-empty.")
        try:
            ast_root = validate_readonly_select_sql(stripped)
        except SqlReadOnlyViolationError as exc:
            raise ValueError(f"Oracle SQL must be a single read-only SELECT: {exc}") from exc
        for placeholder in ast_root.find_all(exp.Placeholder):
            if not placeholder.name:
                raise ValueError(
                    "Oracle SQL must use named ':param' bind placeholders, not positional '?'."
                )
        return stripped

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped

    @field_validator("db_path")
    @classmethod
    def _check_db_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("db_path must be non-empty when set.")
        return stripped


def _extract_named_sql_params(sql: str) -> tuple[str, ...]:
    ast_root = validate_readonly_select_sql(sql)
    names = {p.name for p in ast_root.find_all(exp.Placeholder) if p.name}
    return tuple(sorted(names))


def _values_equal(left: Any, right: Any, *, tolerance: float) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        fl = float(left)
        fr = float(right)
        if not (math.isfinite(fl) and math.isfinite(fr)):
            return False
        return abs(fl - fr) <= tolerance
    if isinstance(left, (int, float)) or isinstance(right, (int, float)):
        return False
    return type(left) is type(right) and bool(left == right)


def _rows_equal(left: Sequence[Any], right: Sequence[Any], *, tolerance: float) -> bool:
    if len(left) != len(right):
        return False
    return all(
        _values_equal(lv, rv, tolerance=tolerance) for lv, rv in zip(left, right, strict=True)
    )


def _align_rows(
    *,
    cand_cols: Sequence[str],
    cand_rows: Sequence[Sequence[Any]],
    oracle_cols: Sequence[str],
    column_match: Literal["positional", "by_name"],
) -> tuple[list[tuple[Any, ...]] | None, str | None]:
    if len(cand_cols) != len(oracle_cols):
        return (
            None,
            f"Column count mismatch: candidate has {len(cand_cols)} ({list(cand_cols)}), "
            f"oracle has {len(oracle_cols)} ({list(oracle_cols)}).",
        )

    if column_match == "positional":
        return [tuple(r) for r in cand_rows], None

    # by_name mode: case-insensitive exact set match with no duplicate names
    cand_lower = [c.lower() for c in cand_cols]
    oracle_lower = [c.lower() for c in oracle_cols]
    if len(set(cand_lower)) != len(cand_lower):
        return None, f"Candidate result contains duplicate column names: {list(cand_cols)}."
    if len(set(oracle_lower)) != len(oracle_lower):
        return None, f"Oracle result contains duplicate column names: {list(oracle_cols)}."
    if set(cand_lower) != set(oracle_lower):
        return (
            None,
            f"Column names mismatch (by_name): candidate={list(cand_cols)}, "
            f"oracle={list(oracle_cols)}.",
        )
    idx_map = [cand_lower.index(name) for name in oracle_lower]
    reordered = [tuple(row[i] for i in idx_map) for row in cand_rows]
    return reordered, None


def _compare_row_sets(
    cand_rows: Sequence[Sequence[Any]],
    oracle_rows: Sequence[Sequence[Any]],
    *,
    comparison: str,
    tolerance: float,
) -> tuple[bool, str]:
    if len(cand_rows) != len(oracle_rows):
        return (
            False,
            f"Row count mismatch: candidate returned {len(cand_rows)} row(s), "
            f"oracle returned {len(oracle_rows)} row(s).",
        )

    if comparison == "exact_ordered":
        for idx, (crow, orow) in enumerate(zip(cand_rows, oracle_rows, strict=True)):
            if not _rows_equal(crow, orow, tolerance=tolerance):
                return (
                    False,
                    f"Row #{idx} mismatch (exact_ordered): candidate={list(crow)!r} "
                    f"vs oracle={list(orow)!r} (tolerance={tolerance}).",
                )
        return True, f"Matched {len(oracle_rows)} row(s) (exact_ordered, tolerance={tolerance})."

    # Unordered multiset matching with tolerance
    unmatched_indices = list(range(len(oracle_rows)))
    for c_idx, crow in enumerate(cand_rows):
        found_pos: int | None = None
        for pos, o_idx in enumerate(unmatched_indices):
            if _rows_equal(crow, oracle_rows[o_idx], tolerance=tolerance):
                found_pos = pos
                break
        if found_pos is None:
            return (
                False,
                f"Candidate row #{c_idx} {list(crow)!r} has no matching oracle row (unordered).",
            )
        unmatched_indices.pop(found_pos)
    return True, f"Matched {len(oracle_rows)} row(s) (unordered, tolerance={tolerance})."


class SqliteQueryOracleRunner:
    """Dynamic Oracle re-executing candidate SQL and oracle SQL against one read-only snapshot."""

    @property
    def kind(self) -> str:
        return "sql.sqlite_query"

    def validate_spec(self, spec: Mapping[str, Any]) -> SqliteQueryOracleSpec:
        return SqliteQueryOracleSpec.model_validate(dict(spec))

    def required_params(self, spec: Mapping[str, Any]) -> tuple[str, ...]:
        validated = self.validate_spec(spec)
        return _extract_named_sql_params(validated.sql)

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        validated = self.validate_spec(spec)
        if comparison not in _VALID_COMPARISONS:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=(
                    f"Unsupported comparison mode {comparison!r}; "
                    f"expected one of {sorted(_VALID_COMPARISONS)}."
                ),
            )

        opts = dict(pack_options or {})
        raw_db_path = opts.get("db_path") or validated.db_path
        if not isinstance(raw_db_path, str) or not raw_db_path.strip():
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=(
                    "Missing SQLite database path for sql.sqlite_query oracle; "
                    "pass --pack-option db_path=<path> or set spec.db_path."
                ),
            )
        db_path = Path(raw_db_path).resolve()
        if not db_path.is_file():
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=f"SQLite database file does not exist: {db_path}",
            )

        # Fail closed with MISSING_SWEEP_PARAM if any :param in oracle SQL is missing
        req_params = _extract_named_sql_params(validated.sql)
        bind_params: dict[str, Any] = {}
        for pname in req_params:
            if pname not in record.params or record.params[pname] is None:
                raise MissingSweepParamError(
                    f"Missing required Sweep Profile parameter {pname!r} for sql.sqlite_query "
                    f"Dynamic Oracle in eval_id {record.eval_id!r}."
                )
            bind_params[pname] = record.params[pname]

        # Grade last successful SQL call by RE-EXECUTING its SQL (never trusting trace rows)
        last_ok = get_last_successful_sql_call(record, tool_name=validated.tool_name)
        if last_ok is None or last_ok.sql is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found to re-execute.",
            )

        cand_env = execute_readonly_sql(
            db_path,
            last_ok.sql,
            timeout_ms=validated.timeout_ms,
            max_rows=validated.max_rows,
        )
        if cand_env["status"] != "ok":
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"Candidate SQL re-execution failed ({cand_env['status']}): {cand_env['error']}"
                ),
            )

        oracle_env = execute_readonly_sql(
            db_path,
            validated.sql,
            params=bind_params,
            timeout_ms=validated.timeout_ms,
            max_rows=validated.max_rows,
        )
        if oracle_env["status"] != "ok":
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=(
                    f"Oracle SQL execution failed ({oracle_env['status']}): {oracle_env['error']}"
                ),
            )

        if cand_env["truncated"] or oracle_env["truncated"]:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    "SQL result truncated at max_rows cap; cannot certify exact oracle equivalence."
                ),
            )

        cand_cols = cast(list[str], cand_env["columns"])
        cand_rows = cast(list[list[Any]], cand_env["rows"])
        oracle_cols = cast(list[str], oracle_env["columns"])
        oracle_rows = cast(list[list[Any]], oracle_env["rows"])

        aligned_cand, col_err = _align_rows(
            cand_cols=cand_cols,
            cand_rows=cand_rows,
            oracle_cols=oracle_cols,
            column_match=validated.column_match,
        )
        if col_err is not None or aligned_cand is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=col_err or "Column alignment failed.",
            )

        matched, msg = _compare_row_sets(
            aligned_cand,
            oracle_rows,
            comparison=comparison,
            tolerance=tolerance,
        )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="dynamic_oracle",
            kind=self.kind,
            verdict=CheckVerdict.PASS if matched else CheckVerdict.FAIL,
            message=msg,
            details={
                "column_match": validated.column_match,
                "comparison": comparison,
                "candidate_row_count": len(cand_rows),
                "oracle_row_count": len(oracle_rows),
            },
        )


TEXT2SQL_ORACLE_RUNNERS: Mapping[str, Any] = {
    "sql.sqlite_query": SqliteQueryOracleRunner(),
}

__all__ = [
    "TEXT2SQL_ORACLE_RUNNERS",
    "SqliteQueryOracleRunner",
    "SqliteQueryOracleSpec",
]
