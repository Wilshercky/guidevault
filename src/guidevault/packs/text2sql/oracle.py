"""Re-executed read-only SQLite Dynamic Oracle (sql.sqlite_query)."""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Mapping, Sequence
from fractions import Fraction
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
    ReadOnlySnapshotSession,
    SqlReadOnlyViolationError,
    validate_readonly_select_sql,
)

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_VALID_COMPARISONS: frozenset[str] = frozenset({"exact_ordered", "unordered"})
_VALID_NAMED_PARAM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _reject_bool_numeric(value: Any, field_name: str) -> Any:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer, not bool.")
    return value


class SqliteQueryOracleSpec(BaseModel):
    """Strict spec schema for sql.sqlite_query Dynamic Oracle."""

    model_config = _STRICT_CONFIG

    sql: str
    db_path: str | None = None
    column_match: Literal["positional", "by_name"] = "positional"
    tool_name: str = "run_sql"
    timeout_ms: int = Field(default=DEFAULT_TIMEOUT_MS, ge=1, le=60_000)
    max_rows: int = Field(default=DEFAULT_MAX_ROWS, ge=1, le=100_000)

    @field_validator("timeout_ms", "max_rows", mode="before")
    @classmethod
    def _check_int_not_bool(cls, value: Any, info: Any) -> Any:
        return _reject_bool_numeric(value, str(info.field_name))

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
        for param_node in ast_root.find_all(exp.Parameter):
            raise ValueError(
                "Oracle SQL must use named ':param' bind placeholders, "
                f"not {param_node.sql('sqlite')!r}."
            )
        for placeholder in ast_root.find_all(exp.Placeholder):
            if placeholder.this is None or not _VALID_NAMED_PARAM_RE.match(placeholder.name):
                raise ValueError(
                    "Oracle SQL must use named ':param' bind placeholders, "
                    f"not positional or unnamed {placeholder.sql('sqlite')!r}."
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
    names = {
        p.name
        for p in ast_root.find_all(exp.Placeholder)
        if p.this is not None and _VALID_NAMED_PARAM_RE.match(p.name)
    }
    return tuple(sorted(names))


def _values_equal(left: Any, right: Any, *, tolerance: float) -> bool:
    """Compare two SQL cell values with exact 64-bit int precision and finite float tolerance."""
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) and not math.isfinite(left):
            return False
        if isinstance(right, float) and not math.isfinite(right):
            return False
        return abs(Fraction(left) - Fraction(right)) <= Fraction(tolerance)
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


def _has_perfect_bipartite_matching(
    adj: Sequence[Sequence[int]],
    n: int,
) -> tuple[bool, int | None]:
    """Kuhn's augmenting-path bipartite matching for order-independent unordered row comparison."""
    match_right: list[int] = [-1] * n

    def _augment(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_right[v] == -1 or _augment(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    for u in range(n):
        visited = [False] * n
        if not _augment(u, visited):
            return False, u
    return True, None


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

    # Order-independent exact bipartite matching (Kuhn's augmenting-path algorithm)
    n = len(cand_rows)
    adj: list[list[int]] = [
        [j for j in range(n) if _rows_equal(cand_rows[i], oracle_rows[j], tolerance=tolerance)]
        for i in range(n)
    ]
    matched_all, unmatched_idx = _has_perfect_bipartite_matching(adj, n)
    if not matched_all:
        bad_idx = unmatched_idx if unmatched_idx is not None else 0
        return (
            False,
            f"Candidate row #{bad_idx} {list(cand_rows[bad_idx])!r} could not be bijectively "
            "matched to any oracle row (unordered).",
        )
    return True, f"Matched {n} row(s) (unordered, tolerance={tolerance})."


class SqliteQueryOracleRunner:
    """Dynamic Oracle re-executing candidate SQL and oracle SQL inside one read-only snapshot."""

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

        if (
            isinstance(tolerance, bool)
            or not isinstance(tolerance, (int, float))  # pyright: ignore[reportUnnecessaryIsInstance]
            or not math.isfinite(float(tolerance))
            or float(tolerance) < 0.0
        ):
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=(f"Invalid tolerance {tolerance!r}; must be a finite non-negative number."),
            )
        eff_tolerance = float(tolerance)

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

        req_params = _extract_named_sql_params(validated.sql)
        bind_params: dict[str, Any] = {}
        for pname in req_params:
            if pname not in record.params or record.params[pname] is None:
                raise MissingSweepParamError(
                    f"Missing required Sweep Profile parameter {pname!r} for sql.sqlite_query "
                    f"Dynamic Oracle in eval_id {record.eval_id!r}."
                )
            bind_params[pname] = record.params[pname]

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

        # Re-execute candidate SQL and oracle SQL inside one shared pinned read-only snapshot.
        try:
            with ReadOnlySnapshotSession(
                db_path,
                timeout_ms=validated.timeout_ms,
                max_rows=validated.max_rows,
            ) as snapshot:
                cand_env = snapshot.execute(last_ok.sql)
                oracle_env = snapshot.execute(validated.sql, params=bind_params)
        except (FileNotFoundError, OSError, sqlite3.Error) as exc:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.ERROR,
                message=f"Failed to open shared read-only SQLite snapshot: {exc}",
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
            tolerance=eff_tolerance,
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
