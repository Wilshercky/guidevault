"""Re-executed read-only SQLite Dynamic Oracle (sql.sqlite_query)."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlglot import exp

from guidevault.errors import MissingSweepParamError
from guidevault.models import CaseRunRecord, CheckResult, CheckVerdict
from guidevault.packs.text2sql.invariants import (
    describe_unsuccessful_sql_call,
    format_sql_call_context,
    get_final_sql_call_with_total,
)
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
    column_match: Literal["positional", "by_name", "exact"] = "positional"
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
        for node in ast_root.walk():
            if isinstance(node, exp.Identifier) and not node.quoted:
                raw_ident = str(node.this)
                if raw_ident.startswith(("$", "@", "?")):
                    raise ValueError(
                        "Oracle SQL must use named ':param' bind placeholders, "
                        f"not unquoted SQLite bind form {raw_ident!r}."
                    )
            elif isinstance(node, exp.Var):
                raw_var = str(node.this)
                if raw_var.startswith(("$", "@", "?")):
                    raise ValueError(
                        "Oracle SQL must use named ':param' bind placeholders, "
                        f"not SQLite bind form {raw_var!r}."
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
    column_match: Literal["positional", "by_name", "exact"],
) -> tuple[list[tuple[Any, ...]] | None, str | None]:
    if len(cand_cols) != len(oracle_cols):
        return (
            None,
            f"Column count mismatch: candidate has {len(cand_cols)} ({list(cand_cols)}), "
            f"oracle has {len(oracle_cols)} ({list(oracle_cols)}).",
        )

    if column_match == "positional":
        return [tuple(r) for r in cand_rows], None

    if column_match == "exact":
        if list(cand_cols) != list(oracle_cols):
            return (
                None,
                f"Column header mismatch (exact): candidate={list(cand_cols)}, "
                f"expected={list(oracle_cols)}.",
            )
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


def _row_non_numeric_signature(row: Sequence[Any]) -> tuple[tuple[Any, ...], bool]:
    """Return exact hashable signature for non-numeric cells plus has_numeric flag."""
    sig_parts: list[Any] = []
    has_numeric = False
    for val in row:
        if val is None:
            sig_parts.append(("null",))
        elif isinstance(val, bool):
            sig_parts.append(("bool", val))
        elif isinstance(val, (int, float)):
            has_numeric = True
            sig_parts.append(("num",))
        elif isinstance(val, (str, bytes)):
            sig_parts.append((type(val).__name__, val))
        else:
            sig_parts.append(("other", type(val).__qualname__, repr(val)))
    return tuple(sig_parts), has_numeric


def _canonical_exact_row_key(row: Sequence[Any]) -> tuple[Any, ...] | None:
    """Convert a row into an exact hashable key (using Fraction for finite numbers).

    Returns None if any numeric cell is non-finite (NaN/Inf), which can never match.
    """
    parts: list[Any] = []
    for val in row:
        if val is None:
            parts.append(("null",))
        elif isinstance(val, bool):
            parts.append(("bool", val))
        elif isinstance(val, (int, float)):
            if isinstance(val, float) and not math.isfinite(val):
                return None
            parts.append(("num", Fraction(val)))
        elif isinstance(val, (str, bytes)):
            parts.append((type(val).__name__, val))
        else:
            parts.append(("other", type(val).__qualname__, repr(val)))
    return tuple(parts)


def _dinic_max_flow_iterative(
    num_nodes: int,
    source: int,
    sink: int,
    adj: list[list[list[int]]],
) -> int:
    """Zero-recursion iterative Dinic max-flow (BFS level graph + explicit stack DFS)."""
    total_flow = 0
    while True:
        level = [-1] * num_nodes
        level[source] = 0
        queue: deque[int] = deque([source])
        while queue:
            u = queue.popleft()
            next_lvl = level[u] + 1
            for to, cap, _ in adj[u]:
                if cap > 0 and level[to] == -1:
                    level[to] = next_lvl
                    if to == sink:
                        break
                    queue.append(to)
        if level[sink] == -1:
            break

        it = [0] * num_nodes
        path_nodes: list[int] = [source]
        path_edges: list[int] = []

        while path_nodes:
            u = path_nodes[-1]
            if u == sink:
                pushed = min(adj[path_nodes[k]][path_edges[k]][1] for k in range(len(path_edges)))
                sat_idx: int | None = None
                for k, e_idx in enumerate(path_edges):
                    frm = path_nodes[k]
                    edge = adj[frm][e_idx]
                    edge[1] -= pushed
                    adj[edge[0]][edge[2]][1] += pushed
                    if edge[1] == 0 and sat_idx is None:
                        sat_idx = k
                total_flow += pushed
                if sat_idx is not None:
                    del path_nodes[sat_idx + 1 :]
                    del path_edges[sat_idx:]
                    it[path_nodes[-1]] += 1
                else:
                    path_nodes = [source]
                    path_edges = []
                continue

            u_edges = adj[u]
            advanced = False
            while it[u] < len(u_edges):
                e_idx = it[u]
                to, cap, _ = u_edges[e_idx]
                if cap > 0 and level[to] == level[u] + 1:
                    path_nodes.append(to)
                    path_edges.append(e_idx)
                    advanced = True
                    break
                it[u] += 1

            if not advanced:
                level[u] = -1
                path_nodes.pop()
                if path_edges:
                    path_edges.pop()
                    it[path_nodes[-1]] += 1

    return total_flow


def _match_numeric_partition_iterative(
    cand_rows: Sequence[Sequence[Any]],
    oracle_rows: Sequence[Sequence[Any]],
    *,
    tolerance: float,
) -> bool:
    """Exact order-independent, zero-recursion matching for a numeric partition.

    Compresses identical canonical row values into capacitated flow nodes so 1,000 duplicate
    rows solve in O(1) while preserving mathematically optimal global matching under tolerance
    (never greedily pre-cancelling exact numeric matches when tolerance > 0).
    """
    n = len(cand_rows)
    cand_groups: dict[tuple[Any, ...], tuple[Sequence[Any], int]] = {}
    for row in cand_rows:
        key = _canonical_exact_row_key(row)
        if key is None:
            return False
        prev = cand_groups.get(key)
        cand_groups[key] = (row, 1) if prev is None else (prev[0], prev[1] + 1)

    oracle_groups: dict[tuple[Any, ...], tuple[Sequence[Any], int]] = {}
    for row in oracle_rows:
        key = _canonical_exact_row_key(row)
        if key is None:
            return False
        prev = oracle_groups.get(key)
        oracle_groups[key] = (row, 1) if prev is None else (prev[0], prev[1] + 1)

    if tolerance == 0.0:
        return Counter({k: v[1] for k, v in cand_groups.items()}) == Counter(
            {k: v[1] for k, v in oracle_groups.items()}
        )

    left_items = list(cand_groups.values())
    right_items = list(oracle_groups.values())
    l_count = len(left_items)
    r_count = len(right_items)
    source = 0
    left_offset = 1
    right_offset = 1 + l_count
    sink = right_offset + r_count
    num_nodes = sink + 1

    adj: list[list[list[int]]] = [[] for _ in range(num_nodes)]

    def _add_edge(u: int, v: int, cap: int) -> None:
        adj[u].append([v, cap, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    for i, (_row, cnt) in enumerate(left_items):
        _add_edge(source, left_offset + i, cnt)

    for j, (_row, cnt) in enumerate(right_items):
        _add_edge(right_offset + j, sink, cnt)

    for i, (l_row, l_cap) in enumerate(left_items):
        u = left_offset + i
        for j, (r_row, r_cap) in enumerate(right_items):
            if _rows_equal(l_row, r_row, tolerance=tolerance):
                _add_edge(u, right_offset + j, min(l_cap, r_cap))

    return _dinic_max_flow_iterative(num_nodes, source, sink, adj) == n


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

    # Unordered: partition by exact non-numeric signature, use Counter for non-numeric
    # partitions and zero-recursion iterative max-flow matching for numeric partitions.
    cand_parts: dict[tuple[Any, ...], list[Sequence[Any]]] = defaultdict(list)
    oracle_parts: dict[tuple[Any, ...], list[Sequence[Any]]] = defaultdict(list)
    part_has_numeric: dict[tuple[Any, ...], bool] = {}

    for row in cand_rows:
        sig, has_num = _row_non_numeric_signature(row)
        cand_parts[sig].append(row)
        part_has_numeric[sig] = has_num

    for row in oracle_rows:
        sig, has_num = _row_non_numeric_signature(row)
        oracle_parts[sig].append(row)
        part_has_numeric[sig] = part_has_numeric.get(sig, False) or has_num

    if set(cand_parts.keys()) != set(oracle_parts.keys()):
        return (
            False,
            "Unordered row set mismatch: non-numeric row signatures differ between "
            "candidate and oracle.",
        )

    for sig, c_bucket in cand_parts.items():
        o_bucket = oracle_parts[sig]
        if len(c_bucket) != len(o_bucket):
            return (
                False,
                f"Unordered partition count mismatch: candidate has {len(c_bucket)} row(s), "
                f"oracle has {len(o_bucket)} row(s).",
            )
        if not part_has_numeric[sig]:
            # Zero numeric cells: verify exact multiset equality via Counter (O(N), zero recursion)
            c_exact = Counter(_canonical_exact_row_key(r) for r in c_bucket)
            o_exact = Counter(_canonical_exact_row_key(r) for r in o_bucket)
            if c_exact != o_exact:
                return False, "Unordered non-numeric row multiset mismatch."
            continue

        if not _match_numeric_partition_iterative(c_bucket, o_bucket, tolerance=tolerance):
            return (
                False,
                "Unordered numeric partition could not be bijectively matched "
                f"within tolerance={tolerance}.",
            )

    return True, f"Matched {len(oracle_rows)} row(s) (unordered, tolerance={tolerance})."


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

        last_ok, total_calls = get_final_sql_call_with_total(record, tool_name=validated.tool_name)
        if last_ok is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No successful {validated.tool_name!r} call found to re-execute.",
            )
        prefix = format_sql_call_context(last_ok, total_calls, tool_name=validated.tool_name)
        if not last_ok.is_ok or last_ok.sql is None or not last_ok.sql.strip():
            reason = describe_unsuccessful_sql_call(last_ok, tool_name=validated.tool_name)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="dynamic_oracle",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"{prefix}{reason}",
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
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
                    f"{prefix}Candidate SQL re-execution failed ({cand_env['status']}): "
                    f"{cand_env['error']}"
                ),
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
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
                    f"{prefix}SQL result truncated at max_rows cap; "
                    "cannot certify exact oracle equivalence."
                ),
                details={"evaluated_call": last_ok.index + 1, "total_sql_calls": total_calls},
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
                message=f"{prefix}{col_err or 'Column alignment failed.'}",
                details={
                    "column_match": validated.column_match,
                    "candidate_columns": cand_cols,
                    "expected_columns": oracle_cols,
                    "evaluated_call": last_ok.index + 1,
                    "total_sql_calls": total_calls,
                },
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
            message=msg if matched else f"{prefix}{msg}",
            details={
                "column_match": validated.column_match,
                "comparison": comparison,
                "candidate_columns": cand_cols,
                "expected_columns": oracle_cols,
                "candidate_row_count": len(cand_rows),
                "oracle_row_count": len(oracle_rows),
                "evaluated_call": last_ok.index + 1,
                "total_sql_calls": total_calls,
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
