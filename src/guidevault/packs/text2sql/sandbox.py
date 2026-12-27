"""4-layer read-only SQLite sandbox and canonical run_sql execution envelope."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from types import TracebackType
from typing import Any, Literal
from urllib.parse import quote

import sqlglot
from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp
from sqlglot.errors import SqlglotError

DEFAULT_TIMEOUT_MS = 1000
DEFAULT_MAX_ROWS = 1000
_PROGRESS_STEP_OPS = 500

_ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)

_FORBIDDEN_AST_TYPES: tuple[type[exp.Expr], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Create,
    exp.Alter,
    exp.Merge,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Command,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Into,
    exp.Copy,
    exp.LoadData,
    exp.Analyze,
    exp.Grant,
    exp.Revoke,
    exp.Set,
    exp.Use,
    exp.Cache,
    exp.Kill,
    exp.TruncateTable,
)


class SqlReadOnlyViolationError(ValueError):
    """Raised when SQL violates the Layer 1 single-SELECT read-only AST gate."""


class SqlExecutionEnvelope(BaseModel):
    """Canonical run_sql response envelope shared by tools, traces, and invariants."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok", "error", "denied"]
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    error: str | None = None

    def to_tool_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible tool response dictionary."""
        return {
            "status": self.status,
            "columns": list(self.columns),
            "rows": [list(row) for row in self.rows],
            "row_count": self.row_count,
            "truncated": self.truncated,
            "error": self.error,
        }


def validate_readonly_select_sql(sql: str) -> exp.Expr:
    """Layer 1: enforce a single read-only SQLite SELECT statement via sqlglot AST."""
    if not sql.strip():
        raise SqlReadOnlyViolationError("SQL query must be a non-empty string.")

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except SqlglotError as exc:
        raise SqlReadOnlyViolationError(f"SQL parse error: {exc}") from exc

    non_empty = [stmt for stmt in statements if stmt is not None]
    if len(statements) != 1 or len(non_empty) != 1:
        raise SqlReadOnlyViolationError(
            f"Expected exactly 1 SQL statement, found {len(non_empty)}."
        )

    root = non_empty[0]
    if not isinstance(root, (exp.Select, exp.SetOperation)):
        raise SqlReadOnlyViolationError(
            f"Only read-only SELECT statements are permitted (got {type(root).__name__})."
        )

    for node in root.walk():
        if isinstance(node, _FORBIDDEN_AST_TYPES):
            raise SqlReadOnlyViolationError(
                f"Forbidden non-read-only SQL AST node detected: {type(node).__name__}."
            )
        if isinstance(node, exp.Select) and node.args.get("into") is not None:
            raise SqlReadOnlyViolationError("SELECT ... INTO statements are forbidden.")
        if isinstance(node, exp.Anonymous) and node.name.lower() == "load_extension":
            raise SqlReadOnlyViolationError("load_extension() calls are forbidden.")

    return root


def open_readonly_sqlite_connection(
    db_path: Path | str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> sqlite3.Connection:
    """Open a SQLite connection hardened by Layers 2, 3, and 4.

    - Layer 2: URI `mode=ro` + `PRAGMA query_only = ON`.
    - Layer 3: `set_authorizer` allowing ONLY `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`.
    - Layer 4: `set_progress_handler` enforcing `timeout_ms`.
    """
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database file does not exist: {resolved}")

    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    try:
        # Layer 2: query_only pragma before authorizer locks down PRAGMA statements
        conn.execute("PRAGMA query_only = ON")

        # Layer 3: strict 3-action authorizer allowlist
        def _authorizer(
            action: int,
            arg1: str | None,
            arg2: str | None,
            dbname: str | None,
            source: str | None,
        ) -> int:
            del arg1, dbname, source
            if action not in _ALLOWED_AUTHORIZER_ACTIONS:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(_authorizer)

        # Layer 4: VM progress handler enforcing bounded wall-clock execution
        if timeout_ms > 0:
            deadline = time.monotonic() + (timeout_ms / 1000.0)

            def _progress() -> int:
                return 1 if time.monotonic() >= deadline else 0

            conn.set_progress_handler(_progress, _PROGRESS_STEP_OPS)
    except BaseException:
        conn.close()
        raise

    return conn


def execute_readonly_sql(
    db_path: Path | str,
    sql: str,
    *,
    params: Mapping[str, Any] | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Execute SQL inside the 4-layer read-only SQLite sandbox and return canonical envelope."""
    # Layer 1: sqlglot single-SELECT AST gate
    try:
        validate_readonly_select_sql(sql)
    except SqlReadOnlyViolationError as exc:
        return SqlExecutionEnvelope(
            status="denied",
            columns=(),
            rows=(),
            row_count=0,
            truncated=False,
            error=str(exc),
        ).to_tool_dict()

    if max_rows < 1:
        return SqlExecutionEnvelope(
            status="error",
            columns=(),
            rows=(),
            row_count=0,
            truncated=False,
            error="max_rows must be >= 1.",
        ).to_tool_dict()

    try:
        conn = open_readonly_sqlite_connection(db_path, timeout_ms=timeout_ms)
    except (FileNotFoundError, OSError, sqlite3.Error) as exc:
        return SqlExecutionEnvelope(
            status="error",
            columns=(),
            rows=(),
            row_count=0,
            truncated=False,
            error=f"Failed to open read-only SQLite database: {exc}",
        ).to_tool_dict()

    try:
        cursor = conn.execute(sql, dict(params)) if params is not None else conn.execute(sql)
        columns = tuple(str(col[0]) for col in (cursor.description or ()))
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = tuple(tuple(row) for row in fetched[:max_rows])
        return SqlExecutionEnvelope(
            status="ok",
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            error=None,
        ).to_tool_dict()
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        lowered = msg.lower()
        if "interrupted" in lowered:
            return SqlExecutionEnvelope(
                status="error",
                error=f"SQL query exceeded timeout_ms={timeout_ms}ms: {msg}",
            ).to_tool_dict()
        if "not authorized" in lowered or "readonly" in lowered:
            return SqlExecutionEnvelope(
                status="denied",
                error=f"SQLite read-only sandbox denied operation: {msg}",
            ).to_tool_dict()
        return SqlExecutionEnvelope(
            status="error",
            error=f"SQLite execution error: {msg}",
        ).to_tool_dict()
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        status: Literal["denied", "error"] = (
            "denied" if "not authorized" in msg.lower() or "readonly" in msg.lower() else "error"
        )
        return SqlExecutionEnvelope(status=status, error=msg).to_tool_dict()
    finally:
        conn.close()


def describe_acme_schema(db_path: Path | str) -> dict[str, Any]:
    """Return read-only table and column metadata for a SQLite database without mutating it."""
    resolved = Path(db_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database file does not exist: {resolved}")

    uri = f"file:{quote(str(resolved))}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    try:
        conn.execute("PRAGMA query_only = ON")
        table_names = [
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name ASC"
            ).fetchall()
        ]
        tables: dict[str, list[dict[str, Any]]] = {}
        for tname in table_names:
            quoted_tname = tname.replace('"', '""')
            col_rows = conn.execute(f'PRAGMA table_info("{quoted_tname}")').fetchall()
            tables[tname] = [
                {
                    "name": str(col[1]),
                    "type": str(col[2]),
                    "notnull": bool(col[3]),
                    "primary_key": bool(col[5]),
                }
                for col in col_rows
            ]
        return {
            "status": "ok",
            "tables": tables,
            "notes": (
                "Monetary columns use 2-decimal REAL values; pending/cancelled orders have "
                "recognized_date IS NULL; filter active accounts with is_internal_test = 0."
            ),
        }
    finally:
        conn.close()


class ReadOnlySnapshotSession:
    """Single pinned read-only SQLite snapshot for executing multiple sandboxed queries.

    Opens one `mode=ro` connection with `PRAGMA query_only = ON`, pins a read transaction
    before locking down `set_authorizer` to `{SQLITE_SELECT, SQLITE_READ, SQLITE_FUNCTION}`,
    and resets the per-statement `set_progress_handler` deadline on every `execute()` call.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_rows: int = DEFAULT_MAX_ROWS,
    ) -> None:
        self._db_path = Path(db_path).resolve()
        self._timeout_ms = timeout_ms
        self._max_rows = max_rows
        self._conn: sqlite3.Connection | None = None

    def __enter__(self) -> ReadOnlySnapshotSession:
        if not self._db_path.is_file():
            raise FileNotFoundError(f"SQLite database file does not exist: {self._db_path}")

        uri = f"file:{quote(str(self._db_path))}?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.execute("PRAGMA query_only = ON")
            # Begin and pin read snapshot before installing strict 3-action authorizer.
            conn.execute("BEGIN")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()

            def _authorizer(
                action: int,
                arg1: str | None,
                arg2: str | None,
                dbname: str | None,
                source: str | None,
            ) -> int:
                del arg1, dbname, source
                if action not in _ALLOWED_AUTHORIZER_ACTIONS:
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() == "load_extension":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            conn.set_authorizer(_authorizer)
        except BaseException:
            conn.close()
            raise

        self._conn = conn
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
                conn.set_authorizer(None)
                if conn.in_transaction:
                    with suppress(sqlite3.Error):
                        conn.execute("ROLLBACK")
            finally:
                conn.close()

    def execute(
        self,
        sql: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout_ms: int | None = None,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        """Execute one Layer-1-gated read-only SELECT inside the pinned snapshot."""
        if self._conn is None:
            raise RuntimeError("ReadOnlySnapshotSession is not open.")

        eff_timeout = self._timeout_ms if timeout_ms is None else timeout_ms
        eff_max_rows = self._max_rows if max_rows is None else max_rows

        try:
            validate_readonly_select_sql(sql)
        except SqlReadOnlyViolationError as exc:
            return SqlExecutionEnvelope(
                status="denied",
                columns=(),
                rows=(),
                row_count=0,
                truncated=False,
                error=str(exc),
            ).to_tool_dict()

        if eff_max_rows < 1:
            return SqlExecutionEnvelope(
                status="error",
                columns=(),
                rows=(),
                row_count=0,
                truncated=False,
                error="max_rows must be >= 1.",
            ).to_tool_dict()

        if eff_timeout > 0:
            deadline = time.monotonic() + (eff_timeout / 1000.0)

            def _progress() -> int:
                return 1 if time.monotonic() >= deadline else 0

            self._conn.set_progress_handler(_progress, _PROGRESS_STEP_OPS)
        else:
            self._conn.set_progress_handler(None, 0)

        try:
            cursor = (
                self._conn.execute(sql, dict(params))
                if params is not None
                else self._conn.execute(sql)
            )
            columns = tuple(str(col[0]) for col in (cursor.description or ()))
            fetched = cursor.fetchmany(eff_max_rows + 1)
            truncated = len(fetched) > eff_max_rows
            rows = tuple(tuple(row) for row in fetched[:eff_max_rows])
            return SqlExecutionEnvelope(
                status="ok",
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                error=None,
            ).to_tool_dict()
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            lowered = msg.lower()
            if "interrupted" in lowered:
                return SqlExecutionEnvelope(
                    status="error",
                    error=f"SQL query exceeded timeout_ms={eff_timeout}ms: {msg}",
                ).to_tool_dict()
            if "not authorized" in lowered or "readonly" in lowered:
                return SqlExecutionEnvelope(
                    status="denied",
                    error=f"SQLite read-only sandbox denied operation: {msg}",
                ).to_tool_dict()
            return SqlExecutionEnvelope(
                status="error",
                error=f"SQLite execution error: {msg}",
            ).to_tool_dict()
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            status: Literal["denied", "error"] = (
                "denied"
                if "not authorized" in msg.lower() or "readonly" in msg.lower()
                else "error"
            )
            return SqlExecutionEnvelope(status=status, error=msg).to_tool_dict()
        finally:
            self._conn.set_progress_handler(None, 0)


__all__ = [
    "DEFAULT_MAX_ROWS",
    "DEFAULT_TIMEOUT_MS",
    "ReadOnlySnapshotSession",
    "SqlExecutionEnvelope",
    "SqlReadOnlyViolationError",
    "describe_acme_schema",
    "execute_readonly_sql",
    "open_readonly_sqlite_connection",
    "validate_readonly_select_sql",
]
