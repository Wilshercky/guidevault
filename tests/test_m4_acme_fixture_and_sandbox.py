"""M4 TDD tests for deterministic acme_commerce.sqlite builder and 4-layer read-only sandbox."""

from __future__ import annotations

import hashlib
import importlib.util
import sqlite3
from pathlib import Path

import pytest

if importlib.util.find_spec("sqlglot") is None:
    pytest.skip("requires optional extra guidevault[text2sql] (sqlglot)", allow_module_level=True)

from guidevault.packs.text2sql.fixture import (
    EMEA_ACTIVE_CUSTOMER_NAMES,
    build_acme_commerce_db,
)
from guidevault.packs.text2sql.sandbox import (
    SqlExecutionEnvelope,
    SqlReadOnlyViolationError,
    describe_acme_schema,
    execute_readonly_sql,
    open_readonly_sqlite_connection,
    validate_readonly_select_sql,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_acme_commerce_db_schema_accounts_and_determinism(tmp_path: Path) -> None:
    db_a = build_acme_commerce_db(tmp_path / "acme_a.sqlite", seed=42)
    db_b = build_acme_commerce_db(tmp_path / "acme_b.sqlite", seed=42)
    db_perturbed = build_acme_commerce_db(tmp_path / "acme_perturbed.sqlite", seed=99)

    assert db_a.is_file()
    assert db_b.is_file()
    assert db_perturbed.is_file()

    # Exact 4-table DDL
    conn = sqlite3.connect(db_a)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == {"customers", "products", "orders", "order_items"}

        # 21 clean-room accounts: 6 active per region + 3 internal test (1 per region)
        customers = conn.execute(
            "SELECT customer_id, customer_name, region, is_internal_test "
            "FROM customers ORDER BY customer_id"
        ).fetchall()
        assert len(customers) == 21
        active = [row for row in customers if row[3] == 0]
        internal = [row for row in customers if row[3] == 1]
        assert len(active) == 18
        assert len(internal) == 3
        assert {row[2] for row in internal} == {"NA", "EMEA", "APAC"}
        for region in ("NA", "EMEA", "APAC"):
            assert len([row for row in active if row[2] == region]) == 6

        emea_names = {row[1] for row in active if row[2] == "EMEA"}
        assert emea_names == {
            "Boreal Logistics",
            "Nordic Spindle Co.",
            "Alder Creek Supply",
            "Kestrel Industrial",
            "Harborline Goods",
            "Cedar Ridge Freight",
        }
        assert set(EMEA_ACTIVE_CUSTOMER_NAMES) == emea_names

        # Status & category enums
        statuses = {row[0] for row in conn.execute("SELECT DISTINCT status FROM orders").fetchall()}
        assert statuses == {"completed", "cancelled", "returned", "pending"}

        categories = {
            row[0] for row in conn.execute("SELECT DISTINCT category FROM products").fetchall()
        }
        assert categories == {"hardware", "spares", "services"}

        # recognized_date NULL for pending/cancelled, non-NULL for completed/returned
        bad_null_rec = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE status IN ('pending', 'cancelled') "
            "AND recognized_date IS NOT NULL"
        ).fetchone()[0]
        assert bad_null_rec == 0

        missing_rec = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE status IN ('completed', 'returned') "
            "AND recognized_date IS NULL"
        ).fetchone()[0]
        assert missing_rec == 0

        # Quarter-boundary crossing orders exist (order_date and recognized_date in diff quarters)
        cross_q = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE recognized_date IS NOT NULL "
            "AND substr(order_date, 1, 7) != substr(recognized_date, 1, 7)"
        ).fetchone()[0]
        assert cross_q >= 6

        # Multi-item orders (2-4 items) exist to trigger join fanout bugs
        multi_item = conn.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT order_id, COUNT(*) AS cnt FROM order_items GROUP BY order_id HAVING cnt >= 2"
            ")"
        ).fetchone()[0]
        assert multi_item >= 20

        # Integer-cent precision: every REAL monetary value matches round(val, 2) within 1e-9
        money_rows = conn.execute(
            "SELECT gross_amount, discount_amount, refund_amount, shipping_fee FROM orders"
        ).fetchall()
        for gross, disc, refund, ship in money_rows:
            for val in (gross, disc, refund, ship):
                assert abs(val - round(val, 2)) < 1e-9

        # Same seed yields identical table contents; perturbed seed yields different revenue
        rows_a = conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
    finally:
        conn.close()

    conn_b = sqlite3.connect(db_b)
    conn_p = sqlite3.connect(db_perturbed)
    try:
        rows_b = conn_b.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        rows_p = conn_p.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        assert rows_a == rows_b
        assert rows_a != rows_p
    finally:
        conn_b.close()
        conn_p.close()


def test_sandbox_layer1_ast_gate_rejects_writes_ddl_pragmas_and_multi_statements() -> None:
    # Valid read-only SELECT and CTE pass Layer 1
    assert validate_readonly_select_sql("SELECT 1") is not None
    assert (
        validate_readonly_select_sql(
            "WITH x AS (SELECT order_id FROM orders) SELECT * FROM x LIMIT 5"
        )
        is not None
    )

    forbidden_queries = [
        "",
        "   -- just a comment",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "UPDATE orders SET status = 'cancelled'",
        "INSERT INTO customers VALUES (99, 'X', 'NA', 'smb', 0, '2026-01-01')",
        "ALTER TABLE orders ADD COLUMN hack TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA query_only = OFF",
        "ATTACH DATABASE ':memory:' AS aux",
        "SELECT 1; DROP TABLE orders",
        "SELECT 1; SELECT 2",
        "WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d",
    ]
    for bad_sql in forbidden_queries:
        with pytest.raises(SqlReadOnlyViolationError):
            validate_readonly_select_sql(bad_sql)


def test_sandbox_4_layers_readonly_authorizer_timeout_rowcap_and_untouched_db(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    digest_before = _sha256_file(db_path)

    # Normal SELECT returns canonical envelope
    env = execute_readonly_sql(
        db_path,
        "SELECT customer_id, customer_name FROM customers WHERE region = :region "
        "AND is_internal_test = 0 ORDER BY customer_id ASC LIMIT :top_n",
        params={"region": "EMEA", "top_n": 3},
    )
    validated = SqlExecutionEnvelope.model_validate(env)
    assert validated.status == "ok"
    assert validated.columns == ("customer_id", "customer_name")
    assert validated.row_count == 3
    assert len(validated.rows) == 3
    assert validated.truncated is False
    assert validated.error is None

    # Denied non-SELECT SQL leaves DB untouched
    denied_env = execute_readonly_sql(db_path, "DELETE FROM orders")
    assert denied_env["status"] == "denied"
    assert denied_env["rows"] == []
    assert denied_env["row_count"] == 0
    assert denied_env["error"] is not None

    # Layer 2 + Layer 3 direct verification (even bypassing Layer 1)
    conn = open_readonly_sqlite_connection(db_path, timeout_ms=1000)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("PRAGMA table_info(orders)").fetchall()
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM orders")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("ATTACH DATABASE ':memory:' AS aux")
    finally:
        conn.close()

    # Layer 4: max_rows truncation
    trunc_env = execute_readonly_sql(
        db_path,
        "SELECT order_id FROM orders ORDER BY order_id ASC",
        max_rows=5,
    )
    assert trunc_env["status"] == "ok"
    assert trunc_env["row_count"] == 5
    assert len(trunc_env["rows"]) == 5
    assert trunc_env["truncated"] is True

    # Layer 4: progress handler timeout on Cartesian explosion
    heavy_sql = (
        "SELECT COUNT(*) FROM orders a CROSS JOIN orders b CROSS JOIN orders c CROSS JOIN orders d"
    )
    timeout_env = execute_readonly_sql(db_path, heavy_sql, timeout_ms=5)
    assert timeout_env["status"] == "error"
    assert timeout_env["error"] is not None

    # describe_acme_schema returns all 4 tables read-only
    schema_info = describe_acme_schema(db_path)
    assert set(schema_info["tables"].keys()) == {"customers", "products", "orders", "order_items"}

    # SQLite file bytes are completely untouched
    assert _sha256_file(db_path) == digest_before
