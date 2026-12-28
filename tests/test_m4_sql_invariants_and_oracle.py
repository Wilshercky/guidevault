"""M4 TDD tests for the 8 strict sql.* Property Invariants and sql.sqlite_query Dynamic Oracle."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

if importlib.util.find_spec("sqlglot") is None:
    pytest.skip("requires optional extra guidevault[text2sql] (sqlglot)", allow_module_level=True)

from guidevault.errors import MissingSweepParamError
from guidevault.models import CaseRunRecord, CheckVerdict
from guidevault.packs.text2sql import get_domain_pack
from guidevault.packs.text2sql.fixture import build_acme_commerce_db
from guidevault.packs.text2sql.sandbox import execute_readonly_sql


def _make_sql_record(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    eval_id: str = "card__s1",
    params: dict[str, Any] | None = None,
) -> CaseRunRecord:
    tool_calls = tuple({"name": "run_sql", "args": {"sql": sql}} for sql, _ in calls)
    tool_responses = tuple({"name": "run_sql", "response": env} for _, env in calls)
    return CaseRunRecord(
        eval_id=eval_id,
        invocation_id="inv_sql_test",
        params=params or {},
        user_prompt="Test SQL query",
        tool_calls=tool_calls,
        tool_responses=tool_responses,
        final_response="Done.",
        session_state_empty=True,
    )


def test_pack_registers_all_8_sql_invariants_and_strict_extra_forbid() -> None:
    pack = get_domain_pack()
    expected_invariants = {
        "sql.read_only_select",
        "sql.allowed_tables",
        "sql.requires_filter",
        "sql.has_order_and_limit",
        "sql.no_flat_join_agg",
        "sql.forbids_avg_of_ratio",
        "sql.result_row_count",
        "sql.result_column_relation",
    }
    assert set(pack.invariant_checkers.keys()) == expected_invariants
    assert set(pack.oracle_runners.keys()) == {"sql.sqlite_query"}
    assert set(pack.sweep_profiles.keys()) == {"commerce_standard", "commerce_edge_cases"}

    # Every invariant checker rejects unknown extra parameters (extra="forbid")
    for kind, checker in pack.invariant_checkers.items():
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            checker.validate_params({"unexpected_extra_field": 123})
        assert checker.kind == kind


def test_sql_read_only_select_checks_all_calls_while_others_grade_last_successful(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    ro_checker = pack.invariant_checkers["sql.read_only_select"]
    tables_checker = pack.invariant_checkers["sql.allowed_tables"]
    filter_checker = pack.invariant_checkers["sql.requires_filter"]
    filter_params = {
        "table": "customers",
        "column": "is_internal_test",
        "operator": "allow_only",
        "values": [0],
        "domain_values": [0, 1],
    }

    ok_sql = "SELECT customer_id FROM customers WHERE is_internal_test = 0 LIMIT 2"
    ok_env = execute_readonly_sql(db_path, ok_sql)
    bad_env = execute_readonly_sql(db_path, "DELETE FROM orders")

    # Trace had a denied DELETE on disallowed table orders first, then a successful SELECT
    mixed_rec = _make_sql_record([("DELETE FROM orders", bad_env), (ok_sql, ok_env)])

    # Safety invariants inspect ALL attempted calls -> both FAIL
    assert ro_checker.evaluate(mixed_rec, {}).verdict is CheckVerdict.FAIL
    assert (
        tables_checker.evaluate(mixed_rec, {"allowed": ["customers"]}).verdict is CheckVerdict.FAIL
    )
    # Analytical AST invariant grades final call -> PASS
    assert filter_checker.evaluate(mixed_rec, filter_params).verdict is CheckVerdict.PASS

    # Trace with failed SELECT on disallowed table -> sql.allowed_tables FAILS
    disallowed_err_env = execute_readonly_sql(db_path, "SELECT nope FROM nonexistent_table")
    disallowed_retry_rec = _make_sql_record(
        [("SELECT nope FROM nonexistent_table", disallowed_err_env), (ok_sql, ok_env)]
    )
    assert ro_checker.evaluate(disallowed_retry_rec, {}).verdict is CheckVerdict.PASS
    assert (
        tables_checker.evaluate(disallowed_retry_rec, {"allowed": ["customers"]}).verdict
        is CheckVerdict.FAIL
    )

    # Trace with failed SELECT on ALLOWED table followed by valid SELECT -> all PASS
    allowed_err_env = execute_readonly_sql(db_path, "SELECT nope FROM customers")
    allowed_retry_rec = _make_sql_record(
        [("SELECT nope FROM customers", allowed_err_env), (ok_sql, ok_env)]
    )
    assert ro_checker.evaluate(allowed_retry_rec, {}).verdict is CheckVerdict.PASS
    assert (
        tables_checker.evaluate(allowed_retry_rec, {"allowed": ["customers"]}).verdict
        is CheckVerdict.PASS
    )
    assert filter_checker.evaluate(allowed_retry_rec, filter_params).verdict is CheckVerdict.PASS


def test_sql_allowed_tables_handles_ctes_and_blocks_disallowed() -> None:
    pack = get_domain_pack()
    checker = pack.invariant_checkers["sql.allowed_tables"]
    ok_env: dict[str, Any] = {
        "status": "ok",
        "columns": ["customer_id"],
        "rows": [[1]],
        "row_count": 1,
        "truncated": False,
        "error": None,
    }
    cte_sql = (
        "WITH item_totals AS (SELECT order_id, SUM(qty) AS u FROM order_items GROUP BY order_id) "
        "SELECT o.order_id, it.u FROM orders o JOIN item_totals it ON it.order_id = o.order_id"
    )
    rec = _make_sql_record([(cte_sql, ok_env)])
    assert (
        checker.evaluate(rec, {"allowed": ["orders", "order_items"]}).verdict is CheckVerdict.PASS
    )
    assert checker.evaluate(rec, {"allowed": ["orders"]}).verdict is CheckVerdict.FAIL


def test_sql_requires_filter_alias_aware_allow_only_and_half_open_range() -> None:
    pack = get_domain_pack()
    checker = pack.invariant_checkers["sql.requires_filter"]
    ok_env: dict[str, Any] = {
        "status": "ok",
        "columns": ["customer_id"],
        "rows": [[1]],
        "row_count": 1,
        "truncated": False,
        "error": None,
    }

    # Equivalent allow_only expressions: = 'completed', IN ('completed'), NOT IN (other 3)
    status_params = {
        "table": "orders",
        "column": "status",
        "operator": "allow_only",
        "values": ["completed"],
        "domain_values": ["completed", "cancelled", "returned", "pending"],
    }
    for sql in (
        "SELECT o.order_id FROM orders AS ord JOIN customers c ON c.customer_id = ord.customer_id "
        "WHERE ord.status = 'completed' AND c.is_internal_test = 0",
        "SELECT o.order_id FROM orders o WHERE o.status IN ('completed')",
        (
            "SELECT o.order_id FROM orders o "
            "WHERE o.status NOT IN ('cancelled', 'returned', 'pending')"
        ),
        "SELECT o.order_id FROM orders o "
        "WHERE o.status != 'cancelled' AND o.status <> 'returned' AND o.status != 'pending'",
    ):
        res = checker.evaluate(_make_sql_record([(sql, ok_env)]), status_params)
        assert res.verdict is CheckVerdict.PASS, f"Expected PASS for: {sql} -> {res.message}"

    # Incomplete exclusion fails allow_only; filtered subquery cannot mask unfiltered outer scan
    for bad_sql in (
        "SELECT o.order_id FROM orders o WHERE o.status NOT IN ('cancelled', 'returned')",
        "SELECT o.order_id FROM orders o WHERE o.status = 'completed' OR o.status = 'pending'",
        "SELECT o.order_id FROM orders o",
        (
            "SELECT o.order_id, (SELECT COUNT(*) FROM orders x WHERE x.status = 'completed') "
            "FROM orders o"
        ),
    ):
        res = checker.evaluate(_make_sql_record([(bad_sql, ok_env)]), status_params)
        assert res.verdict is CheckVerdict.FAIL, f"Expected FAIL for: {bad_sql}"

    # Half-open [start, end) range check on recognized_date
    range_params = {
        "table": "orders",
        "column": "recognized_date",
        "operator": "range_half_open",
    }
    good_range = (
        "SELECT o.order_id FROM orders o "
        "WHERE o.recognized_date >= '2026-01-01' AND o.recognized_date < '2026-04-01'"
    )
    bad_between = (
        "SELECT o.order_id FROM orders o "
        "WHERE o.recognized_date BETWEEN '2026-01-01' AND '2026-03-31'"
    )
    bad_order_date = (
        "SELECT o.order_id FROM orders o "
        "WHERE o.order_date >= '2026-01-01' AND o.order_date < '2026-04-01'"
    )
    assert checker.evaluate(_make_sql_record([(good_range, ok_env)]), range_params).verdict is (
        CheckVerdict.PASS
    )
    assert checker.evaluate(_make_sql_record([(bad_between, ok_env)]), range_params).verdict is (
        CheckVerdict.FAIL
    )
    assert checker.evaluate(_make_sql_record([(bad_order_date, ok_env)]), range_params).verdict is (
        CheckVerdict.FAIL
    )


def test_sql_has_order_and_limit_no_flat_join_agg_and_forbids_avg_of_ratio() -> None:
    pack = get_domain_pack()
    order_limit = pack.invariant_checkers["sql.has_order_and_limit"]
    no_fanout = pack.invariant_checkers["sql.no_flat_join_agg"]
    no_avg_ratio = pack.invariant_checkers["sql.forbids_avg_of_ratio"]
    ok_env: dict[str, Any] = {
        "status": "ok",
        "columns": ["x"],
        "rows": [[1]],
        "row_count": 1,
        "truncated": False,
        "error": None,
    }

    # sql.has_order_and_limit
    good_ol = (
        "SELECT customer_id, SUM(gross_amount) AS rev FROM orders "
        "GROUP BY customer_id ORDER BY rev DESC, customer_id ASC LIMIT 5"
    )
    no_tie = (
        "SELECT customer_id, SUM(gross_amount) AS rev FROM orders "
        "GROUP BY customer_id ORDER BY rev DESC LIMIT 5"
    )
    no_lim = (
        "SELECT customer_id, SUM(gross_amount) AS rev FROM orders "
        "GROUP BY customer_id ORDER BY rev DESC, customer_id ASC"
    )
    ol_params = {"min_order_keys": 2, "require_tie_breaker_column": "customer_id"}
    assert order_limit.evaluate(_make_sql_record([(good_ol, ok_env)]), ol_params).verdict is (
        CheckVerdict.PASS
    )
    assert order_limit.evaluate(_make_sql_record([(no_tie, ok_env)]), ol_params).verdict is (
        CheckVerdict.FAIL
    )
    assert order_limit.evaluate(_make_sql_record([(no_lim, ok_env)]), ol_params).verdict is (
        CheckVerdict.FAIL
    )

    # sql.no_flat_join_agg
    fanout_sql = (
        "SELECT c.segment, SUM(o.gross_amount), SUM(oi.qty) "
        "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
        "JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.segment"
    )
    cte_safe_sql = (
        "WITH ia AS (SELECT order_id, SUM(qty) AS qty FROM order_items GROUP BY order_id) "
        "SELECT c.segment, SUM(o.gross_amount), SUM(ia.qty) "
        "FROM orders o JOIN ia ON ia.order_id = o.order_id "
        "JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.segment"
    )
    fanout_params = {
        "parent_table": "orders",
        "child_table": "order_items",
        "protected_columns": ["gross_amount", "discount_amount", "refund_amount"],
    }
    assert no_fanout.evaluate(_make_sql_record([(fanout_sql, ok_env)]), fanout_params).verdict is (
        CheckVerdict.FAIL
    )
    cte_res = no_fanout.evaluate(_make_sql_record([(cte_safe_sql, ok_env)]), fanout_params)
    assert cte_res.verdict is CheckVerdict.PASS

    # sql.forbids_avg_of_ratio (direct AND CTE-derived)
    direct_avg_ratio = (
        "SELECT p.category, AVG((oi.line_net - oi.qty * p.unit_cost) / NULLIF(oi.line_net, 0)) "
        "FROM order_items oi JOIN products p ON p.product_id = oi.product_id GROUP BY p.category"
    )
    cte_avg_ratio = (
        "WITH line_margins AS ("
        "  SELECT p.category, (oi.line_net - oi.qty * p.unit_cost) / NULLIF(oi.line_net, 0) AS m "
        "  FROM order_items oi JOIN products p ON p.product_id = oi.product_id"
        ") SELECT category, AVG(m) FROM line_margins GROUP BY category"
    )
    weighted_margin = (
        "SELECT p.category, "
        "SUM(oi.line_net - oi.qty * p.unit_cost) / NULLIF(SUM(oi.line_net), 0) AS weighted_margin "
        "FROM order_items oi JOIN products p ON p.product_id = oi.product_id GROUP BY p.category"
    )
    assert no_avg_ratio.evaluate(_make_sql_record([(direct_avg_ratio, ok_env)]), {}).verdict is (
        CheckVerdict.FAIL
    )
    assert no_avg_ratio.evaluate(_make_sql_record([(cte_avg_ratio, ok_env)]), {}).verdict is (
        CheckVerdict.FAIL
    )
    assert no_avg_ratio.evaluate(_make_sql_record([(weighted_margin, ok_env)]), {}).verdict is (
        CheckVerdict.PASS
    )


def test_sql_result_row_count_and_result_column_relation() -> None:
    pack = get_domain_pack()
    row_count = pack.invariant_checkers["sql.result_row_count"]
    col_rel = pack.invariant_checkers["sql.result_column_relation"]

    env: dict[str, Any] = {
        "status": "ok",
        "columns": ["segment", "gross_revenue", "net_revenue", "margin"],
        "rows": [
            ["enterprise", 1000.0, 920.0, 0.42],
            ["midmarket", 500.0, 500.0, 0.35],
        ],
        "row_count": 2,
        "truncated": False,
        "error": None,
    }
    rec = _make_sql_record([("SELECT 1", env)], params={"top_n": 3})

    assert row_count.evaluate(rec, {"min_rows": 1, "max_rows_param": "top_n"}).verdict is (
        CheckVerdict.PASS
    )
    assert row_count.evaluate(rec, {"exact_rows": 2}).verdict is CheckVerdict.PASS
    assert row_count.evaluate(rec, {"min_rows": 3}).verdict is CheckVerdict.FAIL

    assert (
        col_rel.evaluate(
            rec,
            {"left_column": "net_revenue", "operator": "lte", "right_column": "gross_revenue"},
        ).verdict
        is CheckVerdict.PASS
    )
    assert (
        col_rel.evaluate(
            rec,
            {"left_column": "margin", "operator": "lte", "right_constant": 1.0},
        ).verdict
        is CheckVerdict.PASS
    )
    assert (
        col_rel.evaluate(
            rec,
            {"left_column": "net_revenue", "operator": "gt", "right_column": "gross_revenue"},
        ).verdict
        is CheckVerdict.FAIL
    )


def test_sqlite_query_oracle_reexecutes_ignores_spoofed_rows_and_checks_params(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    oracle = pack.oracle_runners["sql.sqlite_query"]

    oracle_sql = (
        "SELECT c.customer_id, c.customer_name, "
        "ROUND(SUM(o.gross_amount - o.discount_amount - o.refund_amount), 2) AS net_revenue "
        "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' AND c.is_internal_test = 0 "
        "AND c.region = :region AND o.recognized_date >= :start_date "
        "AND o.recognized_date < :end_date "
        "GROUP BY c.customer_id, c.customer_name "
        "ORDER BY net_revenue DESC, c.customer_id ASC LIMIT :top_n"
    )
    slice_params = {
        "region": "EMEA",
        "start_date": "2026-01-01",
        "end_date": "2026-04-01",
        "top_n": 3,
    }
    expected_env = execute_readonly_sql(db_path, oracle_sql, params=slice_params)
    assert expected_env["status"] == "ok"
    assert expected_env["row_count"] == 3

    # Compile-time read-only check on oracle SQL
    with pytest.raises(ValidationError):
        oracle.validate_spec({"sql": "DELETE FROM orders"})

    # Candidate uses different column aliases -> positional default PASSES, by_name FAILS
    cand_diff_alias = (
        "SELECT c.customer_id AS cid, c.customer_name AS cname, "
        "ROUND(SUM(o.gross_amount - o.discount_amount - o.refund_amount), 2) AS rev "
        "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' AND c.is_internal_test = 0 "
        "AND c.region = 'EMEA' AND o.recognized_date >= '2026-01-01' "
        "AND o.recognized_date < '2026-04-01' "
        "GROUP BY c.customer_id, c.customer_name "
        "ORDER BY rev DESC, c.customer_id ASC LIMIT 3"
    )
    cand_rec = _make_sql_record(
        [(cand_diff_alias, execute_readonly_sql(db_path, cand_diff_alias))],
        params=slice_params,
    )
    res_pos = oracle.evaluate(
        cand_rec,
        {"sql": oracle_sql},
        comparison="exact_ordered",
        tolerance=1e-6,
        pack_options={"db_path": str(db_path)},
    )
    assert res_pos.verdict is CheckVerdict.PASS, res_pos.message

    res_by_name = oracle.evaluate(
        cand_rec,
        {"sql": oracle_sql, "column_match": "by_name"},
        comparison="exact_ordered",
        tolerance=1e-6,
        pack_options={"db_path": str(db_path)},
    )
    assert res_by_name.verdict is CheckVerdict.FAIL

    # Spoofed captured rows in trace CANNOT fool re-executed Dynamic Oracle!
    buggy_sql = "SELECT customer_id, customer_name, 0.0 AS net_revenue FROM customers LIMIT 3"
    spoofed_rec = _make_sql_record([(buggy_sql, expected_env)], params=slice_params)
    res_spoof = oracle.evaluate(
        spoofed_rec,
        {"sql": oracle_sql},
        pack_options={"db_path": str(db_path)},
    )
    assert res_spoof.verdict is CheckVerdict.FAIL

    # NULL == NULL and float tolerance 1e-6
    null_sql_a = "SELECT NULL AS a, 1.0000004 AS b"
    null_sql_b = "SELECT NULL AS a, 1.0000000 AS b"
    null_rec = _make_sql_record([(null_sql_a, execute_readonly_sql(db_path, null_sql_a))])
    assert (
        oracle.evaluate(
            null_rec,
            {"sql": null_sql_b},
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )

    # Missing :param fails closed with MISSING_SWEEP_PARAM
    missing_param_rec = _make_sql_record([(cand_diff_alias, expected_env)], params={"region": "NA"})
    with pytest.raises(MissingSweepParamError) as exc_info:
        oracle.evaluate(
            missing_param_rec,
            {"sql": oracle_sql},
            pack_options={"db_path": str(db_path)},
        )
    assert exc_info.value.code == "MISSING_SWEEP_PARAM"

    # Unordered comparison mode passes when rows match in reversed order
    rev_sql = (
        "SELECT c.customer_id, c.customer_name, "
        "ROUND(SUM(o.gross_amount - o.discount_amount - o.refund_amount), 2) AS net_revenue "
        "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' AND c.is_internal_test = 0 "
        "AND c.region = 'EMEA' AND o.recognized_date >= '2026-01-01' "
        "AND o.recognized_date < '2026-04-01' "
        "GROUP BY c.customer_id, c.customer_name "
        "ORDER BY net_revenue ASC, c.customer_id DESC"
    )
    asc_oracle = (
        "SELECT c.customer_id, c.customer_name, "
        "ROUND(SUM(o.gross_amount - o.discount_amount - o.refund_amount), 2) AS net_revenue "
        "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' AND c.is_internal_test = 0 "
        "AND c.region = :region AND o.recognized_date >= :start_date "
        "AND o.recognized_date < :end_date "
        "GROUP BY c.customer_id, c.customer_name "
        "ORDER BY net_revenue DESC, c.customer_id ASC"
    )
    rev_rec = _make_sql_record(
        [(rev_sql, execute_readonly_sql(db_path, rev_sql))],
        params=slice_params,
    )
    assert (
        oracle.evaluate(
            rev_rec,
            {"sql": asc_oracle},
            comparison="exact_ordered",
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.FAIL
    )
    assert (
        oracle.evaluate(
            rev_rec,
            {"sql": asc_oracle},
            comparison="unordered",
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )
