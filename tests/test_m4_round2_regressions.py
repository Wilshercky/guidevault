"""Round-2 regression tests for Astra 6.3 remaining items F1, F5, F6, F7 on M4 PR #9."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

if importlib.util.find_spec("sqlglot") is None:
    pytest.skip("requires optional extra guidevault[text2sql] (sqlglot)", allow_module_level=True)

from guidevault.cli import main as cli_main
from guidevault.compiler import compile_review_note
from guidevault.errors import MissingSweepParamError
from guidevault.models import CaseRunRecord, CheckVerdict, EvalExitCode
from guidevault.packs.text2sql import get_domain_pack
from guidevault.packs.text2sql.fixture import build_acme_commerce_db
from guidevault.packs.text2sql.invariants import extract_sql_calls
from guidevault.packs.text2sql.sandbox import execute_readonly_sql
from guidevault.packs.text2sql.scenarios import build_scenario_traces, seed_acme_vault


def _ok_env(
    columns: list[str] | None = None,
    rows: list[list[Any]] | None = None,
) -> dict[str, Any]:
    cols = ["x"] if columns is None else columns
    rws = [[1]] if rows is None else rows
    return {
        "status": "ok",
        "columns": cols,
        "rows": rws,
        "row_count": len(rws),
        "truncated": False,
        "error": None,
    }


def _sql_record(sql: str, env: dict[str, Any] | None = None) -> CaseRunRecord:
    return CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_r2",
        user_prompt="Query",
        tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
        tool_responses=({"name": "run_sql", "response": env if env is not None else _ok_env()},),
        final_response="Done.",
        session_state_empty=True,
    )


# --- F1: Reject ambiguous duplicate tool-call IDs ---


def test_r2_f1_duplicate_tool_call_ids_fail_result_and_oracle_and_cli_jsonl(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    row_cnt = pack.invariant_checkers["sql.result_row_count"]
    oracle = pack.oracle_runners["sql.sqlite_query"]

    # Two run_sql calls with id="a" (SELECT 1 then SELECT 2) and one id="a" response
    dup_rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_dup_call_id",
        user_prompt="Query",
        tool_calls=(
            {"name": "run_sql", "id": "a", "args": {"sql": "SELECT 1 AS v"}},
            {"name": "run_sql", "id": "a", "args": {"sql": "SELECT 2 AS v"}},
        ),
        tool_responses=({"name": "run_sql", "id": "a", "response": _ok_env(["v"], [[2]])},),
        final_response="Done.",
        session_state_empty=True,
    )
    extracted = extract_sql_calls(dup_rec)
    assert len(extracted) == 2
    assert all(call.response_envelope is None and call.is_ok is False for call in extracted)
    assert row_cnt.evaluate(dup_rec, {"exact_rows": 1}).verdict is CheckVerdict.FAIL
    assert (
        oracle.evaluate(
            dup_rec,
            {"sql": "SELECT 2 AS v"},
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.FAIL
    )

    # CLI JSONL: prepending a duplicate-ID SELECT 1 call to passing ranking & order-metrics traces
    # must fail cleanly (exit 1)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    for card_id in ("net_revenue_top_customers", "no_join_fanout_order_metrics"):
        passing = build_scenario_traces(vault, db_path, card_id=card_id, mode="passing")
        tampered: list[CaseRunRecord] = []
        for rec in passing:
            orig_call = dict(rec.tool_calls[0])
            orig_call["id"] = "dup_id"
            orig_resp = dict(rec.tool_responses[0])
            orig_resp["id"] = "dup_id"
            tampered.append(
                rec.model_copy(
                    update={
                        "tool_calls": (
                            {"name": "run_sql", "id": "dup_id", "args": {"sql": "SELECT 1"}},
                            orig_call,
                        ),
                        "tool_responses": (orig_resp,),
                    }
                )
            )
        traces_path = tmp_path / f"dup_{card_id}.jsonl"
        traces_path.write_text(
            "\n".join(r.model_dump_json() for r in tampered) + "\n",
            encoding="utf-8",
        )
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--card",
                card_id,
                "--traces",
                str(traces_path),
                "--pack-option",
                f"db_path={db_path}",
            ]
        )
        assert rc == int(EvalExitCode.FAIL), f"Expected exit 1 for duplicate call ID on {card_id}"


# --- F5: Reject finer-than-join-key child grouping in sql.no_flat_join_agg ---


def test_r2_f5_no_flat_join_agg_rejects_finer_child_grouping_and_distinct(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    checker = pack.invariant_checkers["sql.no_flat_join_agg"]
    params = {
        "parent_table": "orders",
        "child_table": "order_items",
        "protected_columns": ["gross_amount", "discount_amount", "refund_amount"],
    }

    # Verify seed-42 baseline cardinalities on real acme_commerce.sqlite:
    # 546 order_items rows across 202 distinct orders
    total_items_env = execute_readonly_sql(db_path, "SELECT COUNT(*) FROM order_items")
    distinct_orders_env = execute_readonly_sql(
        db_path, "SELECT COUNT(DISTINCT order_id) FROM order_items"
    )
    assert total_items_env["rows"] == [[546]]
    assert distinct_orders_env["rows"] == [[202]]

    # Finer-than-join-key grouping (subquery & CTE) and finer DISTINCT MUST FAIL
    # (executed against real seed-42 acme_commerce.sqlite)
    failing_queries: list[tuple[str, str, int]] = [
        (
            "SELECT order_id, product_id, SUM(qty) AS q "
            "FROM order_items GROUP BY order_id, product_id",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, product_id, SUM(qty) AS q "
            "FROM order_items GROUP BY order_id, product_id) i USING(order_id)",
            546,
        ),
        (
            "SELECT order_id, product_id, SUM(qty) AS q "
            "FROM order_items GROUP BY order_id, product_id",
            "WITH i AS (SELECT order_id, product_id, SUM(qty) AS q "
            "FROM order_items GROUP BY order_id, product_id) "
            "SELECT SUM(o.gross_amount) FROM orders o JOIN i ON o.order_id = i.order_id",
            546,
        ),
        (
            "SELECT DISTINCT order_id, product_id FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT DISTINCT order_id, product_id FROM order_items) i USING(order_id)",
            546,
        ),
        (
            "SELECT DISTINCT order_id, product_id FROM order_items",
            "WITH i AS (SELECT DISTINCT order_id, product_id FROM order_items) "
            "SELECT SUM(o.gross_amount) FROM orders o JOIN i ON o.order_id = i.order_id",
            546,
        ),
        # F5.1: SQLite built-in rowid aliases (oid, rowid, _rowid_) resolve to rowid BEFORE
        # SELECT output alias -> 546 rows instead of 202 -> MUST FAIL!
        (
            "SELECT order_id AS oid, SUM(qty) AS q FROM order_items GROUP BY oid",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id AS oid, SUM(qty) AS q FROM order_items GROUP BY oid) i "
            "ON o.order_id = i.oid",
            546,
        ),
        (
            "SELECT order_id AS rowid, SUM(qty) AS q FROM order_items GROUP BY rowid",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id AS rowid, SUM(qty) AS q FROM order_items GROUP BY rowid) i "
            "ON o.order_id = i.rowid",
            546,
        ),
        (
            "SELECT order_id AS _rowid_, SUM(qty) AS q FROM order_items GROUP BY _rowid_",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id AS _rowid_, SUM(qty) AS q FROM order_items GROUP BY _rowid_) i "
            "ON o.order_id = i._rowid_",
            546,
        ),
        # F5.2: Windowed aggregate (subquery & CTE, USING & ON) does NOT collapse (546 rows)
        (
            "SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units "
            "FROM order_items) i USING(order_id)",
            546,
        ),
        (
            "SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units "
            "FROM order_items) i ON o.order_id = i.order_id",
            546,
        ),
        (
            "SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units FROM order_items",
            "WITH i AS (SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units "
            "FROM order_items) "
            "SELECT SUM(o.gross_amount) FROM orders o JOIN i USING(order_id)",
            546,
        ),
        (
            "SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units FROM order_items",
            "WITH i AS (SELECT order_id, SUM(qty) OVER (PARTITION BY order_id) AS units "
            "FROM order_items) "
            "SELECT SUM(o.gross_amount) FROM orders o JOIN i ON o.order_id = i.order_id",
            546,
        ),
        # F5.2: Scalar aggregate inside inner subquery does NOT collapse outer child (546 rows)
        (
            "SELECT order_id, (SELECT SUM(qty) FROM order_items) AS total FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, (SELECT SUM(qty) FROM order_items) AS total "
            "FROM order_items) i USING(order_id)",
            546,
        ),
    ]
    for child_sql, full_sql, expected_child_rows in failing_queries:
        child_env = execute_readonly_sql(db_path, child_sql)
        assert child_env["status"] == "ok"
        assert child_env["row_count"] == expected_child_rows, (
            f"Expected {expected_child_rows} child rows for: {child_sql}"
        )
        full_env = execute_readonly_sql(db_path, full_sql)
        assert full_env["status"] == "ok"
        res = checker.evaluate(_sql_record(full_sql, full_env), params)
        assert res.verdict is CheckVerdict.FAIL, f"Expected FAIL for: {full_sql}"

    # Safe <= 1-row-per-join-key child forms MUST PASS (verified with real SQLite execution):
    passing_queries: list[tuple[str, str, int]] = [
        (
            "SELECT order_id, SUM(qty) AS q FROM order_items GROUP BY order_id",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, SUM(qty) AS q FROM order_items GROUP BY order_id) i "
            "USING(order_id)",
            202,
        ),
        (
            "SELECT order_id, SUM(qty) AS q FROM order_items GROUP BY order_id",
            "WITH i AS (SELECT order_id, SUM(qty) AS q FROM order_items GROUP BY order_id) "
            "SELECT SUM(o.gross_amount) FROM orders o JOIN i ON o.order_id = i.order_id",
            202,
        ),
        # F5.1 control 1: non-colliding alias order_key (202 rows -> PASS)
        (
            "SELECT order_id AS order_key, SUM(qty) AS q FROM order_items GROUP BY order_key",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id AS order_key, SUM(qty) AS q "
            "FROM order_items GROUP BY order_key) i ON o.order_id = i.order_key",
            202,
        ),
        # F5.1 control 2: output alias oid with explicit input-column GROUP BY order_id (202 rows)
        (
            "SELECT order_id AS oid, SUM(qty) AS q FROM order_items GROUP BY order_id",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id AS oid, SUM(qty) AS q FROM order_items GROUP BY order_id) i "
            "ON o.order_id = i.oid",
            202,
        ),
        (
            "SELECT DISTINCT order_id FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT DISTINCT order_id FROM order_items) i USING(order_id)",
            202,
        ),
        # F5.2 control: plain scalar aggregate collapses to 1 row -> PASS
        (
            "SELECT SUM(qty) AS total_units FROM order_items",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "CROSS JOIN (SELECT SUM(qty) AS total_units FROM order_items) i",
            1,
        ),
        (
            "SELECT order_id, qty FROM order_items LIMIT 1",
            "SELECT SUM(o.gross_amount) FROM orders o "
            "JOIN (SELECT order_id, qty FROM order_items LIMIT 1) i USING(order_id)",
            1,
        ),
    ]
    for child_sql, full_sql, expected_child_rows in passing_queries:
        child_env = execute_readonly_sql(db_path, child_sql)
        assert child_env["status"] == "ok"
        assert child_env["row_count"] == expected_child_rows, (
            f"Expected {expected_child_rows} child rows for: {child_sql}"
        )
        full_env = execute_readonly_sql(db_path, full_sql)
        assert full_env["status"] == "ok"
        res = checker.evaluate(_sql_record(full_sql, full_env), params)
        assert res.verdict is CheckVerdict.PASS, f"Expected PASS for: {full_sql} ({res.message})"


# --- F6: Iterative zero-recursion bipartite matching at 1,000 rows & optimality ---


def test_r2_f6_iterative_bipartite_matching_1000_duplicates_and_optimality(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    oracle = pack.oracle_runners["sql.sqlite_query"]

    # 1. 1,000 duplicate string rows under unordered comparison (zero RecursionError)
    str_1000_sql = "SELECT 'item' AS kind FROM order_items a CROSS JOIN order_items b LIMIT 1000"
    str_env = execute_readonly_sql(db_path, str_1000_sql)
    assert str_env["status"] == "ok"
    assert str_env["row_count"] == 1000
    assert (
        oracle.evaluate(
            _sql_record(str_1000_sql, str_env),
            {"sql": str_1000_sql},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )

    # 2. 1,000 duplicate numeric rows (1.0,) under unordered comparison with default tolerance=1e-6
    num_1000_sql = "SELECT 1.0 AS val FROM order_items a CROSS JOIN order_items b LIMIT 1000"
    num_env = execute_readonly_sql(db_path, num_1000_sql)
    assert num_env["status"] == "ok"
    assert num_env["row_count"] == 1000
    assert (
        oracle.evaluate(
            _sql_record(num_1000_sql, num_env),
            {"sql": num_1000_sql},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )

    # 3. All 4 permutations of [0.0000008, 0.0] vs [0.0, 0.0000016] with tolerance=1e-6
    left_perms = (
        "SELECT 0.0000008 AS v UNION ALL SELECT 0.0 AS v",
        "SELECT 0.0 AS v UNION ALL SELECT 0.0000008 AS v",
    )
    right_perms = (
        "SELECT 0.0 AS v UNION ALL SELECT 0.0000016 AS v",
        "SELECT 0.0000016 AS v UNION ALL SELECT 0.0 AS v",
    )
    for l_sql in left_perms:
        l_env = execute_readonly_sql(db_path, l_sql)
        for r_sql in right_perms:
            assert (
                oracle.evaluate(
                    _sql_record(l_sql, l_env),
                    {"sql": r_sql},
                    comparison="unordered",
                    tolerance=1e-6,
                    pack_options={"db_path": str(db_path)},
                ).verdict
                is CheckVerdict.PASS
            )

    # 4. [0.0, 0.0000008] vs [0.0, -0.0000008] MUST PASS (no greedy exact pre-cancellation!)
    opt_left = "SELECT 0.0 AS v UNION ALL SELECT 0.0000008 AS v"
    opt_right = "SELECT 0.0 AS v UNION ALL SELECT -0.0000008 AS v"
    assert (
        oracle.evaluate(
            _sql_record(opt_left, execute_readonly_sql(db_path, opt_left)),
            {"sql": opt_right},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )

    # 5. Deep 1,000-node chain requiring augmenting paths (triggers RecursionError on recursive DFS)
    chain_cand = (
        "SELECT (ROW_NUMBER() OVER () - 1) * 0.0000008 AS v "
        "FROM order_items a CROSS JOIN order_items b LIMIT 1000"
    )
    chain_oracle = (
        "SELECT (ROW_NUMBER() OVER ()) * 0.0000008 AS v "
        "FROM order_items a CROSS JOIN order_items b LIMIT 1000"
    )
    # Candidate values [0, 0.8e-6, 1.6e-6, ...] match oracle [0.8e-6, 1.6e-6, ...] within 1e-6
    assert (
        oracle.evaluate(
            _sql_record(chain_cand, execute_readonly_sql(db_path, chain_cand)),
            {"sql": chain_oracle},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )


# --- F7: Reject unquoted $1 / $name / @name SQLite bind forms ---


def test_r2_f7_rejects_dollar_and_at_bind_forms_but_allows_quoted_literals(
    tmp_path: Path,
) -> None:
    pack = get_domain_pack()
    oracle = pack.oracle_runners["sql.sqlite_query"]

    for bad_sql in (
        "SELECT $1",
        "SELECT $region",
        "SELECT @region",
        "SELECT customer_id FROM customers WHERE region = $1",
        "SELECT customer_id FROM customers WHERE region = @region LIMIT @top_n",
    ):
        with pytest.raises(ValidationError):
            oracle.validate_spec({"sql": bad_sql})

    # Quoted string literals like '$1', '@foo', '?' remain valid
    literal_sql = "SELECT '$1', '@foo', '?'"
    assert oracle.validate_spec({"sql": literal_sql}).sql == literal_sql

    # CLI compile --dry-run rejects c.region = $1 and LIMIT $1 with exit 2 / COMPILE_ERROR,
    # while genuine missing :absent still raises MISSING_SWEEP_PARAM
    vault = seed_acme_vault(tmp_path / "vault_r2_f7", promote_all=False)
    base_note = (vault / "inbox" / "net_revenue_top_customers.md").read_text(encoding="utf-8")

    note_region_dollar = vault / "inbox" / "dollar_region.md"
    note_region_dollar.write_text(
        base_note.replace("c.region = :region", "c.region = $1"),
        encoding="utf-8",
    )
    rc_region = cli_main(["compile", "inbox/dollar_region.md", "--vault", str(vault), "--dry-run"])
    assert rc_region == int(EvalExitCode.ERROR)

    note_limit_dollar = vault / "inbox" / "dollar_limit.md"
    note_limit_dollar.write_text(
        base_note.replace("LIMIT :top_n", "LIMIT $1"),
        encoding="utf-8",
    )
    rc_limit = cli_main(["compile", "inbox/dollar_limit.md", "--vault", str(vault), "--dry-run"])
    assert rc_limit == int(EvalExitCode.ERROR)

    note_missing_colon = vault / "inbox" / "missing_colon.md"
    note_missing_colon.write_text(
        base_note.replace("c.region = :region", "c.region = :absent"),
        encoding="utf-8",
    )
    with pytest.raises(MissingSweepParamError) as exc_info:
        compile_review_note(vault, note_missing_colon, dry_run=True)
    assert exc_info.value.code == "MISSING_SWEEP_PARAM"
