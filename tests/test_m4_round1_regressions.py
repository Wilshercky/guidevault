"""Round-1 regression tests for Astra 6.3 findings F1-F7 on M4 guidevault[text2sql]."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

if importlib.util.find_spec("sqlglot") is None:
    pytest.skip("requires optional extra guidevault[text2sql] (sqlglot)", allow_module_level=True)

from guidevault.cli import main as cli_main
from guidevault.compiler import load_checks_spec
from guidevault.lint import lint_vault
from guidevault.models import CaseRunRecord, CheckVerdict, EvalExitCode, InjectedCardRef
from guidevault.packs.text2sql import get_domain_pack
from guidevault.packs.text2sql.fixture import build_acme_commerce_db
from guidevault.packs.text2sql.invariants import extract_sql_calls
from guidevault.packs.text2sql.sandbox import execute_readonly_sql
from guidevault.packs.text2sql.scenarios import (
    build_scenario_traces,
    render_scenario_sql,
    seed_acme_vault,
)


def _ok_env(
    columns: list[Any] | None = None,
    rows: list[Any] | None = None,
    *,
    row_count: Any = None,
    truncated: Any = False,
    error: Any = None,
) -> dict[str, Any]:
    cols = ["x"] if columns is None else columns
    rws = [[1]] if rows is None else rows
    rc = len(rws) if row_count is None else row_count
    return {
        "status": "ok",
        "columns": cols,
        "rows": rws,
        "row_count": rc,
        "truncated": truncated,
        "error": error,
    }


def _sql_record(
    sql: str,
    env: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    eval_id: str = "card__s1",
) -> CaseRunRecord:
    return CaseRunRecord(
        eval_id=eval_id,
        invocation_id="inv_r1",
        params=params or {},
        user_prompt="Query",
        tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
        tool_responses=({"name": "run_sql", "response": env},),
        final_response="Done.",
        session_state_empty=True,
    )


# --- F1: Canonical response validation & explicit call/response ID pairing ---


def test_f1_malformed_ok_envelopes_fail_cleanly_as_exit_1_not_typeerror(tmp_path: Path) -> None:
    pack = get_domain_pack()
    col_rel = pack.invariant_checkers["sql.result_column_relation"]
    row_cnt = pack.invariant_checkers["sql.result_row_count"]
    oracle = pack.oracle_runners["sql.sqlite_query"]
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)

    malformed_envelopes = [
        _ok_env(columns=["a", "b"], rows=[None], row_count=1),
        _ok_env(columns=[123, "b"], rows=[[1, 2]], row_count=1),
        _ok_env(columns=["a", "b"], rows=[[1]], row_count=1),
        _ok_env(columns=["a", "b"], rows=[[1, 2]], row_count=99),
        _ok_env(columns=["a", "b"], rows=[[1, 2]], row_count=True),
        _ok_env(columns=["a", "b"], rows=[[1, 2]], row_count=1, truncated="no"),
        _ok_env(columns=["a", "b"], rows=[[1, 2]], row_count=1, error="non-null"),
    ]
    sql = "SELECT 1 AS a, 2 AS b"
    for bad_env in malformed_envelopes:
        rec = _sql_record(sql, bad_env)
        res_rel = col_rel.evaluate(
            rec, {"left_column": "a", "operator": "lte", "right_column": "b"}
        )
        assert res_rel.verdict is CheckVerdict.FAIL
        res_cnt = row_cnt.evaluate(rec, {"min_rows": 0})
        assert res_cnt.verdict is CheckVerdict.FAIL
        res_orc = oracle.evaluate(
            rec,
            {"sql": sql},
            pack_options={"db_path": str(db_path)},
        )
        assert res_orc.verdict is CheckVerdict.FAIL


def test_f1_explicit_call_response_ids_never_pair_mismatched_via_positional_fallback() -> None:
    rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_ids",
        user_prompt="q",
        tool_calls=({"name": "run_sql", "id": "a", "args": {"sql": "SELECT 1"}},),
        tool_responses=({"name": "run_sql", "id": "b", "response": _ok_env()},),
        final_response="Done.",
        session_state_empty=True,
    )
    calls = extract_sql_calls(rec)
    assert len(calls) == 1
    assert calls[0].response_envelope is None
    assert calls[0].is_ok is False

    # Out-of-order matching IDs still pair accurately
    rec_reordered = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_ids_ok",
        user_prompt="q",
        tool_calls=(
            {"name": "run_sql", "id": "a", "args": {"sql": "SELECT 1"}},
            {"name": "run_sql", "id": "b", "args": {"sql": "SELECT 2"}},
        ),
        tool_responses=(
            {"name": "run_sql", "id": "b", "response": _ok_env(rows=[[2]])},
            {"name": "run_sql", "id": "a", "response": _ok_env(rows=[[1]])},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    paired = extract_sql_calls(rec_reordered)
    assert paired[0].is_ok
    assert paired[0].response_envelope is not None
    assert paired[0].response_envelope["rows"] == [[1]]
    assert paired[1].is_ok
    assert paired[1].response_envelope is not None
    assert paired[1].response_envelope["rows"] == [[2]]


def test_f1_cli_jsonl_malformed_envelope_returns_exit_code_1_not_2(tmp_path: Path) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    checks = load_checks_spec(vault, "no_join_fanout_order_metrics")
    records: list[CaseRunRecord] = []
    for case in checks.cases:
        sql = render_scenario_sql("no_join_fanout_order_metrics", case.params, mode="passing")
        records.append(
            CaseRunRecord(
                eval_id=case.eval_id,
                invocation_id=f"inv_malformed_{case.eval_id}",
                params=dict(case.params),
                user_prompt=case.user_prompt,
                injected_cards=(
                    InjectedCardRef(
                        card_id="no_join_fanout_order_metrics",
                        spec_hash=checks.card_spec_hash,
                    ),
                ),
                tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
                tool_responses=(
                    {
                        "name": "run_sql",
                        "response": _ok_env(
                            columns=["segment", "order_count", "gross_revenue", "net_revenue", "u"],
                            rows=[None],
                            row_count=1,
                        ),
                    },
                ),
                final_response="Done.",
                session_state_empty=True,
            )
        )
    traces = tmp_path / "malformed.jsonl"
    traces.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "no_join_fanout_order_metrics",
            "--traces",
            str(traces),
            "--pack-option",
            f"db_path={db_path}",
        ]
    )
    assert rc == int(EvalExitCode.FAIL)


# --- F2: ORDER BY sort-direction enforcement & positive LIMIT semantics ---


def test_f2_order_by_direction_and_positive_limit_semantics() -> None:
    pack = get_domain_pack()
    checker = pack.invariant_checkers["sql.has_order_and_limit"]
    params = {
        "min_order_keys": 2,
        "primary_order_direction": "desc",
        "require_tie_breaker_column": "customer_id",
        "tie_breaker_direction": "asc",
    }

    # Explicit ASC and SQLite bare column default (ASC) both PASS
    for good_sql in (
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id ASC LIMIT 1",
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id LIMIT :top_n",
    ):
        assert checker.evaluate(_sql_record(good_sql, _ok_env()), params).verdict is (
            CheckVerdict.PASS
        )

    # Reversed tie-breaker DESC or primary ASC must FAIL
    for bad_dir_sql in (
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id DESC LIMIT 3",
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue ASC, customer_id ASC LIMIT 3",
    ):
        assert checker.evaluate(_sql_record(bad_dir_sql, _ok_env()), params).verdict is (
            CheckVerdict.FAIL
        )

    # Non-positive or non-literal/non-param LIMITs must FAIL: LIMIT -1, LIMIT 0, LIMIT (1+2)
    for bad_lim_sql in (
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id ASC LIMIT -1",
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id ASC LIMIT 0",
        "SELECT customer_id, SUM(gross_amount) AS net_revenue FROM orders "
        "GROUP BY customer_id ORDER BY net_revenue DESC, customer_id ASC LIMIT (1+2)",
    ):
        assert checker.evaluate(_sql_record(bad_lim_sql, _ok_env()), params).verdict is (
            CheckVerdict.FAIL
        )


def test_f2_cli_jsonl_reversed_tie_breaker_fails_on_all_standard_slices(tmp_path: Path) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    checks = load_checks_spec(vault, "net_revenue_top_customers")
    records: list[CaseRunRecord] = []
    for case in checks.cases:
        good_sql = render_scenario_sql("net_revenue_top_customers", case.params, mode="passing")
        reversed_sql = good_sql.replace("c.customer_id ASC", "c.customer_id DESC")
        assert reversed_sql != good_sql
        env = execute_readonly_sql(db_path, reversed_sql)
        records.append(
            CaseRunRecord(
                eval_id=case.eval_id,
                invocation_id=f"inv_rev_{case.eval_id}",
                params=dict(case.params),
                user_prompt=case.user_prompt,
                injected_cards=(
                    InjectedCardRef(
                        card_id="net_revenue_top_customers",
                        spec_hash=checks.card_spec_hash,
                    ),
                ),
                tool_calls=({"name": "run_sql", "args": {"sql": reversed_sql}},),
                tool_responses=({"name": "run_sql", "response": env},),
                final_response="Done.",
                session_state_empty=True,
            )
        )
    traces = tmp_path / "reversed_tie.jsonl"
    traces.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "net_revenue_top_customers",
            "--traces",
            str(traces),
            "--pack-option",
            f"db_path={db_path}",
        ]
    )
    assert rc == int(EvalExitCode.FAIL)


# --- F3: Relative vault path in seed_acme_vault ---


def test_f3_seed_acme_vault_accepts_relative_path_and_passes_lint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    vault = seed_acme_vault("vault", promote_all=True, approved_by="sme_alice")
    assert vault == (tmp_path / "vault").resolve()
    lint_report = lint_vault(vault)
    assert lint_report.ok, [v.format_diagnostic() for v in lint_report.violations]


# --- F4: Truncated rows cannot certify exact/upper bounds or universal relations ---


def test_f4_truncated_results_fail_upper_bounds_and_column_relation(tmp_path: Path) -> None:
    pack = get_domain_pack()
    row_cnt = pack.invariant_checkers["sql.result_row_count"]
    col_rel = pack.invariant_checkers["sql.result_column_relation"]

    trunc_env = _ok_env(
        columns=["gross_revenue", "net_revenue"],
        rows=[[100.0, 90.0]],
        row_count=1,
        truncated=True,
    )
    rec = _sql_record(
        "SELECT 100.0 AS gross_revenue, 90.0 AS net_revenue",
        trunc_env,
        params={"top_n": 5},
    )

    # Exact or upper bounds MUST FAIL when truncated=True
    assert row_cnt.evaluate(rec, {"exact_rows": 1}).verdict is CheckVerdict.FAIL
    assert row_cnt.evaluate(rec, {"max_rows": 5}).verdict is CheckVerdict.FAIL
    assert row_cnt.evaluate(rec, {"max_rows_param": "top_n"}).verdict is CheckVerdict.FAIL
    assert row_cnt.evaluate(rec, {"min_rows": 1, "max_rows_param": "top_n"}).verdict is (
        CheckVerdict.FAIL
    )

    # Pure min_rows-only check MAY pass when visible prefix already meets min_rows
    assert row_cnt.evaluate(rec, {"min_rows": 1}).verdict is CheckVerdict.PASS

    # Universal column relation MUST FAIL when truncated=True
    assert (
        col_rel.evaluate(
            rec,
            {"left_column": "net_revenue", "operator": "lte", "right_column": "gross_revenue"},
        ).verdict
        is CheckVerdict.FAIL
    )

    # CLI JSONL replay: capping ranking result to 1 row with truncated=True MUST FAIL (exit 1)
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    pass_records = build_scenario_traces(
        vault,
        db_path,
        card_id="net_revenue_top_customers",
        mode="passing",
    )
    trunc_records: list[CaseRunRecord] = []
    for r in pass_records:
        resp = dict(r.tool_responses[0]["response"])
        resp["rows"] = resp["rows"][:1]
        resp["row_count"] = len(resp["rows"])
        resp["truncated"] = True
        trunc_records.append(
            r.model_copy(update={"tool_responses": ({"name": "run_sql", "response": resp},)})
        )
    trunc_traces = tmp_path / "trunc.jsonl"
    trunc_traces.write_text(
        "\n".join(r.model_dump_json() for r in trunc_records) + "\n",
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "net_revenue_top_customers",
            "--traces",
            str(trunc_traces),
            "--pack-option",
            f"db_path={db_path}",
        ]
    )
    assert rc == int(EvalExitCode.FAIL)


# --- F5: Scope-accurate SQL AST resolution ---


def test_f5_scope_accurate_ast_invariants() -> None:
    pack = get_domain_pack()
    allowed_tables = pack.invariant_checkers["sql.allowed_tables"]
    requires_filter = pack.invariant_checkers["sql.requires_filter"]
    no_flat_join = pack.invariant_checkers["sql.no_flat_join_agg"]
    forbids_avg_ratio = pack.invariant_checkers["sql.forbids_avg_of_ratio"]

    # F5.1: schema-qualified base table & non-recursive CTE shadowing forbidden table MUST FAIL
    for sneaky_sql in (
        "WITH products AS (SELECT sku FROM main.products) SELECT * FROM products",
        "WITH products AS (SELECT sku FROM products) SELECT * FROM products",
        "WITH x AS (SELECT * FROM temp.x) SELECT * FROM x",
    ):
        assert (
            allowed_tables.evaluate(
                _sql_record(sneaky_sql, _ok_env()),
                {"allowed": ["orders"]},
            ).verdict
            is CheckVerdict.FAIL
        ), f"Expected FAIL for: {sneaky_sql}"

    # F5.2: self-join where scan `a` is unfiltered while scan `b` is filtered MUST FAIL
    self_join_sql = (
        "SELECT DISTINCT a.status FROM orders a JOIN orders b USING(customer_id) "
        "WHERE b.status = 'completed'"
    )
    assert (
        requires_filter.evaluate(
            _sql_record(self_join_sql, _ok_env()),
            {
                "table": "orders",
                "column": "status",
                "operator": "allow_only",
                "values": ["completed"],
                "domain_values": ["completed", "cancelled", "returned", "pending"],
            },
        ).verdict
        is CheckVerdict.FAIL
    )

    # F5.3: ungrouped derived table / CTE over order_items joined to orders MUST FAIL
    for unagg_join_sql in (
        "SELECT SUM(o.gross_amount) FROM orders o "
        "JOIN (SELECT order_id, qty FROM order_items) i USING(order_id)",
        "WITH i AS (SELECT order_id, qty FROM order_items) "
        "SELECT SUM(o.gross_amount) FROM orders o JOIN i USING(order_id)",
    ):
        assert (
            no_flat_join.evaluate(
                _sql_record(unagg_join_sql, _ok_env()),
                {
                    "parent_table": "orders",
                    "child_table": "order_items",
                    "protected_columns": ["gross_amount"],
                },
            ).verdict
            is CheckVerdict.FAIL
        ), f"Expected FAIL for: {unagg_join_sql}"

    # Pre-aggregated derived table / DISTINCT subquery MUST PASS
    preagg_sql = (
        "SELECT SUM(o.gross_amount) FROM orders o "
        "JOIN (SELECT order_id, SUM(qty) AS q FROM order_items GROUP BY order_id) i USING(order_id)"
    )
    assert (
        no_flat_join.evaluate(
            _sql_record(preagg_sql, _ok_env()),
            {
                "parent_table": "orders",
                "child_table": "order_items",
                "protected_columns": ["gross_amount"],
            },
        ).verdict
        is CheckVerdict.PASS
    )

    # F5.4: explicit CTE output column list carrying ratio expression MUST FAIL
    cte_col_list_sql = "WITH t(r) AS (SELECT line_net / qty FROM order_items) SELECT AVG(r) FROM t"
    assert (
        forbids_avg_ratio.evaluate(_sql_record(cte_col_list_sql, _ok_env()), {}).verdict
        is CheckVerdict.FAIL
    )


# --- F6: Bipartite unordered matching, 64-bit integer precision & shared read snapshot ---


def test_f6_unordered_bipartite_matching_64bit_int_precision_and_shared_snapshot(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    oracle = pack.oracle_runners["sql.sqlite_query"]

    # Order-independent bipartite matching: [0.0000008, 0.0] vs [0.0, 0.0000016] with tol=1e-6
    cand_sql = "SELECT 0.0000008 AS v UNION ALL SELECT 0.0 AS v"
    oracle_sql = "SELECT 0.0 AS v UNION ALL SELECT 0.0000016 AS v"
    rec_a = _sql_record(cand_sql, execute_readonly_sql(db_path, cand_sql))
    assert (
        oracle.evaluate(
            rec_a,
            {"sql": oracle_sql},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )
    # Reversed permutation also PASSES
    rec_b = _sql_record(oracle_sql, execute_readonly_sql(db_path, oracle_sql))
    assert (
        oracle.evaluate(
            rec_b,
            {"sql": cand_sql},
            comparison="unordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )

    # 64-bit integer precision: 9007199254740992 vs 9007199254740993 MUST FAIL under 1e-6 tolerance
    big_a = "SELECT 9007199254740992 AS id"
    big_b = "SELECT 9007199254740993 AS id"
    rec_big = _sql_record(big_a, execute_readonly_sql(db_path, big_a))
    assert (
        oracle.evaluate(
            rec_big,
            {"sql": big_b},
            comparison="exact_ordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.FAIL
    )

    # Shared read-only snapshot isolates candidate + oracle queries from concurrent writes
    from guidevault.packs.text2sql import sandbox as sandbox_mod

    snap_cls = getattr(sandbox_mod, "ReadOnlySnapshotSession", None)
    assert snap_cls is not None, "ReadOnlySnapshotSession missing from sandbox module"

    snap_db = tmp_path / "wal_snap.sqlite"
    writer = sqlite3.connect(snap_db)
    try:
        writer.execute("PRAGMA journal_mode = WAL")
        writer.execute("CREATE TABLE items (val INTEGER)")
        writer.execute("INSERT INTO items VALUES (10)")
        writer.commit()

        with snap_cls(snap_db, timeout_ms=1000, max_rows=100) as session:
            first = session.execute("SELECT val FROM items")
            writer.execute("INSERT INTO items VALUES (20)")
            writer.commit()
            second = session.execute("SELECT val FROM items")

        assert first["status"] == "ok"
        assert first["rows"] == [[10]]
        assert second["status"] == "ok"
        assert second["rows"] == [[10]]
    finally:
        writer.close()


# --- F7: Reject positional `?` placeholders & reject bool / non-finite numeric params ---


def test_f7_rejects_positional_placeholders_and_bool_or_nonfinite_numeric_params(
    tmp_path: Path,
) -> None:
    pack = get_domain_pack()
    oracle = pack.oracle_runners["sql.sqlite_query"]
    row_cnt = pack.invariant_checkers["sql.result_row_count"]
    col_rel = pack.invariant_checkers["sql.result_column_relation"]
    order_lim = pack.invariant_checkers["sql.has_order_and_limit"]

    # Positional `?` and numbered `?1` rejected directly in validate_spec
    for bad_oracle_sql in (
        "SELECT customer_id FROM customers WHERE region = ?",
        "SELECT customer_id FROM customers WHERE region = ?1",
    ):
        with pytest.raises(ValidationError):
            oracle.validate_spec({"sql": bad_oracle_sql})

    # Bool values rejected on numeric fields
    with pytest.raises(ValidationError):
        row_cnt.validate_params({"exact_rows": True})
    with pytest.raises(ValidationError):
        row_cnt.validate_params({"min_rows": False})
    with pytest.raises(ValidationError):
        row_cnt.validate_params({"max_rows": True})
    with pytest.raises(ValidationError):
        order_lim.validate_params({"min_order_keys": True})
    with pytest.raises(ValidationError):
        col_rel.validate_params({"left_column": "a", "operator": "lte", "right_constant": True})
    with pytest.raises(ValidationError):
        col_rel.validate_params(
            {"left_column": "a", "operator": "lte", "right_constant": 1.0, "tolerance": True}
        )
    with pytest.raises(ValidationError):
        oracle.validate_spec({"sql": "SELECT 1", "timeout_ms": True})
    with pytest.raises(ValidationError):
        oracle.validate_spec({"sql": "SELECT 1", "max_rows": True})

    # Non-finite / negative tolerance rejected in both invariants and oracle
    for bad_tol in (float("inf"), float("-inf"), float("nan"), -1e-6):
        with pytest.raises(ValidationError):
            col_rel.validate_params(
                {
                    "left_column": "a",
                    "operator": "lte",
                    "right_constant": 1.0,
                    "tolerance": bad_tol,
                }
            )

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    rec = _sql_record("SELECT 1", execute_readonly_sql(db_path, "SELECT 1"))
    for bad_eval_tol in (True, float("inf"), float("nan"), -0.1):
        res = oracle.evaluate(
            rec,
            {"sql": "SELECT 1"},
            tolerance=bad_eval_tol,  # type: ignore[arg-type]
            pack_options={"db_path": str(db_path)},
        )
        assert res.verdict is CheckVerdict.ERROR

    # CLI compile --dry-run rejects positional `?` in oracle SQL cleanly (exit 2)
    vault = seed_acme_vault(tmp_path / "vault_f7", promote_all=False)
    bad_note = vault / "inbox" / "pos_placeholder.md"
    bad_note.write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_pos_ph\n"
        "target_card_id: card_pos_ph\n"
        "title: Positional placeholder check\n"
        "domain: text2sql\n"
        "tags:\n"
        "  - sql\n"
        "status: draft\n"
        'prompt_template: "Query {{region}}."\n'
        "sweep_profile: commerce_standard\n"
        "---\n\n"
        "## 1. What went wrong\n"
        "Used positional placeholder.\n\n"
        "## 2. General rule\n"
        "Use named bind parameters only.\n\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        "```yaml invariants\n"
        "- id: inv_ro\n"
        "  label: Read-only SELECT\n"
        "  kind: sql.read_only_select\n"
        "  params: {}\n"
        "```\n\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        "```yaml oracle\n"
        "kind: sql.sqlite_query\n"
        "comparison: exact_ordered\n"
        "tolerance: 1e-6\n"
        "spec: {}\n"
        "```\n"
        "```sql\n"
        "SELECT customer_id FROM customers WHERE region = ?\n"
        "```\n\n"
        "## 5. Human sign-off\n"
        "- Reviewer: `@sme`\n"
        "- [x] Approved\n",
        encoding="utf-8",
    )
    rc = cli_main(["compile", "inbox/pos_placeholder.md", "--vault", str(vault), "--dry-run"])
    assert rc == int(EvalExitCode.ERROR)
