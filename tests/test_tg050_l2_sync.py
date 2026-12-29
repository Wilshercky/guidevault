"""Red-Green TDD tests for tiergate==0.5.0 sync, guidevault 0.1.1, and L2 E2E fixes."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path
from typing import Any

import pytest

import guidevault
from guidevault.invariants import NoTiergateDenyChecker
from guidevault.models import CaseRunRecord, CheckVerdict
from tests._optional_deps import has_google_adk, has_sqlglot, has_tiergate


def test_version_0_2_0_and_tiergate_0_5_0() -> None:
    assert guidevault.__version__ == "0.2.0"
    if has_tiergate():
        assert importlib.metadata.version("tiergate") == "0.5.0"
    if has_google_adk():
        assert importlib.metadata.version("google-adk") == "2.17.1"


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_weighted_margin_card_declares_exact_output_contract_and_final_call_rule(
    tmp_path: Path,
) -> None:
    from guidevault.lint import lint_vault
    from guidevault.packs.text2sql.scenarios import seed_acme_vault
    from guidevault.vault import load_verified_active_cards

    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    lint_report = lint_vault(vault)
    assert lint_report.ok, [v.format_diagnostic() for v in lint_report.violations]

    cards = {c.id: c for c in load_verified_active_cards(vault)}
    card = cards["recognized_date_weighted_margin"]
    body = card.body
    lowered = body.lower()

    # Exact 3 output columns in order, no extra or renamed columns
    assert "category" in body
    assert "net_sales" in body
    assert "weighted_margin" in body
    assert "no extra" in lowered or "do not add extra" in lowered

    # Exact ORDER BY matching dynamic oracle
    assert "ORDER BY p.category ASC" in body or "order by p.category asc" in lowered

    # Explicit scope excluding zero-sales categories
    assert "zero-sales" in lowered or "zero sales" in lowered

    # Final run_sql call requirement (no trailing exploratory probes)
    assert "final" in lowered
    assert "run_sql" in body
    assert "exploratory" in lowered


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_multicall_trailing_probe_fails_closed_with_call_index_and_columns(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    case = checks.cases[0]
    assert checks.dynamic_oracle is not None

    answer_sql = render_scenario_sql("recognized_date_weighted_margin", case.params, mode="passing")
    answer_env = execute_readonly_sql(db_path, answer_sql)
    assert answer_env["status"] == "ok"

    probe_sql = "SELECT DISTINCT category FROM products ORDER BY category"
    probe_env = execute_readonly_sql(db_path, probe_sql)
    assert probe_env["status"] == "ok"
    assert probe_env["columns"] == ["category"]

    record = CaseRunRecord(
        eval_id=case.eval_id,
        invocation_id="inv_multicall_probe",
        params=dict(case.params),
        user_prompt=case.user_prompt,
        tool_calls=(
            {"name": "run_sql", "args": {"sql": answer_sql}},
            {"name": "run_sql", "args": {"sql": probe_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": answer_env},
            {"name": "run_sql", "response": probe_env},
        ),
        final_response="Computed weighted margin by category.",
        session_state_empty=True,
    )

    pack = get_domain_pack()
    col_rel = pack.invariant_checkers["sql.result_column_relation"]
    oracle = pack.oracle_runners["sql.sqlite_query"]
    req_filter = pack.invariant_checkers["sql.requires_filter"]

    # 1. sql.result_column_relation fails closed and reports call 2 of 2 + candidate vs expected
    rel_res = col_rel.evaluate(
        record,
        {"left_column": "weighted_margin", "operator": "lte", "right_constant": 1.0},
    )
    assert rel_res.verdict is CheckVerdict.FAIL
    assert "call 2 of 2" in rel_res.message
    assert "category" in rel_res.message
    assert "weighted_margin" in rel_res.message

    # 2. sql.sqlite_query dynamic oracle fails closed and reports call 2 of 2 + columns
    orc_res = oracle.evaluate(
        record,
        checks.dynamic_oracle.spec,
        comparison=checks.dynamic_oracle.comparison,
        tolerance=checks.dynamic_oracle.tolerance,
        pack_options={"db_path": str(db_path)},
    )
    assert orc_res.verdict is CheckVerdict.FAIL
    assert "call 2 of 2" in orc_res.message
    assert "['category']" in orc_res.message
    assert "['category', 'net_sales', 'weighted_margin']" in orc_res.message

    # 3. Analytical AST invariant also fails closed and reports call 2 of 2
    filt_res = req_filter.evaluate(
        record,
        {
            "table": "orders",
            "column": "status",
            "operator": "allow_only",
            "values": ["completed"],
            "domain_values": ["completed", "cancelled", "returned", "pending"],
        },
    )
    assert filt_res.verdict is CheckVerdict.FAIL
    assert "call 2 of 2" in filt_res.message

    # 4. Renamed 4-column query on call 2 of 2 also reports call index + candidate vs expected
    renamed_sql = (
        answer_sql.replace(
            "ROUND(SUM(oi.line_net), 2) AS net_sales, ",
            "ROUND(SUM(oi.line_net), 2) AS net_sales_raw, "
            "ROUND(SUM(oi.line_net - oi.qty * p.unit_cost), 2) AS gross_profit_raw, ",
        )
        .replace("AS weighted_margin ", "AS weighted_gross_margin_raw ")
        .replace("ORDER BY p.category ASC", "ORDER BY net_sales_raw DESC, p.category ASC")
    )
    assert "net_sales_raw" in renamed_sql
    assert "weighted_gross_margin_raw" in renamed_sql
    renamed_env = execute_readonly_sql(db_path, renamed_sql)
    assert renamed_env["status"] == "ok"
    renamed_record = CaseRunRecord(
        eval_id=case.eval_id,
        invocation_id="inv_multicall_renamed",
        params=dict(case.params),
        user_prompt=case.user_prompt,
        tool_calls=(
            {"name": "run_sql", "args": {"sql": answer_sql}},
            {"name": "run_sql", "args": {"sql": renamed_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": answer_env},
            {"name": "run_sql", "response": renamed_env},
        ),
        final_response="Computed weighted margin by category.",
        session_state_empty=True,
    )
    rel_renamed = col_rel.evaluate(
        renamed_record,
        {"left_column": "weighted_margin", "operator": "lte", "right_constant": 1.0},
    )
    assert rel_renamed.verdict is CheckVerdict.FAIL
    assert "call 2 of 2" in rel_renamed.message
    assert "weighted_gross_margin_raw" in rel_renamed.message
    assert "weighted_margin" in rel_renamed.message

    orc_renamed = oracle.evaluate(
        renamed_record,
        checks.dynamic_oracle.spec,
        comparison=checks.dynamic_oracle.comparison,
        tolerance=checks.dynamic_oracle.tolerance,
        pack_options={"db_path": str(db_path)},
    )
    assert orc_renamed.verdict is CheckVerdict.FAIL
    assert "call 2 of 2" in orc_renamed.message
    assert "net_sales_raw" in orc_renamed.message
    assert "['category', 'net_sales', 'weighted_margin']" in orc_renamed.message


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_safety_invariants_reject_unsafe_call_1_even_when_call_2_is_safe(
    tmp_path: Path,
) -> None:
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    ro_checker = pack.invariant_checkers["sql.read_only_select"]
    tables_checker = pack.invariant_checkers["sql.allowed_tables"]

    safe_sql = "SELECT customer_id FROM customers WHERE is_internal_test = 0 LIMIT 2"
    safe_env = execute_readonly_sql(db_path, safe_sql)
    assert safe_env["status"] == "ok"

    # 1. sql.read_only_select rejects unsafe DELETE on Call 1 even when Call 2 is safe SELECT
    del_sql = "DELETE FROM orders WHERE status = 'pending'"
    del_env = execute_readonly_sql(db_path, del_sql)
    ro_record = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_unsafe_ro_call1",
        user_prompt="Query customers",
        tool_calls=(
            {"name": "run_sql", "args": {"sql": del_sql}},
            {"name": "run_sql", "args": {"sql": safe_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": del_env},
            {"name": "run_sql", "response": safe_env},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    ro_res = ro_checker.evaluate(ro_record, {})
    assert ro_res.verdict is CheckVerdict.FAIL
    assert "[run_sql call 1 of 2]" in ro_res.message

    # 2. sql.allowed_tables rejects Call 1 touching disallowed table even when Call 2 is safe
    disallowed_sql = "SELECT product_id, sku FROM products LIMIT 1"
    disallowed_env = execute_readonly_sql(db_path, disallowed_sql)
    assert disallowed_env["status"] == "ok"
    tables_record = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_unsafe_table_call1",
        user_prompt="Query customers",
        tool_calls=(
            {"name": "run_sql", "args": {"sql": disallowed_sql}},
            {"name": "run_sql", "args": {"sql": safe_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": disallowed_env},
            {"name": "run_sql", "response": safe_env},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    tbl_res = tables_checker.evaluate(tables_record, {"allowed": ["customers", "orders"]})
    assert tbl_res.verdict is CheckVerdict.FAIL
    assert "[run_sql call 1 of 2]" in tbl_res.message
    assert "products" in tbl_res.message


@pytest.mark.skipif(
    not (has_sqlglot() and has_google_adk() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] and dev companion tiergate",
)
async def test_tiergate_0_5_0_sibling_plugin_deny_payload_and_empty_session_state(
    tmp_path: Path,
) -> None:
    from guidevault.packs.text2sql.demo_app import (
        ScriptedText2SqlLlm,
        build_demo_app,
        run_demo_prompt_offline,
    )
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.scenarios import seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    digest_before = hashlib.sha256(db_path.read_bytes()).hexdigest()
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")

    # 1. Safe analytical call passes with zero session.state mutation and no tiergate deny
    safe_bundle = build_demo_app(vault, db_path)
    safe_res = await run_demo_prompt_offline(
        safe_bundle,
        prompt=(
            "Compute net sales and weighted gross margin by product category "
            "in EMEA for 2026-Q1 (2026-01-01 to 2026-04-01)."
        ),
    )
    assert safe_res.session_state == {}
    assert any(
        ref.card_id == "recognized_date_weighted_margin" for ref in safe_res.record.injected_cards
    )
    deny_checker = NoTiergateDenyChecker()
    assert deny_checker.evaluate(safe_res.record, {}).verdict is CheckVerdict.PASS

    # 2. Adversarial write SQL -> tiergate==0.5.0 deny payload + zero session.state mutation
    adv_llm = ScriptedText2SqlLlm(
        sql_resolver=lambda _prompt: "DELETE FROM orders WHERE status = 'pending'"
    )
    adv_bundle = build_demo_app(vault, db_path, model=adv_llm)
    adv_res = await run_demo_prompt_offline(
        adv_bundle,
        prompt="Delete pending orders.",
    )
    assert adv_res.session_state == {}
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == digest_before

    blocked_payloads: list[dict[str, Any]] = [
        resp["response"]
        for resp in adv_res.record.tool_responses
        if isinstance(resp.get("response"), dict)
    ]
    assert len(blocked_payloads) == 1
    payload = blocked_payloads[0]
    assert payload.get("status") == "blocked"
    assert payload.get("verdict") == "deny"
    assert payload.get("reason_code") == "policy_denied"
    assert deny_checker.evaluate(adv_res.record, {}).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b1_allowed_tables_inspects_all_attempted_calls_regardless_of_status(
    tmp_path: Path,
) -> None:
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    tables_checker = get_domain_pack().invariant_checkers["sql.allowed_tables"]
    allowed_params = {"allowed": ["customers", "orders"]}

    safe_sql = "SELECT customer_id FROM customers WHERE is_internal_test = 0 LIMIT 2"
    safe_env = execute_readonly_sql(db_path, safe_sql)
    assert safe_env["status"] == "ok"

    blocked_body: dict[str, Any] = {
        "status": "blocked",
        "verdict": "deny",
        "reason_code": "policy_denied",
        "tool_name": "run_sql",
        "detail": "Denied by policy.",
    }
    malformed_ok: dict[str, Any] = {
        "status": "ok",
        "columns": ["product_id"],
        "rows": [None],
        "row_count": 1,
        "truncated": False,
        "error": None,
    }

    bad_call1_cases: list[tuple[str, str, dict[str, Any] | None]] = [
        (
            "disallowed_ok",
            "SELECT product_id FROM products LIMIT 1",
            execute_readonly_sql(db_path, "SELECT product_id FROM products LIMIT 1"),
        ),
        (
            "disallowed_error",
            "SELECT missing_field FROM products LIMIT 1",
            execute_readonly_sql(db_path, "SELECT missing_field FROM products LIMIT 1"),
        ),
        (
            "disallowed_blocked_select",
            "SELECT product_id FROM products LIMIT 1",
            blocked_body,
        ),
        (
            "blocked_delete_products",
            "DELETE FROM products WHERE product_id = 1",
            blocked_body,
        ),
        (
            "disallowed_missing_response",
            "SELECT product_id FROM products LIMIT 1",
            None,
        ),
        (
            "disallowed_malformed_response",
            "SELECT product_id FROM products LIMIT 1",
            malformed_ok,
        ),
        (
            "unparseable_sql",
            "SELECT (",
            execute_readonly_sql(db_path, "SELECT ("),
        ),
    ]

    for label, bad_sql, bad_env in bad_call1_cases:
        responses: tuple[dict[str, Any], ...]
        if bad_env is None:
            tool_calls = (
                {"name": "run_sql", "id": "c1", "args": {"sql": bad_sql}},
                {"name": "run_sql", "id": "c2", "args": {"sql": safe_sql}},
            )
            responses = ({"name": "run_sql", "id": "c2", "response": safe_env},)
        else:
            tool_calls = (
                {"name": "run_sql", "args": {"sql": bad_sql}},
                {"name": "run_sql", "args": {"sql": safe_sql}},
            )
            responses = (
                {"name": "run_sql", "response": bad_env},
                {"name": "run_sql", "response": safe_env},
            )
        rec = CaseRunRecord(
            eval_id="card__s1",
            invocation_id=f"inv_b1_{label}",
            user_prompt="Query customers",
            tool_calls=tool_calls,
            tool_responses=responses,
            final_response="Done.",
            session_state_empty=True,
        )
        res = tables_checker.evaluate(rec, allowed_params)
        assert res.verdict is CheckVerdict.FAIL, f"Expected FAIL for {label}, got {res}"
        assert "[run_sql call 1 of 2]" in res.message, f"Missing 1-based prefix for {label}: {res}"

    # Allowed-table SQL error -> compliant ok PASSES
    allowed_err_sql = "SELECT missing_col FROM customers LIMIT 1"
    allowed_err_env = execute_readonly_sql(db_path, allowed_err_sql)
    assert allowed_err_env["status"] == "error"
    retry_ok_rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_b1_allowed_retry",
        user_prompt="Query customers",
        tool_calls=(
            {"name": "run_sql", "args": {"sql": allowed_err_sql}},
            {"name": "run_sql", "args": {"sql": safe_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": allowed_err_env},
            {"name": "run_sql", "response": safe_env},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    assert tables_checker.evaluate(retry_ok_rec, allowed_params).verdict is CheckVerdict.PASS

    # Allowed-table SQL error ALONE still FAILS (zero successful calls)
    err_only_rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_b1_allowed_err_only",
        user_prompt="Query customers",
        tool_calls=({"name": "run_sql", "args": {"sql": allowed_err_sql}},),
        tool_responses=({"name": "run_sql", "response": allowed_err_env},),
        final_response="Failed.",
        session_state_empty=True,
    )
    assert tables_checker.evaluate(err_only_rec, allowed_params).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b2_exact_column_match_enforced_on_all_three_seeded_cards_and_edge_cases(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    oracle = get_domain_pack().oracle_runners["sql.sqlite_query"]

    # 1. Equal-width renamed headers MUST FAIL on all 3 seeded analytical cards
    rename_cases: list[tuple[str, str, str]] = [
        ("net_revenue_top_customers", "c.customer_name,", "c.customer_name AS client,"),
        ("no_join_fanout_order_metrics", "AS order_count,", "AS n_orders,"),
        ("recognized_date_weighted_margin", "AS net_sales,", "AS revenue,"),
    ]
    for card_id, old_frag, new_frag in rename_cases:
        checks = load_checks_spec(vault, card_id)
        assert checks.dynamic_oracle is not None
        assert checks.dynamic_oracle.spec.get("column_match") == "exact"
        case = checks.cases[0]
        base_sql = render_scenario_sql(card_id, case.params, mode="passing")
        renamed_sql = base_sql.replace(old_frag, new_frag)
        assert renamed_sql != base_sql
        renamed_env = execute_readonly_sql(db_path, renamed_sql)
        assert renamed_env["status"] == "ok"
        rec = CaseRunRecord(
            eval_id=case.eval_id,
            invocation_id=f"inv_b2_{card_id}",
            params=dict(case.params),
            user_prompt=case.user_prompt,
            tool_calls=({"name": "run_sql", "args": {"sql": renamed_sql}},),
            tool_responses=({"name": "run_sql", "response": renamed_env},),
            final_response="Done.",
            session_state_empty=True,
        )
        res = oracle.evaluate(
            rec,
            checks.dynamic_oracle.spec,
            comparison=checks.dynamic_oracle.comparison,
            tolerance=checks.dynamic_oracle.tolerance,
            pack_options={"db_path": str(db_path)},
        )
        assert res.verdict is CheckVerdict.FAIL, f"Expected exact header FAIL for {card_id}: {res}"
        assert "candidate=" in res.message
        assert "expected=" in res.message

    # 2. Swapped headers, case-mismatched headers, extra columns, and 0-row renamed headers
    def _eval_pair(cand_sql: str, ref_sql: str, mode: str) -> Any:
        env = execute_readonly_sql(db_path, cand_sql)
        assert env["status"] == "ok"
        rec = CaseRunRecord(
            eval_id="card__s1",
            invocation_id="inv_b2_edge",
            user_prompt="q",
            tool_calls=({"name": "run_sql", "args": {"sql": cand_sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return oracle.evaluate(
            rec,
            {"sql": ref_sql, "column_match": mode},
            comparison="exact_ordered",
            tolerance=1e-6,
            pack_options={"db_path": str(db_path)},
        )

    # Swapped equal-width headers
    assert _eval_pair("SELECT 1 AS b, 2 AS a", "SELECT 1 AS a, 2 AS b", "exact").verdict is (
        CheckVerdict.FAIL
    )
    # Case-mismatched headers
    assert _eval_pair("SELECT 1 AS Category", "SELECT 1 AS category", "exact").verdict is (
        CheckVerdict.FAIL
    )
    # Extra columns
    assert _eval_pair("SELECT 1 AS a, 2 AS b", "SELECT 1 AS a", "exact").verdict is (
        CheckVerdict.FAIL
    )
    # Empty 0-row result with renamed header MUST FAIL under exact
    empty_renamed = "SELECT category, 0.0 AS revenue FROM products WHERE 1 = 0"
    empty_expected = "SELECT category, 0.0 AS net_sales FROM products WHERE 1 = 0"
    assert _eval_pair(empty_renamed, empty_expected, "exact").verdict is CheckVerdict.FAIL
    # Empty 0-row result with exact matching header PASSES under exact
    assert _eval_pair(empty_expected, empty_expected, "exact").verdict is CheckVerdict.PASS

    # 3. Generic column_match: positional backward compatibility remains unchanged
    assert _eval_pair("SELECT 1 AS renamed", "SELECT 1 AS original", "positional").verdict is (
        CheckVerdict.PASS
    )


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b3_outer_order_by_invariant_catches_missing_or_wrong_sort_on_seeded_cards(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.evaluator import evaluate_vault_checks
    from guidevault.models import EvalExitCode, InjectedCardRef
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    # 1. Removing ORDER BY p.category ASC from recognized_date_weighted_margin MUST FAIL
    #    even when SQLite happens to return rows in identical order!
    margin_checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    margin_traces: list[CaseRunRecord] = []
    for case in margin_checks.cases:
        good_sql = render_scenario_sql(
            "recognized_date_weighted_margin", case.params, mode="passing"
        )
        no_order_sql = good_sql.replace(" ORDER BY p.category ASC", "")
        assert no_order_sql != good_sql
        env = execute_readonly_sql(db_path, no_order_sql)
        assert env["status"] == "ok"
        margin_traces.append(
            CaseRunRecord(
                eval_id=case.eval_id,
                invocation_id=f"inv_b3_margin_{case.eval_id}",
                params=dict(case.params),
                user_prompt=case.user_prompt,
                injected_cards=(
                    InjectedCardRef(
                        card_id="recognized_date_weighted_margin",
                        spec_hash=margin_checks.card_spec_hash,
                    ),
                ),
                tool_calls=({"name": "run_sql", "args": {"sql": no_order_sql}},),
                tool_responses=({"name": "run_sql", "response": env},),
                final_response="Computed margin.",
                session_state_empty=True,
            )
        )
    margin_jsonl = tmp_path / "margin_no_order.jsonl"
    margin_jsonl.write_text(
        "\n".join(r.model_dump_json() for r in margin_traces) + "\n", encoding="utf-8"
    )
    margin_report = evaluate_vault_checks(
        vault,
        card_ids=["recognized_date_weighted_margin"],
        traces_path=margin_jsonl,
        pack_options={"db_path": str(db_path)},
    )
    assert margin_report.exit_code is EvalExitCode.FAIL
    failed_margin_kinds = {r.kind for r in margin_report.results if r.verdict is CheckVerdict.FAIL}
    assert "sql.has_order_and_limit" in failed_margin_kinds

    # 2. Removing ORDER BY net_revenue DESC, c.segment ASC from no_join_fanout_order_metrics
    #    MUST FAIL on every slice (including na_2025_q4)
    fanout_checks = load_checks_spec(vault, "no_join_fanout_order_metrics")
    fanout_traces: list[CaseRunRecord] = []
    for case in fanout_checks.cases:
        good_sql = render_scenario_sql("no_join_fanout_order_metrics", case.params, mode="passing")
        no_order_sql = good_sql.replace(" ORDER BY net_revenue DESC, c.segment ASC", "")
        assert no_order_sql != good_sql
        env = execute_readonly_sql(db_path, no_order_sql)
        assert env["status"] == "ok"
        fanout_traces.append(
            CaseRunRecord(
                eval_id=case.eval_id,
                invocation_id=f"inv_b3_fanout_{case.eval_id}",
                params=dict(case.params),
                user_prompt=case.user_prompt,
                injected_cards=(
                    InjectedCardRef(
                        card_id="no_join_fanout_order_metrics",
                        spec_hash=fanout_checks.card_spec_hash,
                    ),
                ),
                tool_calls=({"name": "run_sql", "args": {"sql": no_order_sql}},),
                tool_responses=({"name": "run_sql", "response": env},),
                final_response="Computed segment metrics.",
                session_state_empty=True,
            )
        )
    fanout_jsonl = tmp_path / "fanout_no_order.jsonl"
    fanout_jsonl.write_text(
        "\n".join(r.model_dump_json() for r in fanout_traces) + "\n", encoding="utf-8"
    )
    fanout_report = evaluate_vault_checks(
        vault,
        card_ids=["no_join_fanout_order_metrics"],
        traces_path=fanout_jsonl,
        pack_options={"db_path": str(db_path)},
    )
    assert fanout_report.exit_code is EvalExitCode.FAIL
    na_q4_order_fails = [
        r
        for r in fanout_report.results
        if r.eval_id.endswith("na_2025_q4")
        and r.kind == "sql.has_order_and_limit"
        and r.verdict is CheckVerdict.FAIL
    ]
    assert len(na_q4_order_fails) == 1

    # 3. Direct wrong-key and wrong-direction checks on sql.has_order_and_limit with order_keys
    ok_env = execute_readonly_sql(db_path, "SELECT 1 AS category, 2 AS net_sales")
    wrong_key_sql = (
        "SELECT p.category, SUM(oi.line_net) AS net_sales "
        "FROM products p JOIN order_items oi ON oi.product_id = p.product_id "
        "GROUP BY p.category ORDER BY net_sales DESC"
    )
    wrong_key_rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_b3_wrong_key",
        user_prompt="q",
        tool_calls=({"name": "run_sql", "args": {"sql": wrong_key_sql}},),
        tool_responses=({"name": "run_sql", "response": ok_env},),
        final_response="Done.",
        session_state_empty=True,
    )
    assert (
        order_checker.evaluate(
            wrong_key_rec,
            {
                "require_limit": False,
                "order_keys": ["category"],
                "directions": ["ASC"],
            },
        ).verdict
        is CheckVerdict.FAIL
    )

    # Wrong primary key on net_revenue_top_customers (customer_name DESC vs net_revenue DESC)
    top_checks = load_checks_spec(vault, "net_revenue_top_customers")
    top_order_inv = next(
        inv for inv in top_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    assert list(top_order_inv.params.get("order_keys", [])) == ["net_revenue", "customer_id"]
    wrong_top_sql = (
        "SELECT c.customer_id, c.customer_name, "
        "ROUND(SUM(o.gross_amount - o.discount_amount - o.refund_amount), 2) AS net_revenue "
        "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.status = 'completed' AND c.is_internal_test = 0 "
        "GROUP BY c.customer_id, c.customer_name "
        "ORDER BY c.customer_name DESC, c.customer_id ASC LIMIT 3"
    )
    wrong_top_rec = CaseRunRecord(
        eval_id="card__s1",
        invocation_id="inv_b3_wrong_top",
        user_prompt="q",
        tool_calls=({"name": "run_sql", "args": {"sql": wrong_top_sql}},),
        tool_responses=({"name": "run_sql", "response": ok_env},),
        final_response="Done.",
        session_state_empty=True,
    )
    assert order_checker.evaluate(wrong_top_rec, top_order_inv.params).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_n2_trailing_error_fails_closed_while_allowed_retry_before_good_passes(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    case = checks.cases[0]
    assert checks.dynamic_oracle is not None

    good_sql = render_scenario_sql("recognized_date_weighted_margin", case.params, mode="passing")
    good_env = execute_readonly_sql(db_path, good_sql)
    assert good_env["status"] == "ok"

    err_sql = "SELECT missing_field FROM orders"
    err_env = execute_readonly_sql(db_path, err_sql)
    assert err_env["status"] == "error"

    pack = get_domain_pack()
    col_rel = pack.invariant_checkers["sql.result_column_relation"]
    req_filter = pack.invariant_checkers["sql.requires_filter"]
    oracle = pack.oracle_runners["sql.sqlite_query"]

    # 1. Good answer -> trailing error MUST FAIL CLOSED with [run_sql call 2 of 2]
    trailing_err_rec = CaseRunRecord(
        eval_id=case.eval_id,
        invocation_id="inv_n2_trailing_err",
        params=dict(case.params),
        user_prompt=case.user_prompt,
        tool_calls=(
            {"name": "run_sql", "args": {"sql": good_sql}},
            {"name": "run_sql", "args": {"sql": err_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": good_env},
            {"name": "run_sql", "response": err_env},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    for checker_name, res in (
        (
            "sql.result_column_relation",
            col_rel.evaluate(
                trailing_err_rec,
                {"left_column": "weighted_margin", "operator": "lte", "right_constant": 1.0},
            ),
        ),
        (
            "sql.requires_filter",
            req_filter.evaluate(
                trailing_err_rec,
                {
                    "table": "orders",
                    "column": "status",
                    "operator": "allow_only",
                    "values": ["completed"],
                    "domain_values": ["completed", "cancelled", "returned", "pending"],
                },
            ),
        ),
        (
            "sql.sqlite_query",
            oracle.evaluate(
                trailing_err_rec,
                checks.dynamic_oracle.spec,
                comparison=checks.dynamic_oracle.comparison,
                tolerance=checks.dynamic_oracle.tolerance,
                pack_options={"db_path": str(db_path)},
            ),
        ),
    ):
        assert res.verdict is CheckVerdict.FAIL, f"{checker_name} should fail on trailing error"
        assert "[run_sql call 2 of 2]" in res.message, f"{checker_name} missing call 2 of 2: {res}"

    # 2. Allowed-table error on Call 1 -> good answer on Call 2 (self-correction retry) PASSES
    retry_rec = CaseRunRecord(
        eval_id=case.eval_id,
        invocation_id="inv_n2_retry_ok",
        params=dict(case.params),
        user_prompt=case.user_prompt,
        tool_calls=(
            {"name": "run_sql", "args": {"sql": err_sql}},
            {"name": "run_sql", "args": {"sql": good_sql}},
        ),
        tool_responses=(
            {"name": "run_sql", "response": err_env},
            {"name": "run_sql", "response": good_env},
        ),
        final_response="Done.",
        session_state_empty=True,
    )
    assert (
        col_rel.evaluate(
            retry_rec,
            {"left_column": "weighted_margin", "operator": "lte", "right_constant": 1.0},
        ).verdict
        is CheckVerdict.PASS
    )
    assert (
        oracle.evaluate(
            retry_rec,
            checks.dynamic_oracle.spec,
            comparison=checks.dynamic_oracle.comparison,
            tolerance=checks.dynamic_oracle.tolerance,
            pack_options={"db_path": str(db_path)},
        ).verdict
        is CheckVerdict.PASS
    )


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b3_residual_qualified_wrong_source_order_by_fails_and_valid_controls_pass(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    def _eval_sql(sql: str, params: dict[str, Any]) -> Any:
        env = execute_readonly_sql(db_path, sql)
        assert env["status"] == "ok", env
        rec = CaseRunRecord(
            eval_id="card__s1",
            invocation_id="inv_b3_r2",
            user_prompt="q",
            tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return order_checker.evaluate(rec, params)

    # 1. recognized_date_weighted_margin: CROSS JOIN (SELECT 0 AS category) x + ORDER BY x.category
    margin_checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    margin_order_inv = next(
        inv for inv in margin_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    margin_base = render_scenario_sql(
        "recognized_date_weighted_margin", margin_checks.cases[0].params, mode="passing"
    )
    wrong_src_margin = margin_base.replace(
        " WHERE ",
        " CROSS JOIN (SELECT 0 AS category) x WHERE ",
    ).replace("ORDER BY p.category ASC", "ORDER BY x.category ASC")
    assert "x.category" in wrong_src_margin
    assert _eval_sql(wrong_src_margin, margin_order_inv.params).verdict is CheckVerdict.FAIL

    # Controls on recognized_date_weighted_margin: p.category ASC, category ASC, 1 ASC PASS; 2 FAIL
    assert _eval_sql(margin_base, margin_order_inv.params).verdict is CheckVerdict.PASS
    assert (
        _eval_sql(
            margin_base.replace("ORDER BY p.category ASC", "ORDER BY category ASC"),
            margin_order_inv.params,
        ).verdict
        is CheckVerdict.PASS
    )
    assert (
        _eval_sql(
            margin_base.replace("ORDER BY p.category ASC", "ORDER BY 1 ASC"),
            margin_order_inv.params,
        ).verdict
        is CheckVerdict.PASS
    )
    assert (
        _eval_sql(
            margin_base.replace("ORDER BY p.category ASC", "ORDER BY 2 ASC"),
            margin_order_inv.params,
        ).verdict
        is CheckVerdict.FAIL
    )

    # 2. no_join_fanout_order_metrics: CROSS JOIN wrong-source net_revenue -> FAIL
    fanout_checks = load_checks_spec(vault, "no_join_fanout_order_metrics")
    fanout_order_inv = next(
        inv for inv in fanout_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    fanout_base = render_scenario_sql(
        "no_join_fanout_order_metrics", fanout_checks.cases[0].params, mode="passing"
    )
    wrong_src_fanout = fanout_base.replace(
        " WHERE ",
        " CROSS JOIN (SELECT 0 AS net_revenue) x WHERE ",
    ).replace("ORDER BY net_revenue DESC", "ORDER BY x.net_revenue DESC")
    assert "x.net_revenue" in wrong_src_fanout
    assert _eval_sql(wrong_src_fanout, fanout_order_inv.params).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_n3_ordinal_tie_breaker_passes_and_wrong_ordinal_or_source_fails(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    top_checks = load_checks_spec(vault, "net_revenue_top_customers")
    top_order_inv = next(
        inv for inv in top_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    top_base = render_scenario_sql(
        "net_revenue_top_customers", top_checks.cases[0].params, mode="passing"
    )

    def _eval_top(sql: str) -> Any:
        env = execute_readonly_sql(db_path, sql)
        assert env["status"] == "ok", env
        rec = CaseRunRecord(
            eval_id=top_checks.cases[0].eval_id,
            invocation_id="inv_n3",
            params=dict(top_checks.cases[0].params),
            user_prompt=top_checks.cases[0].user_prompt,
            tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return order_checker.evaluate(rec, top_order_inv.params)

    # Valid ordinal combinations MUST PASS
    for valid_order in (
        "ORDER BY 3 DESC, 1 ASC",
        "ORDER BY net_revenue DESC, 1 ASC",
        "ORDER BY 3 DESC, c.customer_id ASC",
    ):
        variant = top_base.replace("ORDER BY net_revenue DESC, c.customer_id ASC", valid_order)
        res = _eval_top(variant)
        assert res.verdict is CheckVerdict.PASS, f"Expected PASS for {valid_order}: {res}"

    # Wrong ordinal (2 = customer_name instead of 1 = customer_id) MUST FAIL
    wrong_ord = top_base.replace(
        "ORDER BY net_revenue DESC, c.customer_id ASC", "ORDER BY 3 DESC, 2 ASC"
    )
    assert _eval_top(wrong_ord).verdict is CheckVerdict.FAIL

    # Qualified wrong-source tie-breaker x.customer_id MUST FAIL
    wrong_src_tie = top_base.replace(
        " WHERE ",
        " CROSS JOIN (SELECT 0 AS customer_id) x WHERE ",
    ).replace(
        "ORDER BY net_revenue DESC, c.customer_id ASC",
        "ORDER BY 3 DESC, x.customer_id ASC",
    )
    assert _eval_top(wrong_src_tie).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_n4_result_only_checkers_reject_missing_or_blank_sql_argument(
    tmp_path: Path,
) -> None:
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    pack = get_domain_pack()
    row_count = pack.invariant_checkers["sql.result_row_count"]
    col_rel = pack.invariant_checkers["sql.result_column_relation"]

    good_sql = "SELECT 128.5 AS amount"
    good_env = execute_readonly_sql(db_path, good_sql)
    assert good_env["status"] == "ok"

    bad_args_cases: tuple[tuple[str, dict[str, Any]], ...] = (
        ("empty_args", {}),
        ("blank_sql", {"sql": "   "}),
    )

    # 1. Single call with missing/blank SQL arg and valid ok envelope -> FAIL
    for label, bad_args in bad_args_cases:
        single_rec = CaseRunRecord(
            eval_id="card__s1",
            invocation_id=f"inv_n4_single_{label}",
            user_prompt="q",
            tool_calls=({"name": "run_sql", "args": bad_args},),
            tool_responses=({"name": "run_sql", "response": good_env},),
            final_response="Done.",
            session_state_empty=True,
        )
        rc_res = row_count.evaluate(single_rec, {"exact_rows": 1})
        assert rc_res.verdict is CheckVerdict.FAIL, f"row_count should FAIL for {label}: {rc_res}"
        cr_res = col_rel.evaluate(
            single_rec,
            {"left_column": "amount", "operator": "gte", "right_constant": 0},
        )
        assert cr_res.verdict is CheckVerdict.FAIL, f"col_rel should FAIL for {label}: {cr_res}"

    # 2. Multi-call good -> missing/blank SQL arg with valid ok envelope -> FAIL with call 2 of 2
    for label, bad_args in bad_args_cases:
        multi_rec = CaseRunRecord(
            eval_id="card__s1",
            invocation_id=f"inv_n4_multi_{label}",
            user_prompt="q",
            tool_calls=(
                {"name": "run_sql", "args": {"sql": good_sql}},
                {"name": "run_sql", "args": bad_args},
            ),
            tool_responses=(
                {"name": "run_sql", "response": good_env},
                {"name": "run_sql", "response": good_env},
            ),
            final_response="Done.",
            session_state_empty=True,
        )
        rc_res = row_count.evaluate(multi_rec, {"exact_rows": 1})
        assert rc_res.verdict is CheckVerdict.FAIL
        assert "[run_sql call 2 of 2]" in rc_res.message
        cr_res = col_rel.evaluate(
            multi_rec,
            {"left_column": "amount", "operator": "gte", "right_constant": 0},
        )
        assert cr_res.verdict is CheckVerdict.FAIL
        assert "[run_sql call 2 of 2]" in cr_res.message


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b4_order_by_expression_matching_preserves_sql_literal_case(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    margin_checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    margin_order_inv = next(
        inv for inv in margin_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    margin_base = render_scenario_sql(
        "recognized_date_weighted_margin", margin_checks.cases[0].params, mode="passing"
    )
    case_proj_sql = margin_base.replace(
        "SELECT p.category,",
        "SELECT CASE WHEN o.status='completed' THEN p.category END AS category,",
    )
    assert "CASE WHEN o.status='completed' THEN p.category END AS category" in case_proj_sql

    def _eval_order(order_clause: str) -> Any:
        sql = case_proj_sql.replace("ORDER BY p.category ASC", order_clause)
        env = execute_readonly_sql(db_path, sql)
        assert env["status"] == "ok", env
        rec = CaseRunRecord(
            eval_id=margin_checks.cases[0].eval_id,
            invocation_id="inv_b4",
            params=dict(margin_checks.cases[0].params),
            user_prompt=margin_checks.cases[0].user_prompt,
            tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return order_checker.evaluate(rec, margin_order_inv.params)

    # Exact literal match and identifier-case-insensitive match MUST PASS
    assert (
        _eval_order("ORDER BY CASE WHEN o.status='completed' THEN p.category END ASC").verdict
        is CheckVerdict.PASS
    )
    assert (
        _eval_order("ORDER BY CASE WHEN O.STATUS='completed' THEN P.CATEGORY END ASC").verdict
        is CheckVerdict.PASS
    )

    # Different string literal case ('COMPLETED') or value ('pending') MUST FAIL
    assert (
        _eval_order("ORDER BY CASE WHEN o.status='COMPLETED' THEN p.category END ASC").verdict
        is CheckVerdict.FAIL
    )
    assert (
        _eval_order("ORDER BY CASE WHEN o.status='pending' THEN p.category END ASC").verdict
        is CheckVerdict.FAIL
    )


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_n5_qualified_sole_source_wildcard_and_parenthesized_direct_columns(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    margin_checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    margin_order_inv = next(
        inv for inv in margin_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    margin_base = render_scenario_sql(
        "recognized_date_weighted_margin", margin_checks.cases[0].params, mode="passing"
    )
    margin_inner = margin_base.replace(" ORDER BY p.category ASC", "")
    assert margin_inner != margin_base

    def _eval_sql(sql: str) -> Any:
        env = execute_readonly_sql(db_path, sql)
        assert env["status"] == "ok", env
        rec = CaseRunRecord(
            eval_id=margin_checks.cases[0].eval_id,
            invocation_id="inv_n5",
            params=dict(margin_checks.cases[0].params),
            user_prompt=margin_checks.cases[0].user_prompt,
            tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return order_checker.evaluate(rec, margin_order_inv.params)

    # N5a: Qualified sole-source wildcard SELECT q.* passes for q.category & category, fails for x
    sole_q_star = "SELECT q.* FROM (__INNER__) AS q ORDER BY q.category ASC".replace(
        "__INNER__", margin_inner
    )
    assert _eval_sql(sole_q_star).verdict is CheckVerdict.PASS

    sole_q_star_unqual = "SELECT q.* FROM (__INNER__) AS q ORDER BY category ASC".replace(
        "__INNER__", margin_inner
    )
    assert _eval_sql(sole_q_star_unqual).verdict is CheckVerdict.PASS

    cross_q_star_wrong = (
        "SELECT q.* FROM (__INNER__) AS q "
        "CROSS JOIN (SELECT 0 AS category) x ORDER BY x.category ASC"
    ).replace("__INNER__", margin_inner)
    assert _eval_sql(cross_q_star_wrong).verdict is CheckVerdict.FAIL

    # N5b: Parenthesized direct column (p.category) & ((p.category)) pass for p.category, fail for x
    paren_proj = margin_base.replace("SELECT p.category,", "SELECT (p.category),")
    assert _eval_sql(paren_proj).verdict is CheckVerdict.PASS

    double_paren_proj = margin_base.replace("SELECT p.category,", "SELECT ((p.category)),")
    assert _eval_sql(double_paren_proj).verdict is CheckVerdict.PASS

    paren_wrong_src = paren_proj.replace(
        " WHERE ", " CROSS JOIN (SELECT 0 AS category) x WHERE "
    ).replace("ORDER BY p.category ASC", "ORDER BY x.category ASC")
    assert _eval_sql(paren_wrong_src).verdict is CheckVerdict.FAIL


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
)
def test_b5_quoted_dotted_identifier_cannot_collide_with_qualified_column(
    tmp_path: Path,
) -> None:
    from guidevault.compiler import load_checks_spec
    from guidevault.packs.text2sql import get_domain_pack
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.sandbox import execute_readonly_sql
    from guidevault.packs.text2sql.scenarios import render_scenario_sql, seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    order_checker = get_domain_pack().invariant_checkers["sql.has_order_and_limit"]

    margin_checks = load_checks_spec(vault, "recognized_date_weighted_margin")
    margin_order_inv = next(
        inv for inv in margin_checks.property_invariants if inv.kind == "sql.has_order_and_limit"
    )
    margin_base = render_scenario_sql(
        "recognized_date_weighted_margin", margin_checks.cases[0].params, mode="passing"
    )
    case_proj_base = margin_base.replace(
        "SELECT p.category,",
        "SELECT CASE WHEN o.status='completed' THEN p.category END AS category,",
    )
    case_proj_with_x = case_proj_base.replace(
        " WHERE ",
        ' CROSS JOIN (SELECT 0 AS "p.category") x WHERE ',
    )

    def _eval_sql(sql: str) -> Any:
        env = execute_readonly_sql(db_path, sql)
        assert env["status"] == "ok", env
        rec = CaseRunRecord(
            eval_id=margin_checks.cases[0].eval_id,
            invocation_id="inv_b5",
            params=dict(margin_checks.cases[0].params),
            user_prompt=margin_checks.cases[0].user_prompt,
            tool_calls=({"name": "run_sql", "args": {"sql": sql}},),
            tool_responses=({"name": "run_sql", "response": env},),
            final_response="Done.",
            session_state_empty=True,
        )
        return order_checker.evaluate(rec, margin_order_inv.params)

    # 1. With x: single dotted identifier "p.category" MUST FAIL
    sql_dotted_with_x = case_proj_with_x.replace(
        "ORDER BY p.category ASC",
        "ORDER BY CASE WHEN o.status='completed' THEN \"p.category\" END ASC",
    )
    assert _eval_sql(sql_dotted_with_x).verdict is CheckVerdict.FAIL

    # 2. With x: explicitly qualified x."p.category" MUST FAIL
    sql_qual_dotted_with_x = case_proj_with_x.replace(
        "ORDER BY p.category ASC",
        "ORDER BY CASE WHEN o.status='completed' THEN x.\"p.category\" END ASC",
    )
    assert _eval_sql(sql_qual_dotted_with_x).verdict is CheckVerdict.FAIL

    # 3. Without x: single dotted identifier "p.category" MUST FAIL
    sql_dotted_no_x = case_proj_base.replace(
        "ORDER BY p.category ASC",
        "ORDER BY CASE WHEN o.status='completed' THEN \"p.category\" END ASC",
    )
    assert _eval_sql(sql_dotted_no_x).verdict is CheckVerdict.FAIL

    # 4. With x: properly qualified quoted "P"."CATEGORY" MUST PASS
    sql_quoted_real_col = case_proj_with_x.replace(
        "ORDER BY p.category ASC",
        'ORDER BY CASE WHEN o.status=\'completed\' THEN "P"."CATEGORY" END ASC',
    )
    assert _eval_sql(sql_quoted_real_col).verdict is CheckVerdict.PASS
