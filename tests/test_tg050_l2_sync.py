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


def test_version_0_1_1_and_tiergate_0_5_0() -> None:
    assert guidevault.__version__ == "0.1.1"
    assert importlib.metadata.version("tiergate") == "0.5.0"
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
    assert "call 1 of 2" in tbl_res.message
    assert "products" in tbl_res.message


@pytest.mark.skipif(
    importlib.util.find_spec("sqlglot") is None,
    reason="requires optional extra guidevault[text2sql] (sqlglot)",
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
