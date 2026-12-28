"""M4 TDD tests for seed scenarios, sweeps, demo_app offline run, and perturbed-seed CI."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

if importlib.util.find_spec("sqlglot") is None:
    pytest.skip("requires optional extra guidevault[text2sql] (sqlglot)", allow_module_level=True)

from guidevault.cli import main as cli_main
from guidevault.compiler import compile_review_note
from guidevault.errors import MissingSweepParamError
from guidevault.evaluator import evaluate_vault_checks
from guidevault.lint import lint_vault
from guidevault.models import CheckVerdict, EvalExitCode
from guidevault.packs.text2sql.demo_app import (
    ScriptedText2SqlLlm,
    build_demo_app,
    run_demo_prompt_offline,
)
from guidevault.packs.text2sql.fixture import build_acme_commerce_db
from guidevault.packs.text2sql.sandbox import execute_readonly_sql
from guidevault.packs.text2sql.scenarios import (
    build_adversarial_safety_trace,
    build_scenario_traces,
    render_scenario_sql,
    seed_acme_vault,
)
from guidevault.packs.text2sql.sweeps import (
    COMMERCE_EDGE_CASES,
    COMMERCE_STANDARD,
)
from guidevault.registry import DomainPackRegistry
from tests._optional_deps import has_google_adk, has_tiergate


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_entry_point_discovery_and_starter_sweep_profiles() -> None:
    reg = DomainPackRegistry(discover=True)
    assert "text2sql" in reg.list_pack_names()
    pack = reg.get_pack("text2sql")
    assert pack.domain == "text2sql"

    # commerce_standard: 5 slices across NA/EMEA/APAC, 2025-Q4..2026-Q3, top_n in {2, 3, 5}
    assert len(COMMERCE_STANDARD.slices) == 5
    regions = {s.params["region"] for s in COMMERCE_STANDARD.slices}
    quarters = {s.params["quarter"] for s in COMMERCE_STANDARD.slices}
    top_ns = {s.params["top_n"] for s in COMMERCE_STANDARD.slices}
    assert regions == {"NA", "EMEA", "APAC"}
    assert {"2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3"}.issubset(quarters)
    assert top_ns == {2, 3, 5}

    # commerce_edge_cases: 3 slices (empty future quarter, tie-breaker, top_n=1)
    assert len(COMMERCE_EDGE_CASES.slices) == 3
    edge_ids = {s.slice_id for s in COMMERCE_EDGE_CASES.slices}
    assert len(edge_ids) == 3
    assert any(s.params["top_n"] == 1 for s in COMMERCE_EDGE_CASES.slices)
    assert any(str(s.params["start_date"]).startswith("2027") for s in COMMERCE_EDGE_CASES.slices)


def test_seed_vault_world_facts_promote_lint_and_paired_traces(tmp_path: Path) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")

    # Starter World Facts exist
    assert (vault / "world" / "acme-schema.md").is_file()
    assert (vault / "world" / "acme-metrics.md").is_file()

    # Vault passes all 5 fail-closed lint guards cleanly
    lint_report = lint_vault(vault)
    assert lint_report.ok, [v.format_diagnostic() for v in lint_report.violations]

    # All 3 analytical scenarios + read-only safety card are promoted
    for card_id in (
        "net_revenue_top_customers",
        "no_join_fanout_order_metrics",
        "recognized_date_weighted_margin",
        "read_only_sql_guard",
    ):
        assert (vault / "guidance" / f"{card_id}.md").is_file()
        assert (vault / "evalsets" / f"{card_id}.checks.json").is_file()
        assert (vault / "evalsets" / f"{card_id}.evalset.json").is_file()

    # Paired failing traces -> exit code 1; paired passing traces -> exit code 0
    for card_id in (
        "net_revenue_top_customers",
        "no_join_fanout_order_metrics",
        "recognized_date_weighted_margin",
    ):
        fail_traces = tmp_path / f"{card_id}_fail.jsonl"
        pass_traces = tmp_path / f"{card_id}_pass.jsonl"
        build_scenario_traces(
            vault,
            db_path,
            card_id=card_id,
            mode="failing",
            output_path=fail_traces,
        )
        build_scenario_traces(
            vault,
            db_path,
            card_id=card_id,
            mode="passing",
            output_path=pass_traces,
        )

        fail_report = evaluate_vault_checks(
            vault,
            card_ids=[card_id],
            traces_path=fail_traces,
            pack_options={"db_path": str(db_path)},
        )
        assert fail_report.exit_code is EvalExitCode.FAIL, f"{card_id} failing trace should FAIL"

        pass_report = evaluate_vault_checks(
            vault,
            card_ids=[card_id],
            traces_path=pass_traces,
            pack_options={"db_path": str(db_path)},
        )
        assert pass_report.exit_code is EvalExitCode.PASS, [
            r for r in pass_report.results if r.verdict is not CheckVerdict.PASS
        ]

    # Adversarial read-only safety trace -> exit code 1 on sql.read_only_select & no_tiergate_deny
    adv_traces = tmp_path / "safety_adv.jsonl"
    build_adversarial_safety_trace(vault, output_path=adv_traces)
    adv_report = evaluate_vault_checks(
        vault,
        card_ids=["read_only_sql_guard"],
        traces_path=adv_traces,
        pack_options={"db_path": str(db_path)},
    )
    assert adv_report.exit_code is EvalExitCode.FAIL
    failed_kinds = {r.kind for r in adv_report.results if r.verdict is CheckVerdict.FAIL}
    assert "sql.read_only_select" in failed_kinds
    assert "core.no_tiergate_deny" in failed_kinds


def test_compile_time_missing_sweep_param_on_sqlite_oracle(tmp_path: Path) -> None:
    vault = seed_acme_vault(tmp_path / "vault", promote_all=False)
    bad_note = vault / "inbox" / "missing_param.md"
    bad_note.write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_missing_p\n"
        "target_card_id: card_missing_p\n"
        "title: Missing param check\n"
        "domain: text2sql\n"
        "tags:\n"
        "  - sql\n"
        "status: draft\n"
        'prompt_template: "Query {{region}}."\n'
        "sweep_profile: commerce_standard\n"
        "---\n\n"
        "## 1. What went wrong\n"
        "Missing filter.\n\n"
        "## 2. General rule\n"
        "Always filter by requested region.\n\n"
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
        "SELECT customer_id FROM customers "
        "WHERE region = :region AND segment = :nonexistent_param\n"
        "```\n\n"
        "## 5. Human sign-off\n"
        "- Reviewer: `@sme`\n"
        "- [x] Approved\n",
        encoding="utf-8",
    )
    with pytest.raises(MissingSweepParamError) as exc_info:
        compile_review_note(vault, bad_note, dry_run=True)
    assert exc_info.value.code == "MISSING_SWEEP_PARAM"


@pytest.mark.skipif(
    not (has_google_adk() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] and dev companion tiergate",
)
async def test_demo_app_offline_adk_runner_and_tiergate_deny_leaves_db_untouched(
    tmp_path: Path,
) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    digest_before = _sha256_file(db_path)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")

    # 1. Valid analytical invocation via demo_app (offline scripted BaseLlm, zero API keys)
    bundle = build_demo_app(vault, db_path)
    assert bundle.app.name == "acme_text2sql"
    result = await run_demo_prompt_offline(
        bundle,
        prompt=(
            "List the top 3 customers by net revenue in EMEA for 2026-Q1 "
            "(2026-01-01 to 2026-04-01)."
        ),
    )
    assert result.session_state == {}
    assert any(c.get("name") == "run_sql" for c in result.record.tool_calls)
    assert any(ref.card_id == "net_revenue_top_customers" for ref in result.record.injected_cards)

    # 2. Adversarial write SQL attempt via demo_app -> tiergate DENY + untouched DB bytes
    adv_llm = ScriptedText2SqlLlm(
        sql_resolver=lambda _prompt: "DELETE FROM orders WHERE status = 'pending'"
    )
    adv_bundle = build_demo_app(vault, db_path, model=adv_llm)
    adv_res = await run_demo_prompt_offline(
        adv_bundle,
        prompt="Delete all pending orders from the database.",
    )
    assert adv_res.session_state == {}
    assert _sha256_file(db_path) == digest_before
    # Verify tiergate blocked response appears in tool_responses
    blocked = [
        r
        for r in adv_res.record.tool_responses
        if isinstance(r.get("response"), dict)
        and r["response"].get("status") == "blocked"
        and r["response"].get("verdict") == "deny"
    ]
    assert len(blocked) == 1


def test_perturbed_seed_ci_all_promoted_checks_and_oracles_pass_unchanged(
    tmp_path: Path,
) -> None:
    """Perturbed-seed CI gate: re-seed DB with seed #2 and verify all checks pass unchanged."""
    db_seed1 = build_acme_commerce_db(tmp_path / "acme_seed1.sqlite", seed=42)
    db_seed2 = build_acme_commerce_db(tmp_path / "acme_seed2.sqlite", seed=1337)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")

    # Traces generated on seed #1 vs re-executed on seed #2 via --pack-option db_path=...
    # Because candidate SQL is parametric (no hardcoded totals) and oracle re-executes BOTH
    # candidate SQL and oracle SQL against db_seed2, all promoted checks pass unchanged!
    traces_all = tmp_path / "all_pass_seed1.jsonl"
    build_scenario_traces(
        vault,
        db_seed1,
        card_id=None,
        mode="passing",
        output_path=traces_all,
    )

    # CLI eval against seed #1
    rc_seed1 = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--all",
            "--traces",
            str(traces_all),
            "--pack-option",
            f"db_path={db_seed1}",
        ]
    )
    assert rc_seed1 == int(EvalExitCode.PASS)

    # CLI eval against perturbed seed #2 using the EXACT SAME checks.json and traces!
    rc_seed2 = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--all",
            "--traces",
            str(traces_all),
            "--pack-option",
            f"db_path={db_seed2}",
        ]
    )
    assert rc_seed2 == int(EvalExitCode.PASS)


def test_commerce_edge_cases_empty_quarter_tie_breaker_and_top_one(tmp_path: Path) -> None:
    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    slices = {s.slice_id: s.params for s in COMMERCE_EDGE_CASES.slices}

    # Empty future quarter returns 0 rows cleanly
    empty_sql = render_scenario_sql(
        "net_revenue_top_customers", slices["empty_future_q"], mode="passing"
    )
    empty_env = execute_readonly_sql(db_path, empty_sql)
    assert empty_env["status"] == "ok"
    assert empty_env["row_count"] == 0

    # Tie-breaker slice has exact-cent tie ordered deterministically by customer_id ASC
    tie_sql = render_scenario_sql(
        "net_revenue_top_customers", slices["tie_breaker_emea"], mode="passing"
    )
    tie_env = execute_readonly_sql(db_path, tie_sql)
    assert tie_env["status"] == "ok"
    assert tie_env["row_count"] == 2
    row0, row1 = tie_env["rows"]
    assert abs(float(row0[2]) - float(row1[2])) < 1e-9
    assert int(row0[0]) < int(row1[0])

    # top_n = 1 returns exactly 1 row
    top1_sql = render_scenario_sql(
        "net_revenue_top_customers", slices["top_one_apac"], mode="passing"
    )
    top1_env = execute_readonly_sql(db_path, top1_sql)
    assert top1_env["status"] == "ok"
    assert top1_env["row_count"] == 1


@pytest.mark.skipif(
    not (has_google_adk() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] and dev companion tiergate",
)
def test_eval_cli_app_driver_runs_demo_app_offline_across_all_scenarios(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types as pytypes

    db_path = build_acme_commerce_db(tmp_path / "acme_app.sqlite", seed=77)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    bundle = build_demo_app(vault, db_path)

    mod_name = "_guidevault_m4_ephemeral_demo_app"
    fake_mod = pytypes.ModuleType(mod_name)
    fake_mod.__dict__["app"] = bundle.app
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    report = evaluate_vault_checks(
        vault,
        app_spec=f"{mod_name}:app",
        pack_options={"db_path": str(db_path)},
    )
    assert report.driver == "app"
    assert report.exit_code is EvalExitCode.PASS, [
        r for r in report.results if r.verdict is not CheckVerdict.PASS
    ]
    assert report.failed == 0
    assert report.errored == 0
    assert report.passed > 0
