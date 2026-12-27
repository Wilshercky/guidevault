"""Tests for the 5 fail-closed guidevault lint guards and CLI commands."""

from __future__ import annotations

from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.lint import lint_vault
from guidevault.models import ApprovalAction, EvalExitCode
from guidevault.vault import append_approval, init_vault, load_guidance_cards


def _write_valid_card(
    vault: Path,
    filename: str,
    *,
    card_id: str,
    status: str = "draft",
    body: str = "Always exclude refunded orders when computing net revenue.\n",
    extra_frontmatter: str = "",
) -> Path:
    path = vault / "guidance" / filename
    path.write_text(
        "---\n"
        f"id: {card_id}\n"
        "title: Parametric Revenue Rule\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        f"status: {status}\n"
        f"{extra_frontmatter}"
        "---\n"
        f"{body}",
        encoding="utf-8",
    )
    return path


def _approve_card(vault: Path, card_id: str) -> None:
    card = next(c for c in load_guidance_cards(vault) if c.id == card_id)
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_reviewer",
        action=ApprovalAction.APPROVE,
        note="approved in test",
    )


def test_lint_passes_on_clean_parametric_vault(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_valid_card(
        vault,
        "net_revenue.md",
        card_id="card_net_rev",
        status="active",
        body=(
            "1. Join orders with customers on customer_id.\n"
            "2. Exclude rows where status IN ('refunded', 'cancelled').\n"
            "3. Filter orders with net_amount > 0 and threshold above $100 for VIP tier.\n"
            "4. Use COALESCE(SUM(net_amount), 0) and apply LIMIT {{limit}} requested by user.\n"
            "\n"
            "| status | include_in_net_revenue |\n"
            "| --- | --- |\n"
            "| completed | yes |\n"
            "| refunded | no |\n"
        ),
    )
    _approve_card(vault, "card_net_rev")

    report = lint_vault(vault)
    assert report.ok is True
    assert report.violations == ()


def test_guard1_path_fence_rejects_escaping_symlink(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    outside = tmp_path / "secret.md"
    outside.write_text("outside file\n", encoding="utf-8")
    (vault / "inbox" / "escape.md").symlink_to(outside)

    report = lint_vault(vault)
    assert report.ok is False
    assert any(v.guard == "path_fence" for v in report.violations)


def test_guard2_strict_schema_and_unique_ids_across_folders(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_valid_card(
        vault,
        "unknown_field.md",
        card_id="card_bad_schema",
        extra_frontmatter="custom_unknown: true\n",
    )
    report = lint_vault(vault)
    assert report.ok is False
    assert any(v.guard == "schema_and_ids" for v in report.violations)

    # Now test duplicate id across world/ and guidance/
    vault2 = init_vault(tmp_path / "vault2")
    _write_valid_card(vault2, "rule.md", card_id="shared_id", status="draft")
    (vault2 / "world" / "fact.md").write_text(
        "---\nid: shared_id\ntitle: Shared\ndomain: commerce\n---\nFact body.\n",
        encoding="utf-8",
    )
    report2 = lint_vault(vault2)
    assert report2.ok is False
    assert any(
        v.guard == "schema_and_ids" and "duplicate" in v.message.lower() for v in report2.violations
    )


def test_guard3_approval_integrity_flags_unapproved_revoked_and_tampered(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    card_path = _write_valid_card(vault, "active.md", card_id="card_active", status="active")

    # Missing approval
    report = lint_vault(vault)
    assert report.ok is False
    assert any(
        v.guard == "approval_integrity" and "TAMPER_OR_UNAPPROVED" in v.message
        for v in report.violations
    )

    # Approved -> clean
    _approve_card(vault, "card_active")
    assert lint_vault(vault).ok is True

    # Tampered -> fails
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nSneaky edit.\n",
        encoding="utf-8",
    )
    tampered_report = lint_vault(vault)
    assert tampered_report.ok is False
    assert any(
        v.guard == "approval_integrity" and "TAMPER_OR_UNAPPROVED" in v.message
        for v in tampered_report.violations
    )


@pytest.mark.parametrize(
    ("label", "bad_body"),
    [
        (
            "volatile-currency-total",
            "Expected quarterly net revenue for EMEA is $48,200.\n",
        ),
        (
            "volatile-aggregate-assertion",
            "Make sure total revenue equals 48200 for the quarter.\n",
        ),
        (
            "ranked-top-n-list",
            "Top 3 customers:\n"
            "1. Acme Corp - $48,200\n"
            "2. Globex Inc - $31,400\n"
            "3. Initech - $22,100\n",
        ),
        (
            "ranked-top-n-inline",
            "The top 3 customers are Acme Corp, Globex Inc, and Initech.\n",
        ),
        (
            "pinned-result-table",
            "Reference output:\n| customer | revenue |\n| --- | --- |\n"
            "| Acme Corp | 48200.00 |\n| Globex Inc | 31400.00 |\n",
        ),
        (
            "pinned-json-snapshot",
            '```json\n{"expected_rows": [{"customer": "Acme", "revenue": 48200}]}\n```\n',
        ),
    ],
)
def test_guard4_parametric_scanner_rejects_volatile_or_pinned_rules(
    tmp_path: Path,
    label: str,
    bad_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_{label}")
    _write_valid_card(vault, "bad_rule.md", card_id="card_bad", status="draft", body=bad_body)

    report = lint_vault(vault)
    assert report.ok is False, f"Expected parametric violation for {label}"
    assert any(v.guard == "parametric_rule" for v in report.violations)


@pytest.mark.parametrize(
    ("label", "good_body"),
    [
        (
            "procedural-numbered-steps",
            "1. Filter orders to status = 'completed'.\n"
            "2. Join customers by customer_id.\n"
            "3. Group by region and return the top N rows ordered by net_revenue DESC.\n",
        ),
        (
            "threshold-policy-rule",
            "Orders above $100 qualify for expedited shipping.\n"
            "Use a 30-day rolling window and round rates to 2 decimal places.\n",
        ),
        (
            "zero-default-sql-rule",
            "Always guard empty aggregations with COALESCE(SUM(net_amount), 0) so total = 0 "
            "instead of NULL when count = 0.\n",
        ),
        (
            "status-taxonomy-table",
            "| order_status | count_in_gmv |\n| --- | --- |\n"
            "| completed | true |\n| refunded | false |\n",
        ),
    ],
)
def test_guard4_parametric_scanner_allows_legitimate_parametric_rules(
    tmp_path: Path,
    label: str,
    good_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_{label}")
    _write_valid_card(vault, "good_rule.md", card_id="card_good", status="draft", body=good_body)

    report = lint_vault(vault)
    assert report.ok is True, f"Unexpected false positive for {label}: {report.violations}"


def test_guard5_cleanroom_and_secret_scanner_blocks_secrets_and_denylist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = init_vault(tmp_path / "vault")
    fake_token = "sk" + "-" + ("X" * 24)
    (vault / "retros" / "leak.md").write_text(
        f"---\nid: retro_leak\ntitle: Leak\ndomain: sec\n---\nLeaked key: {fake_token}\n",
        encoding="utf-8",
    )
    report = lint_vault(vault)
    assert report.ok is False
    assert any(v.guard == "cleanroom_and_secrets" for v in report.violations)

    vault2 = init_vault(tmp_path / "vault2")
    forbidden_term = "Proprietary" + "AcmeSecret"
    _write_valid_card(
        vault2,
        "rule.md",
        card_id="card_01",
        status="draft",
        body=f"Never mention {forbidden_term.lower()} in prompts.\n",
    )
    assert lint_vault(vault2).ok is True
    assert lint_vault(vault2, extra_denylist=(forbidden_term,)).ok is False

    monkeypatch.setenv("GUIDEVAULT_CLEANROOM_DENYLIST", forbidden_term)
    assert lint_vault(vault2).ok is False


def test_cli_init_approve_revoke_and_lint_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = tmp_path / "cli_vault"

    assert cli_main(["init", str(vault)]) == int(EvalExitCode.PASS)
    assert "Initialized" in capsys.readouterr().out

    _write_valid_card(vault, "rule.md", card_id="card_cli", status="active")

    # Lint fails before approval
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "TAMPER_OR_UNAPPROVED" in capsys.readouterr().err

    # Approve via CLI
    assert cli_main(
        [
            "approve",
            "card_cli",
            "--vault",
            str(vault),
            "--by",
            "reviewer_cli",
            "--note",
            "verified",
        ]
    ) == int(EvalExitCode.PASS)
    out = capsys.readouterr().out
    assert "card_cli" in out
    assert "approve" in out

    # Lint now passes
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    assert "PASS" in capsys.readouterr().out

    # Revoke via CLI -> lint fails again
    assert cli_main(
        [
            "revoke",
            "card_cli",
            "--vault",
            str(vault),
            "--by",
            "reviewer_cli",
            "--note",
            "retracted",
        ]
    ) == int(EvalExitCode.PASS)
    assert "revoke" in capsys.readouterr().out

    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "TAMPER_OR_UNAPPROVED" in capsys.readouterr().err

    # Approve by relative file path and revoke after deleting card file
    assert cli_main(
        [
            "approve",
            "guidance/rule.md",
            "--vault",
            str(vault),
            "--by",
            "reviewer_cli",
            "--note",
            "approved by path",
        ]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    (vault / "guidance" / "rule.md").unlink()
    assert cli_main(
        [
            "revoke",
            "card_cli",
            "--vault",
            str(vault),
            "--by",
            "reviewer_cli",
            "--note",
            "removed card",
        ]
    ) == int(EvalExitCode.PASS)

    # Reject approving a file outside guidance/ (e.g., inbox/)
    (vault / "inbox" / "draft.md").write_text(
        "---\nid: inbox_card\ntitle: Draft\ndomain: commerce\ntags: [x]\nstatus: draft\n---\n"
        "Body\n",
        encoding="utf-8",
    )
    assert cli_main(
        [
            "approve",
            "inbox/draft.md",
            "--vault",
            str(vault),
            "--by",
            "reviewer_cli",
        ]
    ) == int(EvalExitCode.ERROR)
    assert "Path fence" in capsys.readouterr().err


def test_lint_flags_malformed_ledger_db_blob_env_and_source_retro_traversal(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_valid_card(
        vault,
        "traversal.md",
        card_id="card_trav",
        status="draft",
        extra_frontmatter="source_retro: ../outside.md\n",
    )
    (vault / "state" / "approvals.jsonl").write_text("{corrupt json\n", encoding="utf-8")
    (vault / "world" / "bad.sqlite").write_bytes(b"SQLite format 3\x00")
    (vault / ".env").write_text("SECRET=1\n", encoding="utf-8")

    report = lint_vault(vault)
    assert report.ok is False
    guards = {v.guard for v in report.violations}
    assert "path_fence" in guards
    assert "approval_integrity" in guards
    assert "cleanroom_and_secrets" in guards


def test_b4_approve_refuses_cards_failing_lint_guards_without_modifying_ledger(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Volatile total / pinned snapshot
    vault_param = init_vault(tmp_path / "vault_param")
    _write_valid_card(
        vault_param,
        "bad_total.md",
        card_id="card_bad_total",
        status="draft",
        body="Total Q3 revenue was $48,200.\n",
    )
    assert cli_main(
        ["approve", "card_bad_total", "--vault", str(vault_param), "--by", "reviewer"]
    ) == int(EvalExitCode.FAIL)
    assert "parametric_rule" in capsys.readouterr().err
    assert (vault_param / "state" / "approvals.jsonl").read_text(encoding="utf-8") == ""

    # 2. Secret violation
    vault_sec = init_vault(tmp_path / "vault_sec")
    fake_sk = "sk" + "-" + ("Q" * 24)
    _write_valid_card(
        vault_sec,
        "bad_secret.md",
        card_id="card_bad_secret",
        status="draft",
        body=f"Never leak {fake_sk} in answers.\n",
    )
    assert cli_main(
        ["approve", "card_bad_secret", "--vault", str(vault_sec), "--by", "reviewer"]
    ) == int(EvalExitCode.FAIL)
    assert "cleanroom_and_secrets" in capsys.readouterr().err
    assert (vault_sec / "state" / "approvals.jsonl").read_text(encoding="utf-8") == ""

    # 3. Duplicate ID across world/ and guidance/
    vault_dup = init_vault(tmp_path / "vault_dup")
    _write_valid_card(vault_dup, "rule.md", card_id="dup_id", status="draft")
    (vault_dup / "world" / "fact.md").write_text(
        "---\nid: dup_id\ntitle: World Fact\ndomain: commerce\n---\nFact.\n",
        encoding="utf-8",
    )
    assert cli_main(["approve", "dup_id", "--vault", str(vault_dup), "--by", "reviewer"]) == int(
        EvalExitCode.FAIL
    )
    assert "schema_and_ids" in capsys.readouterr().err
    assert (vault_dup / "state" / "approvals.jsonl").read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("label", "good_body"),
    [
        (
            "comma-currency-shipping-threshold",
            "Apply the $1,000 shipping threshold before computing expedited delivery charges.\n",
        ),
        (
            "comma-currency-approval-bound",
            "Orders >= $1,000 require approval from a finance reviewer.\n",
        ),
        (
            "policy-tier-threshold-table",
            "| tier | threshold_usd | sla_hours |\n"
            "| --- | --- | --- |\n"
            "| standard | 1,000 | 48 |\n"
            "| enterprise | 10,000 | 4 |\n",
        ),
        (
            "sla-limits-table",
            "| severity | response_sla_minutes | max_retries |\n"
            "| --- | --- | --- |\n"
            "| high | 15 | 3 |\n"
            "| low | 120 | 1 |\n",
        ),
        (
            "policy-tier-table-with-currency-cells",
            "| tier | min_order_usd | max_order_usd | shipping_policy |\n"
            "| --- | --- | --- |\n"
            "| standard | $1,000 | $2,000 | free |\n"
            "| enterprise | $2,000 | $10,000 | express |\n",
        ),
        (
            "minimum-order-total-free-shipping",
            "Apply a minimum order total of $1,000 for free shipping.\n",
        ),
        (
            "minimum-order-total-equals-threshold",
            "Orders with minimum order total = $1,000 qualify for free shipping.\n",
        ),
        (
            "minimum-order-total-is-threshold",
            "The minimum order total is $1,000 for free shipping.\n",
        ),
        (
            "total-gte-threshold-free-shipping",
            "Orders with a total >= $1,000 qualify for free shipping.\n",
        ),
        (
            "total-lte-threshold-standard-shipping",
            "Orders with a total <= $500 use standard shipping.\n",
        ),
        (
            "procedural-round-and-clamp-percentages",
            "Round rates to the nearest 1% and clamp to 100%.\n",
        ),
        (
            "procedural-clamp-range-and-round-percentages",
            "Clamp confidence scores between 0% and 100% and round to the nearest 1%.\n",
        ),
    ],
)
def test_n2_parametric_scanner_allows_policy_thresholds_and_tier_tables(
    tmp_path: Path,
    label: str,
    good_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_n2_ok_{label}")
    _write_valid_card(vault, "good.md", card_id="card_good", status="draft", body=good_body)
    report = lint_vault(vault)
    assert report.ok is True, f"False positive for {label}: {report.violations}"


@pytest.mark.parametrize(
    ("label", "bad_body"),
    [
        (
            "volatile-q3-revenue",
            "Total Q3 revenue was $48,200.\n",
        ),
        (
            "volatile-q3-revenue-equals",
            "Total Q3 revenue = $48,200.\n",
        ),
        (
            "volatile-q3-conversion-comparison",
            "Q3 conversion was 4.2% vs 3.8%.\n",
        ),
        (
            "ranked-em-dash-list",
            "1. Acme Corp \u2014 $48,200\n2. Globex Inc \u2014 $31,400\n",
        ),
        (
            "pinned-entity-metric-table",
            "| customer | total_revenue |\n"
            "| --- | --- |\n"
            "| Acme Corp | $48,200 |\n"
            "| Globex Inc | $31,400 |\n",
        ),
        (
            "regional-conversion-rate-table",
            "| region | conversion_rate | repeat_rate |\n"
            "| --- | --- | --- |\n"
            "| EMEA | 4.2% | 12.1% |\n"
            "| NA | 5.1% | 14.0% |\n",
        ),
        (
            "regional-conversion-rate-inline",
            "Regional conversion rates: NA: 5.1%, EMEA: 4.2%.\n",
        ),
        (
            "regional-conversion-rate-pipe-line",
            "EMEA | 4.2% | 12.1%\n",
        ),
        (
            "regional-conversion-rate-bullet-list",
            "Regional conversion snapshot:\n- EMEA: 4.2%\n- NA: 5.1%\n",
        ),
    ],
)
def test_n2_parametric_scanner_still_rejects_volatile_totals_and_snapshots(
    tmp_path: Path,
    label: str,
    bad_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_n2_bad_{label}")
    _write_valid_card(vault, "bad.md", card_id="card_bad", status="draft", body=bad_body)
    report = lint_vault(vault)
    assert report.ok is False, f"Expected violation for {label}"
    assert any(v.guard == "parametric_rule" for v in report.violations)


@pytest.mark.parametrize(
    ("label", "good_body"),
    [
        (
            "total-gte-free-shipping",
            "Orders with a total >= $1,000 qualify for free shipping.\n",
        ),
        (
            "total-lte-standard-shipping",
            "Orders with a total <= $500 use standard shipping.\n",
        ),
        (
            "procedural-round-clamp",
            "Round rates to the nearest 1% and clamp to 100%.\n",
        ),
        (
            "procedural-clamp-between-round",
            "Clamp confidence scores between 0% and 100% and round to the nearest 1%.\n",
        ),
    ],
)
def test_round3_approve_allows_thresholds_and_procedural_percentages(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    label: str,
    good_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_r3_{label}")
    _write_valid_card(vault, "rule.md", card_id="card_r3", status="active", body=good_body)
    assert cli_main(
        ["approve", "card_r3", "--vault", str(vault), "--by", "reviewer", "--note", label]
    ) == int(EvalExitCode.PASS)
    assert "card_r3" in capsys.readouterr().out
    assert lint_vault(vault).ok is True


@pytest.mark.parametrize(
    ("label", "bad_body"),
    [
        (
            "regional-rounded-north-south",
            "Regional conversion rates (rounded): North 12%, South 17%\n",
        ),
        (
            "december-rounded-north-south",
            "December conversion rates (rounded): North 12%, South 17%\n",
        ),
        (
            "q3-retention-clamped-emea-apac",
            "Q3 retention (clamped): EMEA 84%, APAC 79%\n",
        ),
    ],
)
def test_round4_rejects_parenthetical_observed_percentage_snapshots_in_lint_and_approve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    label: str,
    bad_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_r4_{label}")
    _write_valid_card(vault, "bad.md", card_id="card_r4_bad", status="draft", body=bad_body)

    report = lint_vault(vault)
    assert report.ok is False, f"Expected parametric violation for {label}"
    assert any(v.guard == "parametric_rule" for v in report.violations)

    assert cli_main(
        ["approve", "card_r4_bad", "--vault", str(vault), "--by", "reviewer", "--note", label]
    ) == int(EvalExitCode.FAIL)
    assert "parametric_rule" in capsys.readouterr().err
    assert (vault / "state" / "approvals.jsonl").read_text(encoding="utf-8") == ""


def test_n3_relative_vault_root_with_absolute_card_path_and_escaping_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "rel_vault")
    card_path = _write_valid_card(vault, "rule.md", card_id="card_rel", status="active")
    outside = tmp_path / "outside_card.md"
    outside.write_text(card_path.read_text(encoding="utf-8"), encoding="utf-8")
    escaping_link = vault / "guidance" / "escape_link.md"
    escaping_link.symlink_to(outside)

    monkeypatch.chdir(tmp_path)
    # Escaping symlink must still be rejected even with relative vault + absolute path
    assert cli_main(
        [
            "approve",
            str(escaping_link.absolute()),
            "--vault",
            "rel_vault",
            "--by",
            "reviewer",
        ]
    ) == int(EvalExitCode.ERROR)
    assert "Path fence" in capsys.readouterr().err

    # Remove escaping symlink so lint guards pass, then approve using relative vault + abs card
    escaping_link.unlink()
    assert cli_main(
        [
            "approve",
            str(card_path.resolve()),
            "--vault",
            "rel_vault",
            "--by",
            "reviewer",
            "--note",
            "abs path ok",
        ]
    ) == int(EvalExitCode.PASS)
    assert "card_rel" in capsys.readouterr().out
