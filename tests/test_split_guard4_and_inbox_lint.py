"""Tests for M2 split Guard #4 severity and Guards #1/#2/#5 on inbox/ Review Notes."""

from __future__ import annotations

from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.lint import LintSeverity, lint_vault
from guidevault.models import EvalExitCode
from guidevault.vault import init_vault


def _write_review_note(
    vault: Path,
    filename: str,
    *,
    trace_id: str = "inv_001",
    target_card_id: str = "card_net_revenue",
    status: str = "draft",
    trace_html: str | None = "state/traces/inv_001.html",
    source_retro: str | None = None,
    sec1: str = "Sanitized failure description.\n",
    sec2: str = "Always exclude refunded orders when computing net revenue.\n",
    sec3: str = (
        "```yaml\n"
        "- id: inv_status\n"
        "  kind: core.must_not_contain\n"
        "  params:\n"
        "    column: status\n"
        "    excluded_values:\n"
        "      - refunded\n"
        "      - cancelled\n"
        "```\n"
    ),
    sec4: str = "<!-- Optional Dynamic Oracle -->\n",
    sec5: str = "- Reviewer: `@sme_reviewer`\n- Date: 2026-12-27\n- [x] Parametric rule verified\n",
    extra_frontmatter: str = "",
) -> Path:
    fm_extra = ""
    if trace_html is not None:
        fm_extra += f"trace_html: {trace_html}\n"
    if source_retro is not None:
        fm_extra += f"source_retro: {source_retro}\n"
    fm_extra += extra_frontmatter
    content = (
        "---\n"
        "note_type: review_note\n"
        f"trace_id: {trace_id}\n"
        f"target_card_id: {target_card_id}\n"
        "title: Parametric Net Revenue Rule\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        f"status: {status}\n"
        'prompt_template: "Compute net revenue for {{region}} over {{window}}."\n'
        f"{fm_extra}"
        "---\n"
        "\n"
        "## 1. What went wrong\n"
        f"{sec1}\n"
        "## 2. General rule\n"
        f"{sec2}\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        f"{sec3}\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        f"{sec4}\n"
        "## 5. Human sign-off\n"
        f"{sec5}"
    )
    path = vault / "inbox" / filename
    path.write_text(content, encoding="utf-8")
    return path


def _write_guidance_card(vault: Path, filename: str, *, card_id: str, body: str) -> Path:
    path = vault / "guidance" / filename
    path.write_text(
        "---\n"
        f"id: {card_id}\n"
        "title: Rule\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "status: draft\n"
        "---\n"
        f"{body}",
        encoding="utf-8",
    )
    return path


def test_clean_review_note_passes_lint_with_zero_errors_and_zero_warnings(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_review_note(vault, "clean.md")

    report = lint_vault(vault)
    assert report.ok is True
    assert report.violations == ()
    assert report.warnings == ()


def test_split_guard4_section1_is_warn_only_and_does_not_fail_cli_or_approve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_guidance_card(
        vault,
        "net_revenue.md",
        card_id="card_net_revenue",
        body="Always exclude refunded orders when computing net revenue.\n",
    )
    _write_review_note(
        vault,
        "noisy_sec1.md",
        sec1=(
            "In trace inv_001, total Q3 2025 revenue for EMEA was $48,200.\n"
            "Top 2 customers were:\n"
            "1. Acme Corp - $48,200\n"
            "2. Globex Inc - $31,400\n"
            "The model ran WHERE region = 'EMEA' AND order_date >= '2025-07-01' LIMIT 10.\n"
        ),
    )

    report = lint_vault(vault)
    assert report.ok is True
    assert report.violations == ()
    assert len(report.warnings) >= 1
    assert all(w.severity is LintSeverity.WARNING for w in report.warnings)
    assert all(w.guard == "parametric_rule" for w in report.warnings)

    # CLI lint exits PASS (0) and prints warning diagnostics
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    captured = capsys.readouterr()
    assert "PASS" in captured.out
    assert "WARNING" in captured.err

    # CLI approve is NOT blocked by Section 1 warnings
    assert cli_main(
        ["approve", "card_net_revenue", "--vault", str(vault), "--by", "sme_reviewer"]
    ) == int(EvalExitCode.PASS)


@pytest.mark.parametrize(
    ("label", "bad_text"),
    [
        ("volatile-currency", "Expected revenue is $48,200.\n"),
        ("ranked-top-n", "1. Acme Corp - $48,200\n2. Globex Inc - $31,400\n"),
        ("trace-entity-corp", "Always handle Acme Corp specially.\n"),
        ("trace-entity-id", "Exclude cust_12345 from revenue aggregates.\n"),
        ("pinned-iso-date", "Filter where order_date >= '2025-01-01'.\n"),
        ("pinned-quarter-year", "Only include Q3 2025 orders.\n"),
        ("pinned-filter-literal", "Always filter WHERE region = 'EMEA'.\n"),
        ("pinned-limit-literal", "Always append LIMIT 10 to ranking queries.\n"),
    ],
)
@pytest.mark.parametrize("target_section", ["sec2", "sec3", "sec4"])
def test_split_guard4_hard_fails_in_review_note_sections_2_to_4(
    tmp_path: Path,
    label: str,
    bad_text: str,
    target_section: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_{target_section}_{label}")
    kwargs: dict[str, str] = {}
    kwargs[target_section] = bad_text
    _write_review_note(vault, "bad.md", **kwargs)

    report = lint_vault(vault)
    assert report.ok is False, f"Expected hard-fail in {target_section} for {label}"
    assert any(
        v.guard == "parametric_rule" and v.severity is LintSeverity.ERROR for v in report.violations
    )


@pytest.mark.parametrize(
    ("label", "bad_body"),
    [
        ("pinned-iso-date", "Filter orders where order_date >= '2025-01-01'.\n"),
        ("pinned-quarter-year", "Aggregate sales for Q1 2025.\n"),
        ("pinned-filter-literal", "Always apply region = 'EMEA' in queries.\n"),
        ("pinned-limit-literal", "Sort descending and append LIMIT 5.\n"),
        ("trace-entity-corp", "Exclude Globex Inc from total revenue.\n"),
        ("trace-entity-id", "Skip order_98765 when summing sales.\n"),
    ],
)
def test_guard4_hard_fails_new_pinned_literals_and_entities_in_guidance_cards(
    tmp_path: Path,
    label: str,
    bad_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_guidance_{label}")
    _write_guidance_card(vault, "bad.md", card_id="card_bad", body=bad_body)

    report = lint_vault(vault)
    assert report.ok is False, f"Expected Guard #4 hard fail in guidance/ for {label}"
    assert any(v.guard == "parametric_rule" for v in report.violations)


def test_split_guard4_scoped_exceptions_for_section3_schema_constants_and_sweep_profiles(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault_scoped")
    _write_review_note(
        vault,
        "scoped_ok.md",
        sec2=(
            "Exclude refunded and cancelled orders using status NOT IN ('refunded', 'cancelled').\n"
            "Orders with a total >= $1,000 qualify for free shipping.\n"
            "Round rates to the nearest 1% and clamp to 100%.\n"
            "Parameterize date bounds via {{start_date}} and {{end_date}}, region via {{region}}, "
            "and row count via LIMIT {{limit}}.\n"
        ),
        sec3=(
            "```yaml\n"
            "- id: inv_schema_constants\n"
            "  kind: sql.must_filter_column\n"
            "  params:\n"
            "    table: orders\n"
            "    column: status\n"
            "    excluded_values:\n"
            "      - refunded\n"
            "      - cancelled\n"
            "    allowed_values:\n"
            "      - completed\n"
            "    required_columns:\n"
            "      - customer_id\n"
            "      - net_amount\n"
            "```\n"
        ),
        sec4=(
            "```yaml\n"
            "kind: sql.reference_query\n"
            "params:\n"
            "  sql: |\n"
            "    SELECT customer_id, COALESCE(SUM(net_amount), 0) AS net_revenue\n"
            "    FROM orders\n"
            "    WHERE status NOT IN ('refunded', 'cancelled')\n"
            "      AND region = :region\n"
            "      AND order_date BETWEEN :start_date AND :end_date\n"
            "    GROUP BY customer_id\n"
            "    ORDER BY net_revenue DESC\n"
            "    LIMIT :limit\n"
            "```\n"
            "\n"
            "```yaml\n"
            "sweep_profile:\n"
            "  name: regional_quarterly_sweep\n"
            "  slices:\n"
            "    - slice_id: emea_q1\n"
            "      params:\n"
            "        region: EMEA\n"
            "        start_date: '2025-01-01'\n"
            "        end_date: '2025-03-31'\n"
            "        limit: 5\n"
            "    - slice_id: apac_q2\n"
            "      params:\n"
            "        region: APAC\n"
            "        start_date: '2025-04-01'\n"
            "        end_date: '2025-06-30'\n"
            "        limit: 10\n"
            "```\n"
        ),
    )

    report = lint_vault(vault)
    assert report.ok is True, f"Unexpected violations: {report.violations}"
    assert report.violations == ()


def test_guard4_forbids_sweep_profile_bypass_inside_section2_general_rule(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault_no_bypass")
    _write_review_note(
        vault,
        "bypass.md",
        sec2=(
            "```yaml\n"
            "sweep_profile:\n"
            "  name: sneaky\n"
            "  slices:\n"
            "    - slice_id: s1\n"
            "      params:\n"
            "        region: EMEA\n"
            "        start_date: '2025-01-01'\n"
            "```\n"
        ),
    )
    report = lint_vault(vault)
    assert report.ok is False
    assert any(v.guard == "parametric_rule" for v in report.violations)


def test_guard4_forbids_smuggling_extra_sql_or_entities_via_sweep_profile_or_section3_params(
    tmp_path: Path,
) -> None:
    # 1. Extra 'sql' key alongside 'slices' fails strict SweepProfile validation -> hard fail
    vault1 = init_vault(tmp_path / "vault_smuggle_sql")
    _write_review_note(
        vault1,
        "smuggle_sql.md",
        sec4=(
            "```yaml\n"
            "name: sneaky_oracle\n"
            "sql: \"SELECT * FROM orders WHERE region = 'EMEA' LIMIT 10\"\n"
            "slices:\n"
            "  - slice_id: s1\n"
            "    params:\n"
            "      region: EMEA\n"
            "```\n"
        ),
    )
    r1 = lint_vault(vault1)
    assert r1.ok is False
    assert any(v.guard == "parametric_rule" for v in r1.violations)

    # 2. Corporate entity name inside SweepProfile still hard-fails
    vault2 = init_vault(tmp_path / "vault_smuggle_corp")
    _write_review_note(
        vault2,
        "smuggle_corp.md",
        sec4=(
            "```yaml\n"
            "sweep_profile:\n"
            "  name: regional\n"
            "  slices:\n"
            "    - slice_id: s1\n"
            "      params:\n"
            "        customer: Acme Corp\n"
            "```\n"
        ),
    )
    r2 = lint_vault(vault2)
    assert r2.ok is False
    assert any(v.guard == "parametric_rule" for v in r2.violations)

    # 3. Pinned filter/date inside Section 3 Property Invariant params still hard-fails
    vault3 = init_vault(tmp_path / "vault_sec3_pinned")
    _write_review_note(
        vault3,
        "sec3_pinned.md",
        sec3=(
            "```yaml\n"
            "- id: inv_bad\n"
            "  kind: core.must_contain\n"
            "  params:\n"
            "    region: EMEA\n"
            "    start_date: '2025-01-01'\n"
            "```\n"
        ),
    )
    r3 = lint_vault(vault3)
    assert r3.ok is False
    assert any(v.guard == "parametric_rule" for v in r3.violations)


def test_guard5_hard_fails_secrets_and_pii_even_in_section1(tmp_path: Path) -> None:
    # Secret in Section 1
    vault_sec = init_vault(tmp_path / "vault_sec1_secret")
    fake_key = "sk" + "-" + ("K" * 24)
    _write_review_note(
        vault_sec,
        "leak.md",
        sec1=f"Trace showed token {fake_key} in output.\n",
    )
    report_sec = lint_vault(vault_sec)
    assert report_sec.ok is False
    assert any(
        v.guard == "cleanroom_and_secrets" and v.severity is LintSeverity.ERROR
        for v in report_sec.violations
    )

    # PII email in Section 1
    vault_pii = init_vault(tmp_path / "vault_sec1_pii")
    _write_review_note(
        vault_pii,
        "pii.md",
        sec1="Customer contact jane.doe@example.test appeared in the trace.\n",
    )
    report_pii = lint_vault(vault_pii)
    assert report_pii.ok is False
    assert any(
        v.guard == "cleanroom_and_secrets" and v.severity is LintSeverity.ERROR
        for v in report_pii.violations
    )

    # PII SSN in Section 1
    vault_ssn = init_vault(tmp_path / "vault_sec1_ssn")
    _write_review_note(
        vault_ssn,
        "ssn.md",
        sec1="Trace exposed SSN 123-45-6789 in logs.\n",
    )
    report_ssn = lint_vault(vault_ssn)
    assert report_ssn.ok is False
    assert any(
        v.guard == "cleanroom_and_secrets" and v.severity is LintSeverity.ERROR
        for v in report_ssn.violations
    )


def test_guards_1_and_2_cover_inbox_review_notes_paths_and_schema(tmp_path: Path) -> None:
    # 1. trace_html traversal -> Guard #1 path_fence
    vault1 = init_vault(tmp_path / "vault_trav")
    _write_review_note(vault1, "bad_trace.md", trace_html="../outside.html")
    r1 = lint_vault(vault1)
    assert r1.ok is False
    assert any(v.guard == "path_fence" for v in r1.violations)

    # 2. source_retro traversal -> Guard #1 path_fence
    vault2 = init_vault(tmp_path / "vault_retro_trav")
    _write_review_note(vault2, "bad_retro.md", source_retro="../secret_retro.md")
    r2 = lint_vault(vault2)
    assert r2.ok is False
    assert any(v.guard == "path_fence" for v in r2.violations)

    # 3. trace_html symlink inside state/traces/ -> Guard #1 path_fence
    vault3 = init_vault(tmp_path / "vault_symlink")
    (vault3 / "state" / "traces").mkdir(parents=True, exist_ok=True)
    target_inside = vault3 / "state" / "approvals.jsonl"
    (vault3 / "state" / "traces" / "inv_sym.html").symlink_to(target_inside)
    _write_review_note(vault3, "sym_trace.md", trace_html="state/traces/inv_sym.html")
    r3 = lint_vault(vault3)
    assert r3.ok is False
    assert any(v.guard == "path_fence" for v in r3.violations)

    # 4. Unknown frontmatter key in inbox/ -> Guard #2 schema_and_ids
    vault4 = init_vault(tmp_path / "vault_schema")
    _write_review_note(vault4, "bad_fm.md", extra_frontmatter="unknown_key: 123\n")
    r4 = lint_vault(vault4)
    assert r4.ok is False
    assert any(v.guard == "schema_and_ids" for v in r4.violations)

    # 5. Missing 5-section heading in inbox/ -> Guard #2 schema_and_ids
    vault5 = init_vault(tmp_path / "vault_sections")
    (vault5 / "inbox" / "broken_sections.md").write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_001\n"
        "target_card_id: card_x\n"
        "title: Broken\n"
        "domain: commerce\n"
        "tags: [x]\n"
        "status: draft\n"
        'prompt_template: "Test {{x}}."\n'
        "---\n"
        "## 1. What went wrong\nOnly one section.\n",
        encoding="utf-8",
    )
    r5 = lint_vault(vault5)
    assert r5.ok is False
    assert any(v.guard == "schema_and_ids" for v in r5.violations)

    # 6. Active Review Note with zero checks -> Guard #2 hard fail
    vault6 = init_vault(tmp_path / "vault_active_no_checks")
    _write_review_note(
        vault6,
        "active_empty.md",
        status="active",
        sec3="<!-- TODO -->\n",
        sec4="<!-- Optional -->\n",
    )
    r6 = lint_vault(vault6)
    assert r6.ok is False
    assert any(v.guard == "schema_and_ids" for v in r6.violations)
