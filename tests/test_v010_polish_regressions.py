"""Regression tests for pre-v0.1.0 polish fixes (DynamicOracleSpec.tolerance & placeholder text)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from guidevault.cli import main as cli_main
from guidevault.compiler import compile_review_note, load_checks_spec, parse_review_note_oracle
from guidevault.errors import CompileError, ReviewNoteValidationError
from guidevault.lint import lint_vault
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    DynamicOracleSpec,
    EvalExitCode,
)
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.review_note import (
    load_review_note_file,
    parse_review_note,
    validate_minimum_checks,
    validate_promotion_readiness,
)
from guidevault.vault import init_vault

_SWEEP_TOP_LEVEL = (
    "```yaml\nname: windows\nslices:\n  - slice_id: s1\n    params:\n      region: EMEA\n```\n"
)

_SWEEP_WRAPPED = (
    "```yaml\n"
    "sweep_profile:\n"
    "  name: windows\n"
    "  slices:\n"
    "    - slice_id: s1\n"
    "      params:\n"
    "        region: EMEA\n"
    "```\n"
)

_NEUTRAL_SWEEP_TOP_LEVEL = (
    "```yaml\nname: areas\nslices:\n  - slice_id: east\n    params:\n      label: sample\n```\n"
)

_NEUTRAL_SWEEP_WRAPPED = (
    "```yaml\n"
    "sweep_profile:\n"
    "  name: areas\n"
    "  slices:\n"
    "    - slice_id: east\n"
    "      params:\n"
    "        label: sample\n"
    "```\n"
)


class _DummyOracleRunner:
    @property
    def kind(self) -> str:
        return "dummy.oracle"

    def validate_spec(self, spec: Mapping[str, Any]) -> Any:
        return dict(spec)

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        del record, spec, comparison, tolerance, pack_options
        return CheckResult(
            card_id="card_tol",
            eval_id="card_tol__s1",
            check_id="dynamic_oracle",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="ok",
        )


def _dummy_registry() -> DomainPackRegistry:
    registry = DomainPackRegistry(discover=False)
    registry.register(
        DomainPack(
            name="dummy",
            domain="dummy",
            invariant_checkers={},
            oracle_runners={"dummy.oracle": _DummyOracleRunner()},
            sweep_profiles={},
        )
    )
    return registry


def _write_review_note(
    vault: Path,
    filename: str,
    *,
    domain: str = "commerce",
    status: str = "active",
    sec2: str = "Always exclude refunded orders.\n",
    sec3: str = "- Output must exclude refunded orders.\n",
    sec4: str = "<!-- Optional -->\n",
) -> Path:
    md = (
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_polish_01\n"
        "target_card_id: card_polish\n"
        "title: Polish regression check\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - polish\n"
        f"status: {status}\n"
        'prompt_template: "Compute metric for {{region}}."\n'
        "---\n"
        "\n"
        "## 1. What went wrong\n"
        "Observed defect during offline trace inspection.\n\n"
        "## 2. General rule\n"
        f"{sec2}\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        f"{sec3}\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        f"{sec4}\n"
        "## 5. Human sign-off\n"
        "- Reviewer: `@sme_reviewer`\n"
        "- [x] Verified parametric rule\n"
    )
    path = vault / "inbox" / filename
    path.write_text(md, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Change 1: Core DynamicOracleSpec.tolerance validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_tolerance",
    [
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        -1,
        None,
    ],
)
def test_dynamic_oracle_spec_rejects_bool_nonfinite_negative_and_none_tolerance(
    bad_tolerance: Any,
) -> None:
    with pytest.raises(ValidationError):
        DynamicOracleSpec(kind="dummy.oracle", tolerance=bad_tolerance)


@pytest.mark.parametrize(
    ("raw_tolerance", "expected"),
    [
        (0, 0.0),
        (0.0, 0.0),
        (0.01, 0.01),
        (1, 1.0),
    ],
)
def test_dynamic_oracle_spec_accepts_valid_non_negative_numeric_tolerance(
    raw_tolerance: int | float,
    expected: float,
) -> None:
    spec = DynamicOracleSpec(kind="dummy.oracle", tolerance=raw_tolerance)
    assert isinstance(spec.tolerance, float)
    assert math.isclose(spec.tolerance, expected, rel_tol=0.0, abs_tol=0.0)


def test_dynamic_oracle_spec_omitted_tolerance_uses_default() -> None:
    spec = DynamicOracleSpec(kind="dummy.oracle")
    assert spec.tolerance == pytest.approx(1e-6)


@pytest.mark.parametrize(
    ("label", "yaml_tolerance"),
    [
        ("bool_true", "true"),
        ("bool_false", "false"),
        ("negative", "-0.01"),
        ("nan", ".nan"),
        ("pos_inf", ".inf"),
        ("neg_inf", "-.inf"),
    ],
)
def test_compile_dry_run_surfaces_invalid_yaml_tolerance_as_compile_error_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    label: str,
    yaml_tolerance: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_tol_{label}")
    sec4 = (
        f"{_SWEEP_TOP_LEVEL}\n"
        "```yaml oracle\n"
        "kind: sql.sqlite_query\n"
        "comparison: exact_ordered\n"
        f"tolerance: {yaml_tolerance}\n"
        "spec:\n"
        "  sql: SELECT 1\n"
        "```\n"
    )
    _write_review_note(
        vault,
        "bad_tol.md",
        domain="text2sql",
        sec3="<!-- oracle only -->\n",
        sec4=sec4,
    )

    # Core-only registry (no packs discovered): must fail as COMPILE_ERROR before pack lookup
    core_only_registry = DomainPackRegistry(discover=False)
    with pytest.raises(CompileError) as core_exc:
        compile_review_note(
            vault,
            "inbox/bad_tol.md",
            registry=core_only_registry,
            dry_run=True,
        )
    assert core_exc.value.code == "COMPILE_ERROR"

    # CLI dry-run (default registry, works in both core-only and [text2sql] environments)
    rc = cli_main(["compile", "inbox/bad_tol.md", "--vault", str(vault), "--dry-run"])
    err = capsys.readouterr().err
    assert rc == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err


@pytest.mark.parametrize(
    ("yaml_tolerance_line", "expected"),
    [
        ("", 1e-6),
        ("tolerance: 0\n", 0.0),
        ("tolerance: 0.0\n", 0.0),
        ("tolerance: 0.01\n", 0.01),
        ("tolerance: 1\n", 1.0),
    ],
)
def test_compile_dry_run_accepts_valid_yaml_tolerance_values(
    tmp_path: Path,
    yaml_tolerance_line: str,
    expected: float,
) -> None:
    vault = init_vault(tmp_path / "vault_tol_ok")
    sec4 = (
        f"{_SWEEP_TOP_LEVEL}\n"
        "```yaml oracle\n"
        "kind: dummy.oracle\n"
        "comparison: exact_ordered\n"
        f"{yaml_tolerance_line}"
        "spec:\n"
        "  expr: ok\n"
        "```\n"
    )
    note_path = _write_review_note(
        vault,
        "ok_tol.md",
        domain="dummy",
        sec3="<!-- oracle only -->\n",
        sec4=sec4,
    )
    note = load_review_note_file(vault, note_path)
    parsed_oracle = parse_review_note_oracle(note)
    assert parsed_oracle is not None
    assert parsed_oracle.tolerance == pytest.approx(expected)

    compiled = compile_review_note(
        vault,
        "inbox/ok_tol.md",
        registry=_dummy_registry(),
        dry_run=True,
    )
    assert compiled.checks.dynamic_oracle is not None
    assert compiled.checks.dynamic_oracle.tolerance == pytest.approx(expected)


@pytest.mark.parametrize("bad_json_tolerance", [True, False, -0.01])
def test_load_checks_spec_rejects_invalid_tolerance_as_compile_error(
    tmp_path: Path,
    bad_json_tolerance: Any,
) -> None:
    vault = init_vault(tmp_path / "vault_checks_json")
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "card_id": "card_polish",
        "card_spec_hash": "a" * 64,
        "domain": "dummy",
        "eval_set_id": "card_polish",
        "prompt_template": "Compute metric for {{region}}.",
        "sweep_profile": None,
        "source_review_notes": [],
        "property_invariants": [],
        "dynamic_oracle": {
            "kind": "dummy.oracle",
            "comparison": "exact_ordered",
            "tolerance": bad_json_tolerance,
            "spec": {},
        },
        "cases": [
            {
                "eval_id": "card_polish__s1",
                "slice_id": "s1",
                "params": {"region": "EMEA"},
                "user_prompt": "Compute metric for EMEA.",
            }
        ],
    }
    (vault / "evalsets" / "card_polish.checks.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    with pytest.raises(CompileError, match="tolerance") as exc_info:
        load_checks_spec(vault, "card_polish")
    assert exc_info.value.code == "COMPILE_ERROR"


# ---------------------------------------------------------------------------
# Change 2: Narrow "placeholder text" false positive in Review Note checks
# ---------------------------------------------------------------------------


_POSITIVE_PLACEHOLDER_RULES: tuple[tuple[str, str], ...] = (
    ("placeholder-text-plain", "Placeholder text must be rejected."),
    (
        "placeholder-text-bulleted",
        "- Placeholder text must be rejected when rendering invoices.",
    ),
    (
        "placeholder-text-hyphenated-compound",
        "Placeholder text-only outputs must be rejected.",
    ),
    (
        "placeholder-text-parenthetical-rule",
        "Placeholder text (e.g., N/A) must be rejected.",
    ),
    (
        "placeholder-text-comma-clause-rule",
        "Placeholder text, including TBD markers, must be rejected.",
    ),
    (
        "placeholder-text-sql-comments-rule",
        "Placeholder text in SQL comments must be stripped.",
    ),
    (
        "placeholder-text-for-a-future-invoice",
        "Placeholder text for a future invoice must be removed before rendering.",
    ),
    (
        "placeholder-text-for-future-invoices",
        "Placeholder text for future invoices must be removed before rendering.",
    ),
    (
        "placeholder-text-for-now-in-exports",
        "Placeholder text for now must be rejected in exports.",
    ),
    (
        "placeholder-text-here-before-approval",
        "Placeholder text here must be replaced before approval.",
    ),
    ("placeholder-values-control", "Placeholder values must be rejected."),
    ("pending-control", "Pending orders must be excluded from the count."),
)


def _format_variant(line: str, variant: str) -> str:
    bulleted = line if line.startswith(("-", "*", "+")) else f"- {line}"
    if variant == "plain":
        return f"{line}\n"
    if variant == "bulleted":
        return f"{bulleted}\n"
    if variant == "top-level-sweep":
        return f"{_NEUTRAL_SWEEP_TOP_LEVEL}\n{line}\n"
    if variant == "wrapped-sweep":
        return f"{_NEUTRAL_SWEEP_WRAPPED}\n{bulleted}\n"
    raise AssertionError(f"Unknown variant: {variant}")


@pytest.mark.parametrize("section_slot", ["sec2", "sec3", "sec4"])
@pytest.mark.parametrize("variant", ["plain", "bulleted", "top-level-sweep", "wrapped-sweep"])
@pytest.mark.parametrize(("label", "rule_line"), _POSITIVE_PLACEHOLDER_RULES)
def test_placeholder_text_domain_rules_pass_across_sections_2_to_4_and_cli_lint(
    tmp_path: Path,
    section_slot: str,
    variant: str,
    label: str,
    rule_line: str,
) -> None:
    prose_body = _format_variant(rule_line, variant)
    vault = init_vault(tmp_path / f"vault_pos_{section_slot}_{variant}_{label}")
    sec2 = prose_body if section_slot == "sec2" else "Always exclude refunded orders.\n"
    sec3 = (
        prose_body
        if section_slot == "sec3"
        else (
            "- Output excludes refunded orders.\n" if section_slot == "sec2" else "<!-- opt -->\n"
        )
    )
    sec4 = prose_body if section_slot == "sec4" else "<!-- optional -->\n"
    note_path = _write_review_note(
        vault,
        "domain_rule.md",
        status="active",
        sec2=sec2,
        sec3=sec3,
        sec4=sec4,
    )

    note = load_review_note_file(vault, note_path)
    assert note.has_general_rule is True
    assert note.has_minimum_checks is True
    validate_minimum_checks(note)
    validate_promotion_readiness(note)
    report = lint_vault(vault)
    assert report.ok is True, (
        f"Unexpected lint violations for {section_slot}/{variant}/{label}: {report}"
    )
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)


@pytest.mark.parametrize(
    ("label", "rule_line"),
    [
        (
            "for-a-future-invoice",
            "Placeholder text for a future invoice must be removed before rendering.",
        ),
        (
            "for-future-invoices",
            "Placeholder text for future invoices must be removed before rendering.",
        ),
        (
            "for-now-in-exports",
            "Placeholder text for now must be rejected in exports.",
        ),
        (
            "here-before-approval",
            "Placeholder text here must be replaced before approval.",
        ),
    ],
)
def test_n3_placeholder_text_domain_rules_promote_cleanly_via_cli(
    tmp_path: Path,
    label: str,
    rule_line: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_promote_{label}")
    note_md = (
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_n3_01\n"
        f"target_card_id: card_n3_{label.replace('-', '_')}\n"
        "title: Remove placeholder text before delivery\n"
        "domain: commerce\n"
        "tags:\n"
        "  - formatting\n"
        "status: draft\n"
        'prompt_template: "Render report for {{label}}."\n'
        "sweep_profile: areas\n"
        "---\n"
        "\n"
        "## 1. What went wrong\n"
        "Observed unresolved template text in rendered output.\n\n"
        "## 2. General rule\n"
        f"{rule_line}\n\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        f"{_NEUTRAL_SWEEP_TOP_LEVEL}\n"
        "```yaml invariants\n"
        "- id: inv_no_placeholder_marker\n"
        "  label: Output excludes unresolved placeholder markers\n"
        "  kind: core.response_excludes_pattern\n"
        "  params:\n"
        '    pattern: "\\\\{\\\\{.*\\\\}\\\\}"\n'
        "```\n\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        "<!-- Optional -->\n\n"
        "## 5. Human sign-off\n"
        "- Reviewer: `@sme_reviewer`\n"
        "- [x] Section 1 sanitized (no secrets, PII, or proprietary strings)\n"
        "- [x] Section 2 is 100% parametric (filter- and time-invariant)\n"
        "- [x] At least one Property Invariant (Section 3) or Dynamic Oracle (Section 4) added\n"
    )
    (vault / "inbox" / f"{label}.md").write_text(note_md, encoding="utf-8")

    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    assert cli_main(
        [
            "promote",
            f"inbox/{label}.md",
            "--vault",
            str(vault),
            "--by",
            "@sme_reviewer",
            "--note",
            "Verified N3 domain rule",
        ]
    ) == int(EvalExitCode.PASS)
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)


_ROUND1_B1_STUBS: tuple[tuple[str, str], ...] = (
    ("r1-paren-tbd", "Placeholder text (TBD)"),
    ("r1-mixed-case-paren-tbd-period", "pLaCeHoLdEr TeXt (tBd)."),
    ("r1-semicolon-add-later", "placeholder text; add later"),
    ("r1-question-mark", "placeholder text?"),
    ("r1-unicode-ellipsis", "placeholder text\u2026"),
    ("r1-trailing-comma", "placeholder text,"),
    ("ellipsis-three-dots", "placeholder text..."),
    ("bracket-todo", "placeholder text [TODO]"),
    ("paren-fill-in", "placeholder text (fill in)"),
    ("trailing-here", "placeholder text here"),
    ("trailing-only", "placeholder text only"),
    ("trailing-tbd", "placeholder text TBD"),
    ("trailing-todo", "placeholder text todo"),
    ("trailing-pending", "placeholder text pending"),
    ("trailing-wip", "placeholder text wip"),
    ("trailing-tba", "placeholder text tba"),
    ("to-be-added", "placeholder text to be added"),
    ("to-be-filled-in", "placeholder text to be filled in"),
    ("to-be-determined", "placeholder text to be determined"),
    ("to-be-completed", "placeholder text to be completed"),
    ("for-now", "placeholder text for now"),
    ("for-later", "placeholder text for later"),
    ("for-future-check", "placeholder text for a future check"),
    ("for-future-rule", "placeholder text for a future rule"),
    ("for-future-invariant", "placeholder text for a future invariant"),
    ("for-future-oracle", "placeholder text for a future oracle"),
    ("bare-trailing-dash", "placeholder text-"),
    ("endash-fill", "placeholder text \u2013 fill in"),
    ("emdash-fill", "placeholder text \u2014 fill in"),
)


@pytest.mark.parametrize("section_slot", ["sec2", "sec3", "sec4"])
@pytest.mark.parametrize("variant", ["plain", "bulleted", "top-level-sweep", "wrapped-sweep"])
@pytest.mark.parametrize(("label", "stub_line"), _ROUND1_B1_STUBS)
def test_round1_b1_unfinished_placeholder_text_stubs_rejected_across_sections_2_to_4(
    tmp_path: Path,
    section_slot: str,
    variant: str,
    label: str,
    stub_line: str,
) -> None:
    placeholder_body = _format_variant(stub_line, variant)
    vault = init_vault(tmp_path / f"vault_b1_{section_slot}_{variant}_{label}")
    sec2 = placeholder_body if section_slot == "sec2" else "Always exclude refunded orders.\n"
    sec3 = (
        placeholder_body
        if section_slot == "sec3"
        else (
            "- Output excludes refunded orders.\n" if section_slot == "sec2" else "<!-- empty -->\n"
        )
    )
    sec4 = placeholder_body if section_slot == "sec4" else "<!-- empty -->\n"
    note_path = _write_review_note(
        vault,
        "b1_stub.md",
        status="active",
        sec2=sec2,
        sec3=sec3,
        sec4=sec4,
    )

    note = parse_review_note(
        note_path.read_text(encoding="utf-8"),
        source_label="inbox/b1_stub.md",
    )
    if section_slot == "sec2":
        assert note.has_general_rule is False
        assert note.has_minimum_checks is True
    else:
        assert note.has_general_rule is True
        assert note.has_minimum_checks is False
        with pytest.raises(ReviewNoteValidationError) as min_exc:
            validate_minimum_checks(note)
        assert min_exc.value.code == "REVIEW_NOTE_VALIDATION"

    with pytest.raises(ReviewNoteValidationError) as prom_exc:
        validate_promotion_readiness(note)
    assert prom_exc.value.code == "REVIEW_NOTE_VALIDATION"

    report = lint_vault(vault)
    assert report.ok is False, f"Expected active lint failure for {section_slot}/{variant}/{label}"
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)


@pytest.mark.parametrize(
    ("label", "placeholder_body"),
    [
        ("bare-placeholder", "- placeholder\n"),
        ("placeholder-for-future", "- placeholder for a future check\n"),
        ("placeholder-check", "- placeholder check\n"),
        ("placeholder-rule", "- placeholder rule\n"),
        ("placeholder-text-bullet", "- placeholder text\n"),
        ("placeholder-text-plain", "placeholder text\n"),
        ("placeholder-text-period", "placeholder text.\n"),
        ("placeholder-text-colon", "placeholder text:\n"),
        ("placeholder-text-colon-fill", "placeholder text: fill in\n"),
        ("placeholder-text-dash-fill", "placeholder text - fill in\n"),
        ("placeholder-text-bullet-dash", "- placeholder text - add later\n"),
        ("placeholder-text-emdash", "placeholder text \u2014 fill in\n"),
        ("placeholder-only", "- placeholder only\n"),
        ("placeholder-dash-add-later", "- placeholder - add later\n"),
        ("placeholder-colon-fill", "placeholder: fill in\n"),
        ("star-pending", "* pending\n"),
        ("pending-review", "- pending review\n"),
        ("todo", "- TODO\n"),
        ("tbd", "- TBD\n"),
        ("checkbox-todo", "- [ ] TODO\n"),
    ],
)
@pytest.mark.parametrize("section_slot", ["sec2", "sec3", "sec4"])
def test_placeholder_stubs_remain_rejected_across_sections_2_to_4_and_cli_lint(
    tmp_path: Path,
    label: str,
    placeholder_body: str,
    section_slot: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_neg_{section_slot}_{label}")
    sec2 = placeholder_body if section_slot == "sec2" else "Always exclude refunded orders.\n"
    sec3 = (
        placeholder_body
        if section_slot == "sec3"
        else (
            "- Output excludes refunded orders.\n" if section_slot == "sec2" else "<!-- empty -->\n"
        )
    )
    sec4 = placeholder_body if section_slot == "sec4" else "<!-- empty -->\n"
    note_path = _write_review_note(
        vault,
        "stub_note.md",
        status="active",
        sec2=sec2,
        sec3=sec3,
        sec4=sec4,
    )

    note = parse_review_note(
        note_path.read_text(encoding="utf-8"),
        source_label="inbox/stub_note.md",
    )
    if section_slot == "sec2":
        assert note.has_general_rule is False
        assert note.has_minimum_checks is True
    else:
        assert note.has_general_rule is True
        assert note.has_minimum_checks is False
        with pytest.raises(ReviewNoteValidationError) as min_exc:
            validate_minimum_checks(note)
        assert min_exc.value.code == "REVIEW_NOTE_VALIDATION"

    with pytest.raises(ReviewNoteValidationError) as prom_exc:
        validate_promotion_readiness(note)
    assert prom_exc.value.code == "REVIEW_NOTE_VALIDATION"

    report = lint_vault(vault)
    assert report.ok is False, f"Expected active lint failure for {section_slot}/{label}"
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
