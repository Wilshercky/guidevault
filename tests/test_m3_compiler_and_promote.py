"""M3 TDD tests for Review Note compiler, Sweep Profiles, promote CLI, and STALE_EVAL_SPEC."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

from guidevault.cli import main as cli_main
from guidevault.compiler import (
    compile_all_evalsets,
    compile_card_evalset,
    compile_review_note,
    load_checks_spec,
)
from guidevault.errors import (
    CompileError,
    MissingDomainPackError,
    MissingSweepParamError,
    PathFenceViolationError,
    PromoteError,
    StaleEvalSpecError,
    UnknownCheckKindError,
)
from guidevault.lint import lint_vault
from guidevault.models import (
    ApprovalAction,
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    EvalExitCode,
    SweepProfile,
    SweepSlice,
)
from guidevault.promote import promote_review_note
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.vault import append_approval, init_vault, load_approvals, load_guidance_cards
from tests._optional_deps import has_google_adk


class _FormulaSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    formula: str


class _DemoOracleRunner:
    @property
    def kind(self) -> str:
        return "demo.formula_oracle"

    def validate_spec(self, spec: Mapping[str, Any]) -> _FormulaSpec:
        return _FormulaSpec.model_validate(spec)

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        del comparison, tolerance, pack_options
        self.validate_spec(spec)
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="dynamic_oracle",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
        )


def _demo_registry() -> DomainPackRegistry:
    reg = DomainPackRegistry(discover=False)
    reg.register(
        DomainPack(
            name="demo",
            domain="demo",
            invariant_checkers={},
            oracle_runners={"demo.formula_oracle": _DemoOracleRunner()},
            sweep_profiles={
                "demo_regions": SweepProfile(
                    name="demo_regions",
                    description="Synthetic regional sweep",
                    slices=(
                        SweepSlice(
                            slice_id="emea_30d",
                            params={"region": "EMEA", "window": "30d"},
                        ),
                        SweepSlice(
                            slice_id="apac_90d",
                            params={"region": "APAC", "window": "90d"},
                        ),
                    ),
                )
            },
        )
    )
    return reg


def _write_sweep_yaml(vault: Path, name: str, content: str) -> Path:
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    path = sweeps_dir / f"{name}.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def _write_m3_review_note(
    vault: Path,
    slug: str,
    *,
    trace_id: str = "inv_m3_01",
    target_card_id: str = "card_net_revenue",
    domain: str = "commerce",
    prompt_template: str = "Compute net revenue for {{region}} over {{window}}.",
    sweep_profile: str | None = "regional_default",
    trace_html: str | None = None,
    sec1: str = "Agent included refunded orders in net revenue aggregation.\n",
    sec2: str = "Always exclude refunded and cancelled orders when computing net revenue.\n",
    sec3: str = (
        "```yaml invariants\n"
        "- id: inv_tool_query\n"
        "  label: Must call query tool\n"
        "  kind: core.tool_called\n"
        "  params:\n"
        "    tool_name: run_query\n"
        "- id: inv_no_deny\n"
        "  label: No tiergate denials\n"
        "  kind: core.no_tiergate_deny\n"
        "  params: {}\n"
        "```\n"
    ),
    sec4: str = "<!-- Optional Dynamic Oracle -->\n",
    sec5: str = (
        "- Reviewer: `@alice`\n"
        "- [x] Section 1 sanitized\n"
        "- [x] Section 2 is 100% parametric\n"
        "- [x] Structured checks added\n"
    ),
) -> Path:
    opt = ""
    if sweep_profile is not None:
        opt += f"sweep_profile: {sweep_profile}\n"
    if trace_html is not None:
        opt += f"trace_html: {trace_html}\n"
    md = (
        "---\n"
        "note_type: review_note\n"
        f"trace_id: {trace_id}\n"
        f"target_card_id: {target_card_id}\n"
        "title: Exclude refunded orders from net revenue\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - revenue\n"
        "  - refunds\n"
        "status: draft\n"
        f'prompt_template: "{prompt_template}"\n'
        f"{opt}"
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
    path = vault / "inbox" / f"{slug}.md"
    path.write_text(md, encoding="utf-8")
    return path


def _write_default_sweep(vault: Path) -> Path:
    return _write_sweep_yaml(
        vault,
        "regional_default",
        "name: regional_default\n"
        "description: Synthetic regional windows\n"
        "slices:\n"
        "  - slice_id: emea_30d\n"
        "    params:\n"
        "      region: EMEA\n"
        "      window: 30d\n"
        "  - slice_id: apac_90d\n"
        "    params:\n"
        "      region: APAC\n"
        "      window: 90d\n",
    )


def test_compile_dry_run_produces_valid_adk_evalset_and_checks_without_writing(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_default_sweep(vault)
    note_path = _write_m3_review_note(vault, "rev_01")

    artifacts = compile_review_note(vault, note_path, dry_run=True)

    # Dry run writes NOTHING to disk
    assert list((vault / "guidance").glob("*.md")) == []
    assert list((vault / "evalsets").glob("*")) == []
    assert load_approvals(vault) == ()

    # Validate emitted evalset JSON structure in core mode
    raw_evalset = json.loads(artifacts.evalset_json)
    assert raw_evalset["eval_set_id"] == "card_net_revenue"
    assert raw_evalset["creation_timestamp"] == 0.0
    assert [c["eval_id"] for c in raw_evalset["eval_cases"]] == [
        "card_net_revenue__emea_30d",
        "card_net_revenue__apac_90d",
    ]
    for raw_case in raw_evalset["eval_cases"]:
        assert len(raw_case["conversation"]) == 1
        assert raw_case["conversation"][0].get("final_response") is None
        assert raw_case["conversation"][0].get("intermediate_data") is None
        assert raw_case["conversation"][0]["creation_timestamp"] == 0.0

    # Also validate strictly against installed google-adk EvalSet schema when [adk] is present
    if has_google_adk():
        from google.adk.evaluation.eval_set import EvalSet

        parsed_evalset = EvalSet.model_validate_json(artifacts.evalset_json)
        assert parsed_evalset.eval_set_id == "card_net_revenue"
        assert parsed_evalset.creation_timestamp == 0.0
        assert [c.eval_id for c in parsed_evalset.eval_cases] == [
            "card_net_revenue__emea_30d",
            "card_net_revenue__apac_90d",
        ]
        for case in parsed_evalset.eval_cases:
            assert case.conversation is not None
            assert len(case.conversation) == 1
            assert case.conversation[0].final_response is None
            assert case.conversation[0].intermediate_data is None
            assert case.conversation[0].creation_timestamp == 0.0

    # Auto-injected core.guidance_injected present and pinned to card_spec_hash
    inv_kinds = [inv.kind for inv in artifacts.checks.property_invariants]
    assert "core.guidance_injected" in inv_kinds
    auto_inv = next(
        inv for inv in artifacts.checks.property_invariants if inv.kind == "core.guidance_injected"
    )
    assert auto_inv.params["card_id"] == "card_net_revenue"
    assert auto_inv.params["spec_hash"] == artifacts.checks.card_spec_hash

    # Deterministic byte-identical repeated dry-run compile
    artifacts_2 = compile_review_note(vault, note_path, dry_run=True)
    assert artifacts.evalset_json == artifacts_2.evalset_json
    assert artifacts.checks_json == artifacts_2.checks_json


def test_compile_rejects_missing_sweep_param_unknown_kind_and_malformed_yaml(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_yaml(
        vault,
        "partial",
        "name: partial\nslices:\n  - slice_id: s1\n    params:\n      region: EMEA\n",
    )

    # 1. Missing placeholder in prompt_template -> MISSING_SWEEP_PARAM
    note_missing = _write_m3_review_note(
        vault,
        "missing_param",
        sweep_profile="partial",
        prompt_template="Compute net revenue for {{region}} over {{window}}.",
    )
    with pytest.raises(MissingSweepParamError) as exc_mp:
        compile_review_note(vault, note_missing, dry_run=True)
    assert exc_mp.value.code == "MISSING_SWEEP_PARAM"
    assert "window" in exc_mp.value.message

    # 2. Unknown invariant kind -> UNKNOWN_CHECK_KIND
    _write_default_sweep(vault)
    note_unk = _write_m3_review_note(
        vault,
        "unknown_kind",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_bad\n"
            "  label: Bad kind\n"
            "  kind: core.not_a_real_check\n"
            "  params: {}\n"
            "```\n"
        ),
    )
    with pytest.raises(UnknownCheckKindError) as exc_uk:
        compile_review_note(vault, note_unk, dry_run=True)
    assert exc_uk.value.code == "UNKNOWN_CHECK_KIND"

    # 3. Duplicate invariant IDs -> CompileError
    note_dup = _write_m3_review_note(
        vault,
        "dup_id",
        sec3=(
            "```yaml invariants\n"
            "- id: same_id\n"
            "  label: First\n"
            "  kind: core.no_tiergate_deny\n"
            "  params: {}\n"
            "- id: same_id\n"
            "  label: Second\n"
            "  kind: core.session_state_unmutated\n"
            "  params: {}\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError, match="Duplicate"):
        compile_review_note(vault, note_dup, dry_run=True)

    # 4. Unknown extra param key -> CompileError
    note_extra = _write_m3_review_note(
        vault,
        "extra_param",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_extra\n"
            "  label: Extra param\n"
            "  kind: core.tool_called\n"
            "  params:\n"
            "    tool_name: run_query\n"
            "    unknown_field: 123\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError):
        compile_review_note(vault, note_extra, dry_run=True)

    # 5. Sweep profile path traversal -> PathFenceViolationError
    note_trav = _write_m3_review_note(vault, "trav", sweep_profile="../escape")
    with pytest.raises(PathFenceViolationError) as exc_pf:
        compile_review_note(vault, note_trav, dry_run=True)
    assert exc_pf.value.code == "PATH_FENCE_VIOLATION"


def test_compile_oracle_with_dialect_fence_and_missing_domain_pack(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    reg = _demo_registry()

    # Valid oracle with dialect body fence + DomainPack sweep profile
    note_ok = _write_m3_review_note(
        vault,
        "oracle_ok",
        domain="demo",
        sweep_profile="demo_regions",
        sec3="<!-- oracle only -->\n",
        sec4=(
            "```yaml oracle\n"
            "kind: demo.formula_oracle\n"
            "comparison: numeric_close\n"
            "tolerance: 0.01\n"
            "spec: {}\n"
            "```\n\n"
            "```formula\n"
            "sum(net_amount) where region = :region and window = :window\n"
            "```\n"
        ),
    )
    artifacts = compile_review_note(vault, note_ok, registry=reg, dry_run=True)
    assert artifacts.checks.dynamic_oracle is not None
    assert artifacts.checks.dynamic_oracle.kind == "demo.formula_oracle"
    assert artifacts.checks.dynamic_oracle.tolerance == pytest.approx(0.01)
    assert ":region" in artifacts.checks.dynamic_oracle.spec["formula"]

    # Missing oracle bind parameter -> MISSING_SWEEP_PARAM
    note_missing_bind = _write_m3_review_note(
        vault,
        "oracle_missing_bind",
        domain="demo",
        sweep_profile="demo_regions",
        sec3="<!-- oracle only -->\n",
        sec4=(
            "```yaml oracle\n"
            "kind: demo.formula_oracle\n"
            "spec:\n"
            '  formula: "sum(x) where region = :region and currency = :currency"\n'
            "```\n"
        ),
    )
    with pytest.raises(MissingSweepParamError) as exc_mb:
        compile_review_note(vault, note_missing_bind, registry=reg, dry_run=True)
    assert exc_mb.value.code == "MISSING_SWEEP_PARAM"
    assert "currency" in exc_mb.value.message

    # Missing owning DomainPack -> MISSING_DOMAIN_PACK
    note_no_pack = _write_m3_review_note(
        vault,
        "oracle_no_pack",
        domain="missing_domain",
        sweep_profile="demo_regions",
        sec3="<!-- oracle only -->\n",
        sec4=('```yaml oracle\nkind: missing_domain.calc\nspec:\n  formula: "x"\n```\n'),
    )
    with pytest.raises(MissingDomainPackError) as exc_mdp:
        compile_review_note(vault, note_no_pack, registry=reg, dry_run=True)
    assert exc_mdp.value.code == "MISSING_DOMAIN_PACK"


def test_promote_atomic_preflight_failure_writes_nothing(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_default_sweep(vault)

    # 1. Unsigned Section 5 (unchecked boxes) -> zero writes
    note_unsigned = _write_m3_review_note(
        vault,
        "unsigned",
        sec5="- Reviewer: `@reviewer`\n- [ ] Section 1 sanitized\n",
    )
    with pytest.raises(PromoteError):
        promote_review_note(vault, note_unsigned, approved_by="alice")

    assert list((vault / "guidance").glob("*.md")) == []
    assert list((vault / "retros").glob("*.md")) == []
    assert list((vault / "evalsets").glob("*")) == []
    assert load_approvals(vault) == ()
    assert note_unsigned.is_file()
    assert not (vault / "inbox" / "processed").exists()

    # 2. Missing explicit trace_html file -> zero writes
    note_missing_ref = _write_m3_review_note(
        vault,
        "missing_ref",
        trace_html="state/traces/does_not_exist.html",
    )
    with pytest.raises(PromoteError):
        promote_review_note(vault, note_missing_ref, approved_by="alice")
    assert list((vault / "guidance").glob("*.md")) == []
    assert list((vault / "retros").glob("*.md")) == []
    assert load_approvals(vault) == ()
    assert note_missing_ref.is_file()

    # 3. Secret in Section 1 -> Guard #5 fails pre-flight with zero writes
    fake_sk = "sk" + "-" + ("X" * 24)
    note_secret = _write_m3_review_note(
        vault,
        "secret_note",
        sec1=f"Leaked key {fake_sk} in failure log.\n",
    )
    with pytest.raises(PromoteError):
        promote_review_note(vault, note_secret, approved_by="alice")
    assert list((vault / "guidance").glob("*.md")) == []
    assert list((vault / "retros").glob("*.md")) == []
    assert load_approvals(vault) == ()
    assert note_secret.is_file()


def test_promote_additive_merge_vs_replace_checks_and_lineage(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    reg = _demo_registry()

    # First promotion: invariant inv_a + dynamic oracle
    note1 = _write_m3_review_note(
        vault,
        "rev_v1",
        trace_id="inv_001",
        domain="demo",
        sweep_profile="demo_regions",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_a\n"
            "  label: Tool called\n"
            "  kind: core.tool_called\n"
            "  params:\n"
            "    tool_name: run_query\n"
            "```\n"
        ),
        sec4=(
            "```yaml oracle\n"
            "kind: demo.formula_oracle\n"
            "spec:\n"
            '  formula: "sum(net) for :region over :window"\n'
            "```\n"
        ),
    )
    res1 = promote_review_note(vault, note1, approved_by="alice", note="v1", registry=reg)

    assert not note1.exists()
    assert (vault / res1.processed_note_relpath).is_file()
    assert (vault / res1.card_relpath).is_file()
    assert (vault / res1.retro_relpath).is_file()
    assert (vault / res1.evalset_relpath).is_file()
    assert (vault / res1.checks_relpath).is_file()
    assert lint_vault(vault).ok is True

    checks1 = load_checks_spec(vault, "card_net_revenue")
    assert checks1.source_review_notes == ("inbox/processed/rev_v1.md",)
    assert {inv.id for inv in checks1.property_invariants} == {
        "auto_guidance_injected",
        "inv_a",
    }
    assert checks1.dynamic_oracle is not None

    # Second promotion (additive, no Section 4 oracle): merges inv_b, keeps inv_a AND keeps oracle
    note2 = _write_m3_review_note(
        vault,
        "rev_v2",
        trace_id="inv_002",
        domain="demo",
        sweep_profile="demo_regions",
        sec2=(
            "Always exclude refunded and cancelled orders when computing net revenue.\n"
            "Never return partial unverified totals.\n"
        ),
        sec3=(
            "```yaml invariants\n"
            "- id: inv_b\n"
            "  label: No tiergate deny\n"
            "  kind: core.no_tiergate_deny\n"
            "  params: {}\n"
            "```\n"
        ),
        sec4="<!-- Keep prior oracle -->\n",
    )
    res2 = promote_review_note(vault, note2, approved_by="bob", note="v2 additive", registry=reg)
    assert res2.retro_id != res1.retro_id
    assert (vault / res1.retro_relpath).is_file()  # No silent clobber of prior retro
    assert (vault / res2.retro_relpath).is_file()

    checks2 = load_checks_spec(vault, "card_net_revenue")
    assert checks2.source_review_notes == (
        "inbox/processed/rev_v1.md",
        "inbox/processed/rev_v2.md",
    )
    assert {inv.id for inv in checks2.property_invariants} == {
        "auto_guidance_injected",
        "inv_a",
        "inv_b",
    }
    assert checks2.dynamic_oracle is not None
    assert lint_vault(vault).ok is True

    # Third promotion (--replace-checks): drops inv_a/inv_b & oracle, keeps lineage!
    note3 = _write_m3_review_note(
        vault,
        "rev_v3",
        trace_id="inv_003",
        domain="demo",
        sweep_profile="demo_regions",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_c\n"
            "  label: Session state clean\n"
            "  kind: core.session_state_unmutated\n"
            "  params: {}\n"
            "```\n"
        ),
        sec4="<!-- Replaced without oracle -->\n",
    )
    promote_review_note(
        vault,
        note3,
        approved_by="carol",
        note="v3 replace",
        replace_checks=True,
        registry=reg,
    )
    checks3 = load_checks_spec(vault, "card_net_revenue")
    assert checks3.source_review_notes == (
        "inbox/processed/rev_v1.md",
        "inbox/processed/rev_v2.md",
        "inbox/processed/rev_v3.md",
    )
    assert {inv.id for inv in checks3.property_invariants} == {
        "auto_guidance_injected",
        "inv_c",
    }
    assert checks3.dynamic_oracle is None
    assert lint_vault(vault).ok is True


def test_stale_eval_spec_in_lint_and_sync_hash_recovery_and_idempotent_compile(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_default_sweep(vault)
    _write_m3_review_note(vault, "rev_stale")

    assert cli_main(
        [
            "promote",
            "inbox/rev_stale.md",
            "--vault",
            str(vault),
            "--by",
            "alice",
            "--note",
            "initial",
        ]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    evalset_path = vault / "evalsets" / "card_net_revenue.evalset.json"
    checks_path = vault / "evalsets" / "card_net_revenue.checks.json"
    before_evalset = evalset_path.read_bytes()
    before_checks = checks_path.read_bytes()

    # Repeated compile --card and compile --all are byte-identical
    compile_card_evalset(vault, "card_net_revenue")
    assert evalset_path.read_bytes() == before_evalset
    assert checks_path.read_bytes() == before_checks

    compile_all_evalsets(vault)
    assert evalset_path.read_bytes() == before_evalset
    assert checks_path.read_bytes() == before_checks

    # Edit card and re-approve -> checks.json now has old hash -> STALE_EVAL_SPEC in lint!
    card_path = vault / "guidance" / "card_net_revenue.md"
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nAdditional parametric clause.\n",
        encoding="utf-8",
    )
    updated_card = load_guidance_cards(vault)[0]
    append_approval(
        vault,
        card_id=updated_card.id,
        spec_hash=updated_card.spec_hash,
        approved_by="alice",
        action=ApprovalAction.APPROVE,
        note="re-approved",
    )

    lint_report = lint_vault(vault)
    assert lint_report.ok is False
    assert any("STALE_EVAL_SPEC" in v.message for v in lint_report.violations)
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "STALE_EVAL_SPEC" in capsys.readouterr().err

    # compile without --sync-hash fails closed with STALE_EVAL_SPEC
    with pytest.raises(StaleEvalSpecError) as exc_stale:
        compile_card_evalset(vault, "card_net_revenue", sync_hash=False)
    assert exc_stale.value.code == "STALE_EVAL_SPEC"

    # compile --card --sync-hash updates checks.json hash & auto_guidance_injected without
    # modifying guidance/ or state/approvals.jsonl
    approvals_before = (vault / "state" / "approvals.jsonl").read_bytes()
    card_before = card_path.read_bytes()

    assert cli_main(
        [
            "compile",
            "--card",
            "card_net_revenue",
            "--sync-hash",
            "--vault",
            str(vault),
        ]
    ) == int(EvalExitCode.PASS)
    assert (vault / "state" / "approvals.jsonl").read_bytes() == approvals_before
    assert card_path.read_bytes() == card_before
    assert lint_vault(vault).ok is True

    synced = json.loads(checks_path.read_text(encoding="utf-8"))
    assert synced["card_spec_hash"] == updated_card.spec_hash


def test_compile_and_promote_edge_cases_and_collision_safety(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_default_sweep(vault)
    reg = _demo_registry()

    # 1. compile inbox/<slug>.md WITHOUT --dry-run fails closed and writes nothing
    note_dry = _write_m3_review_note(vault, "no_dry_run")
    with pytest.raises(CompileError, match="--dry-run"):
        compile_review_note(vault, note_dry, dry_run=False)
    assert list((vault / "evalsets").glob("*")) == []
    assert list((vault / "guidance").glob("*.md")) == []

    # 2. Reserved auto_guidance_injected ID rejected in Section 3
    note_reserved = _write_m3_review_note(
        vault,
        "reserved_id",
        sec3=(
            "```yaml invariants\n"
            "- id: auto_guidance_injected\n"
            "  label: Sneaky override\n"
            "  kind: core.tool_called\n"
            "  params:\n"
            "    tool_name: run_query\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError, match="reserved"):
        compile_review_note(vault, note_reserved, dry_run=True)

    # 3. Unknown oracle kind inside an existing Domain Pack -> UNKNOWN_CHECK_KIND
    note_bad_oracle = _write_m3_review_note(
        vault,
        "bad_oracle",
        domain="demo",
        sweep_profile="demo_regions",
        sec3="<!-- oracle only -->\n",
        sec4=("```yaml oracle\nkind: demo.nonexistent_oracle\nspec: {}\n```\n"),
    )
    with pytest.raises(UnknownCheckKindError) as exc_ok:
        compile_review_note(vault, note_bad_oracle, registry=reg, dry_run=True)
    assert exc_ok.value.code == "UNKNOWN_CHECK_KIND"

    # 4. Symlink sweep file & malformed sweep files fail closed
    outside_sweep = tmp_path / "outside.yaml"
    outside_sweep.write_text(
        "name: sym_sweep\nslices:\n  - slice_id: s1\n    params:\n      region: EMEA\n",
        encoding="utf-8",
    )
    (vault / "world" / "sweeps" / "sym_sweep.yaml").symlink_to(outside_sweep)
    note_sym_sweep = _write_m3_review_note(vault, "sym_sweep_note", sweep_profile="sym_sweep")
    with pytest.raises(PathFenceViolationError):
        compile_review_note(vault, note_sym_sweep, dry_run=True)
    (vault / "world" / "sweeps" / "sym_sweep.yaml").unlink()

    _write_sweep_yaml(
        vault,
        "dup_slices",
        "name: dup_slices\n"
        "slices:\n"
        "  - slice_id: s1\n"
        "    params:\n"
        "      region: EMEA\n"
        "      window: 30d\n"
        "  - slice_id: s1\n"
        "    params:\n"
        "      region: APAC\n"
        "      window: 90d\n",
    )
    note_dup_slice = _write_m3_review_note(vault, "dup_slice_note", sweep_profile="dup_slices")
    with pytest.raises(CompileError):
        compile_review_note(vault, note_dup_slice, dry_run=True)
    assert lint_vault(vault).ok is False
    (vault / "world" / "sweeps" / "dup_slices.yaml").unlink()

    # Clean up test notes from inbox/ before testing promote collision safety
    for p in list((vault / "inbox").glob("*.md")):
        p.unlink()

    # 5. Prose-only Section 3 (no yaml invariants block) fails promote with zero writes
    note_prose = _write_m3_review_note(
        vault,
        "prose_only",
        sec3="- Always exclude refunded orders.\n",
    )
    with pytest.raises(PromoteError):
        promote_review_note(vault, note_prose, approved_by="alice")
    assert list((vault / "guidance").glob("*.md")) == []
    assert list((vault / "retros").glob("*.md")) == []
    note_prose.unlink()

    # 6. Same slug + same trace_id promoted twice -> collision-safe retros/ and inbox/processed/
    # Also test split Guard #4: volatile total in Section 1 warns only and promotes cleanly!
    note_first = _write_m3_review_note(
        vault,
        "shared_slug",
        trace_id="inv_same",
        sec1="Observed Q3 2025 total revenue was $48,200 due to missing refund filter.\n",
    )
    res_first = promote_review_note(vault, note_first, approved_by="alice")
    assert res_first.retro_id == "retro_inv_same"
    assert res_first.processed_note_relpath == "inbox/processed/shared_slug.md"

    note_second = _write_m3_review_note(
        vault,
        "shared_slug",
        trace_id="inv_same",
        sec2="Always exclude refunded, cancelled, and voided orders from net revenue.\n",
    )
    res_second = promote_review_note(vault, note_second, approved_by="bob")
    assert res_second.retro_id == "retro_inv_same_2"
    assert res_second.processed_note_relpath == "inbox/processed/shared_slug_2.md"
    assert (vault / res_first.retro_relpath).is_file()
    assert (vault / res_second.retro_relpath).is_file()
    assert (vault / res_first.processed_note_relpath).is_file()
    assert (vault / res_second.processed_note_relpath).is_file()
    assert lint_vault(vault).ok is True

    # 7. Updating world/sweeps/regional_default.yaml + compile --card adds the new slice
    _write_sweep_yaml(
        vault,
        "regional_default",
        "name: regional_default\n"
        "slices:\n"
        "  - slice_id: emea_30d\n"
        "    params:\n"
        "      region: EMEA\n"
        "      window: 30d\n"
        "  - slice_id: apac_90d\n"
        "    params:\n"
        "      region: APAC\n"
        "      window: 90d\n"
        "  - slice_id: amer_7d\n"
        "    params:\n"
        "      region: AMER\n"
        "      window: 7d\n",
    )
    compile_card_evalset(vault, "card_net_revenue")
    reloaded = load_checks_spec(vault, "card_net_revenue")
    assert [c.slice_id for c in reloaded.cases] == ["emea_30d", "apac_90d", "amer_7d"]

    # 8. Tampered card on disk fails compile even with --sync-hash
    card_path = vault / "guidance" / "card_net_revenue.md"
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nUnapproved edit.\n",
        encoding="utf-8",
    )
    assert cli_main(
        [
            "compile",
            "--card",
            "card_net_revenue",
            "--sync-hash",
            "--vault",
            str(vault),
        ]
    ) == int(EvalExitCode.ERROR)
    assert "TAMPER_OR_UNAPPROVED" in capsys.readouterr().err
