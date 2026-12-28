"""Regression tests for Astra 6.3 Round-1 findings on M3 Draft PR #8 (B1-B11, N1-N3)."""

from __future__ import annotations

import json
import sys
import types as pytypes
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from guidevault.cli import main as cli_main
from guidevault.compiler import (
    compile_review_note,
    load_checks_spec,
    verify_checks_spec_freshness,
)
from guidevault.errors import (
    CompileError,
    EvalRuntimeError,
    MissingDomainPackError,
    StaleEvalSpecError,
    UnknownCheckKindError,
)
from guidevault.evaluator import evaluate_vault_checks
from guidevault.invariants import get_core_invariant_checker
from guidevault.lint import LintSeverity, lint_vault
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    EvalExitCode,
    InjectedCardRef,
    InvocationTrace,
    SweepProfile,
    SweepSlice,
)
from guidevault.promote import promote_review_note
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.vault import init_vault, load_approvals
from tests._optional_deps import has_google_adk


class _EchoOracleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expr: str


class _EchoOracleRunner:
    def __init__(self, kind_name: str) -> None:
        self._kind = kind_name

    @property
    def kind(self) -> str:
        return self._kind

    def validate_spec(self, spec: Mapping[str, Any]) -> _EchoOracleSpec:
        return _EchoOracleSpec.model_validate(spec)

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
            details={"params": dict(record.params)},
        )


def _write_sweep(vault: Path, name: str, slices: list[tuple[str, dict[str, Any]]]) -> Path:
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"name: {name}", "slices:"]
    for sid, params in slices:
        lines.append(f"  - slice_id: {sid}")
        lines.append("    params:")
        for k, v in params.items():
            lines.append(f"      {k}: {v}")
    path = sweeps_dir / f"{name}.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_note(
    vault: Path,
    slug: str,
    *,
    trace_id: str = "inv_r1",
    target_card_id: str = "card_shade",
    domain: str = "commerce",
    status: str = "draft",
    prompt_template: str = "Describe shade {{shade}}.",
    sweep_profile: str | None = "colors",
    sec1: str = "Agent omitted shade qualifier.\n",
    sec2: str = "Always include the requested shade qualifier in answers.\n",
    sec3: str = (
        "```yaml invariants\n"
        "- id: inv_resp\n"
        "  label: Response mentions shade\n"
        "  kind: core.response_includes_pattern\n"
        "  params:\n"
        '    pattern: "shade"\n'
        "```\n"
    ),
    sec4: str = "<!-- Optional -->\n",
    sec5: str = "- Reviewer: `@alice`\n- [x] Verified\n",
) -> Path:
    sweep_line = f"sweep_profile: {sweep_profile}\n" if sweep_profile is not None else ""
    md = (
        "---\n"
        "note_type: review_note\n"
        f"trace_id: {trace_id}\n"
        f"target_card_id: {target_card_id}\n"
        "title: Shade qualifier rule\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - shade\n"
        f"status: {status}\n"
        f'prompt_template: "{prompt_template}"\n'
        f"{sweep_line}"
        "---\n\n"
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


def _setup_promoted_shade_vault(tmp_path: Path) -> tuple[Path, str]:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"}), ("blue", {"shade": "blue"})])
    note = _write_note(vault, "rev_shade")
    res = promote_review_note(vault, note, approved_by="alice")
    return vault, res.card_spec_hash


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.is_symlink():
            snap[p.relative_to(root).as_posix()] = p.read_bytes()
    return snap


# --- B1: Eval --output must never overwrite protected vault paths ---


@pytest.mark.parametrize(
    "protected_rel",
    [
        "state/approvals.jsonl",
        "state/traces.jsonl",
        "state/audit_events.jsonl",
        "state/traces/inv_01.json",
        "guidance/card_shade.md",
        "inbox/evil.md",
        "retros/r1.md",
        "evalsets/card_shade.checks.json",
        "world/sweeps/colors.yaml",
    ],
)
def test_b1_eval_output_rejects_protected_vault_paths_and_preserves_ledger(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    protected_rel: str,
) -> None:
    vault, spec_hash = _setup_promoted_shade_vault(tmp_path)
    ledger_path = vault / "state" / "approvals.jsonl"
    original_ledger = ledger_path.read_bytes()

    traces = tmp_path / "cases.jsonl"
    recs = [
        CaseRunRecord(
            eval_id=f"card_shade__{s}",
            invocation_id=f"inv_{s}",
            params={"shade": s},
            user_prompt=f"Describe shade {s}.",
            injected_cards=(InjectedCardRef(card_id="card_shade", spec_hash=spec_hash),),
            final_response=f"The shade is {s}.",
            session_state_empty=True,
        ).model_dump_json()
        for s in ("red", "blue")
    ]
    traces.write_text("\n".join(recs) + "\n", encoding="utf-8")

    exit_code = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_shade",
            "--traces",
            str(traces),
            "--output",
            protected_rel,
        ]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    assert "PATH_FENCE_VIOLATION" in capsys.readouterr().err
    assert ledger_path.read_bytes() == original_ledger

    # Ordinary custom in-vault report path still succeeds
    ok_exit = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_shade",
            "--traces",
            str(traces),
            "--output",
            "reports/custom_eval.json",
        ]
    )
    assert ok_exit == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert (vault / "reports" / "custom_eval.json").is_file()


# --- B2: Promotion must not silently overwrite another Guidance Card ---


def test_b2_promote_rejects_occupied_destination_belonging_to_different_card(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])
    # guidance/ivy.md already exists with id: fern (status: draft, lint-clean!)
    ivy_path = vault / "guidance" / "ivy.md"
    ivy_path.write_text(
        "---\n"
        "id: fern\n"
        "title: Fern card\n"
        "domain: commerce\n"
        "tags:\n"
        "  - shade\n"
        "status: draft\n"
        "---\n"
        "Original fern guidance rule.\n",
        encoding="utf-8",
    )
    _write_note(vault, "rev_ivy", target_card_id="ivy")
    assert lint_vault(vault).ok is True

    before = _snapshot_tree(vault)
    exit_code = cli_main(["promote", "inbox/rev_ivy.md", "--vault", str(vault), "--by", "alice"])
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert _snapshot_tree(vault) == before
    assert "Original fern guidance rule." in ivy_path.read_text(encoding="utf-8")


# --- B3: Section 5 rejects placeholder, empty reviewer, and bare unchecked box ---


@pytest.mark.parametrize(
    "bad_sec5",
    [
        "@reviewer\n",
        "- Reviewer:\n",
        "Reviewer:   \n",
        "- Reviewer: TODO\n",
        "[ ] approve\n",
        "<!-- comment only -->\n",
    ],
)
def test_b3_section5_rejects_placeholder_empty_reviewer_and_bare_unchecked_box(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_sec5: str,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])
    _write_note(vault, "rev_bad_s5", sec5=bad_sec5)

    before = _snapshot_tree(vault)
    exit_code = cli_main(["promote", "inbox/rev_bad_s5.md", "--vault", str(vault), "--by", "alice"])
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


# --- B4: Archive / mid-commit failure leaves zero partial writes and no Approval Record ---


def test_b4_regular_file_at_inbox_processed_blocks_preflight_with_zero_writes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])
    _write_note(vault, "rev_blocked")
    (vault / "inbox" / "processed").write_text("blocker file\n", encoding="utf-8")

    before = _snapshot_tree(vault)
    exit_code = cli_main(
        ["promote", "inbox/rev_blocked.md", "--vault", str(vault), "--by", "alice"]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


def test_b4_simulated_mid_commit_write_failure_rolls_back_all_files_and_no_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import guidevault.promote as promote_mod

    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])
    note_path = _write_note(vault, "rev_fail_mid")

    before = _snapshot_tree(vault)
    real_write = promote_mod.atomic_write_text

    def _fail_on_checks(target: Path, content: str) -> None:
        if target.name.endswith(".checks.json"):
            raise OSError("Simulated disk full writing checks.json")
        real_write(target, content)

    monkeypatch.setattr(promote_mod, "atomic_write_text", _fail_on_checks)

    with pytest.raises(OSError, match="Simulated disk full"):
        promote_review_note(vault, note_path, approved_by="alice")

    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()
    assert note_path.is_file()


# --- B5: Mixed invocation_ids in CaseRunRecord.audit_events fail closed ---


def test_b5_case_run_record_rejects_mismatched_audit_event_invocation_id(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValidationError, match="invocation_id"):
        CaseRunRecord(
            eval_id="card_shade__red",
            invocation_id="inv_early",
            params={"shade": "red"},
            user_prompt="Describe shade red.",
            audit_events=({"invocation_id": "other", "verdict": "allow"},),
        )

    vault, spec_hash = _setup_promoted_shade_vault(tmp_path)
    traces = tmp_path / "mixed_audit.jsonl"
    raw_bad = {
        "eval_id": "card_shade__red",
        "invocation_id": "inv_early",
        "params": {"shade": "red"},
        "user_prompt": "Describe shade red.",
        "injected_cards": [{"card_id": "card_shade", "spec_hash": spec_hash}],
        "final_response": "The shade is red.",
        "audit_events": [{"invocation_id": "other", "verdict": "allow"}],
        "session_state_empty": True,
    }
    raw_good = {
        "eval_id": "card_shade__blue",
        "invocation_id": "inv_late",
        "params": {"shade": "blue"},
        "user_prompt": "Describe shade blue.",
        "injected_cards": [{"card_id": "card_shade", "spec_hash": spec_hash}],
        "final_response": "The shade is blue.",
        "audit_events": [{"invocation_id": "inv_late", "verdict": "allow"}],
        "session_state_empty": True,
    }
    traces.write_text(json.dumps(raw_bad) + "\n" + json.dumps(raw_good) + "\n", encoding="utf-8")

    exit_code = cli_main(
        ["eval", "--vault", str(vault), "--card", "card_shade", "--traces", str(traces)]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()


# --- B6: Replay rejects conflicting, extra-key, and partial params across both JSONL formats ---


@pytest.mark.parametrize("record_format", ["case_run_record", "invocation_trace"])
@pytest.mark.parametrize(
    ("override_params", "should_pass"),
    [
        (None, True),
        ({}, True),
        ({"shade": "red"}, True),
        ({"shade": "violet"}, False),
        ({"shade": "red", "extra": "x"}, False),
        ({"other": "red"}, False),
    ],
)
def test_b6_replay_param_agreement_enforced_for_both_jsonl_formats(
    tmp_path: Path,
    record_format: str,
    override_params: dict[str, Any] | None,
    should_pass: bool,
) -> None:
    vault, spec_hash = _setup_promoted_shade_vault(tmp_path)
    traces = tmp_path / f"{record_format}.jsonl"

    rows: list[str] = []
    for s in ("red", "blue"):
        p_val = override_params if s == "red" else {"shade": "blue"}
        if record_format == "case_run_record":
            row: dict[str, Any] = {
                "eval_id": f"card_shade__{s}",
                "invocation_id": f"inv_{s}",
                "user_prompt": f"Describe shade {s}.",
                "injected_cards": [{"card_id": "card_shade", "spec_hash": spec_hash}],
                "final_response": f"The shade is {s}.",
                "session_state_empty": True,
            }
            if p_val is not None:
                row["params"] = p_val
        else:
            row = InvocationTrace(
                invocation_id=f"card_shade__{s}",
                user_prompt=f"Describe shade {s}.",
                matched_cards=(InjectedCardRef(card_id="card_shade", spec_hash=spec_hash),),
                final_response=f"The shade is {s}.",
                session_state_empty=True,
            ).model_dump(mode="json")
            if p_val is not None:
                row["params"] = p_val
        rows.append(json.dumps(row))
    traces.write_text("\n".join(rows) + "\n", encoding="utf-8")

    if should_pass:
        rep = evaluate_vault_checks(vault, card_ids=("card_shade",), traces_path=traces)
        assert rep.exit_code is EvalExitCode.PASS
    else:
        with pytest.raises(EvalRuntimeError):
            evaluate_vault_checks(vault, card_ids=("card_shade",), traces_path=traces)


def test_b6_replay_rejects_partial_params_mapping(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "multi", [("s1", {"region": "EMEA", "window": "30d"})])
    note = _write_note(
        vault,
        "rev_multi",
        target_card_id="card_multi",
        prompt_template="Check {{region}} over {{window}}.",
        sweep_profile="multi",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_ok\n"
            "  label: Response has check\n"
            "  kind: core.response_includes_pattern\n"
            "  params:\n"
            '    pattern: "ok"\n'
            "```\n"
        ),
    )
    res = promote_review_note(vault, note, approved_by="alice")
    traces = tmp_path / "partial.jsonl"
    rec = CaseRunRecord(
        eval_id="card_multi__s1",
        invocation_id="inv_1",
        params={"region": "EMEA"},  # missing 'window'!
        user_prompt="Check EMEA over 30d.",
        injected_cards=(InjectedCardRef(card_id="card_multi", spec_hash=res.card_spec_hash),),
        final_response="ok",
        session_state_empty=True,
    )
    traces.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(EvalRuntimeError):
        evaluate_vault_checks(vault, card_ids=("card_multi",), traces_path=traces)


# --- B7: Required core.guidance_injected cannot disappear or be silently rewritten ---


def test_b7_deleting_auto_guidance_injected_fails_lint_and_eval(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _ = _setup_promoted_shade_vault(tmp_path)
    checks_path = vault / "evalsets" / "card_shade.checks.json"
    raw = json.loads(checks_path.read_text(encoding="utf-8"))
    raw["property_invariants"] = [
        inv for inv in raw["property_invariants"] if inv["kind"] != "core.guidance_injected"
    ]
    checks_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    # Freshness gate rejects missing required self-card core.guidance_injected with STALE_EVAL_SPEC
    loaded = load_checks_spec(vault, "card_shade")
    with pytest.raises(StaleEvalSpecError) as exc_stale:
        verify_checks_spec_freshness(vault, loaded)
    assert exc_stale.value.code == "STALE_EVAL_SPEC"

    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "STALE_EVAL_SPEC" in capsys.readouterr().err

    traces = tmp_path / "no_cards.jsonl"
    traces.write_text(
        CaseRunRecord(
            eval_id="card_shade__red",
            invocation_id="i1",
            params={"shade": "red"},
            user_prompt="Describe shade red.",
            injected_cards=(),
            final_response="shade red",
            session_state_empty=True,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(
        ["eval", "--vault", str(vault), "--card", "card_shade", "--traces", str(traces)]
    ) == int(EvalExitCode.ERROR)
    capsys.readouterr()


def test_b7_authored_self_guidance_injected_bad_hash_rejected_and_no_duplicates(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])

    # Self-targeted core.guidance_injected with bad spec_hash -> CompileError (never rewritten!)
    note_bad = _write_note(
        vault,
        "bad_hash_self",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_self_bad\n"
            "  label: Bad self hash\n"
            "  kind: core.guidance_injected\n"
            "  params:\n"
            "    card_id: card_shade\n"
            "    spec_hash: bad\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError):
        compile_review_note(vault, note_bad, dry_run=True)

    # Mismatched valid 64-hex hash -> CompileError
    note_wrong_hex = _write_note(
        vault,
        "wrong_hex_self",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_self_wrong\n"
            "  label: Wrong hex hash\n"
            "  kind: core.guidance_injected\n"
            "  params:\n"
            "    card_id: card_shade\n"
            f"    spec_hash: {'0' * 64}\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError):
        compile_review_note(vault, note_wrong_hex, dry_run=True)

    # Authored self-card (without hash) + distinct other-card check -> no duplicate self-card check,
    # other-card check preserved!
    note_dedup = _write_note(
        vault,
        "dedup_self_and_other",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_self\n"
            "  label: Self check\n"
            "  kind: core.guidance_injected\n"
            "  params:\n"
            "    card_id: card_shade\n"
            "- id: inv_other\n"
            "  label: Companion card injected\n"
            "  kind: core.guidance_injected\n"
            "  params:\n"
            "    card_id: card_companion\n"
            "```\n"
        ),
    )
    art = compile_review_note(vault, note_dedup, dry_run=True)
    self_checks = [
        inv
        for inv in art.checks.property_invariants
        if inv.kind == "core.guidance_injected" and inv.params.get("card_id") == "card_shade"
    ]
    other_checks = [
        inv
        for inv in art.checks.property_invariants
        if inv.kind == "core.guidance_injected" and inv.params.get("card_id") == "card_companion"
    ]
    assert len(self_checks) == 1
    assert self_checks[0].params["spec_hash"] == art.checks.card_spec_hash
    assert len(other_checks) == 1


# --- B8: Amendment fails on missing sweep profile & deterministic domain-owned sweep resolution ---


def test_b8_amendment_with_missing_sweep_profile_fails_and_domain_owns_shared_sweep(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _ = _setup_promoted_shade_vault(tmp_path)
    _write_note(
        vault,
        "amend_missing",
        trace_id="inv_r2",
        sweep_profile="missing",
    )

    assert cli_main(
        ["compile", "inbox/amend_missing.md", "--dry-run", "--vault", str(vault)]
    ) == int(EvalExitCode.ERROR)
    capsys.readouterr()

    before_checks = load_checks_spec(vault, "card_shade")
    assert cli_main(
        ["promote", "inbox/amend_missing.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert load_checks_spec(vault, "card_shade") == before_checks

    # Two packs sharing sweep profile name 'shared' resolve by owning domain regardless of order
    pack_alpha = DomainPack(
        name="alpha",
        domain="alpha",
        invariant_checkers={},
        oracle_runners={},
        sweep_profiles={
            "shared": SweepProfile(
                name="shared",
                slices=(SweepSlice(slice_id="alpha_s1", params={"shade": "amber"}),),
            )
        },
    )
    pack_beta = DomainPack(
        name="beta",
        domain="beta",
        invariant_checkers={},
        oracle_runners={},
        sweep_profiles={
            "shared": SweepProfile(
                name="shared",
                slices=(SweepSlice(slice_id="beta_s1", params={"shade": "cobalt"}),),
            )
        },
    )
    for order in ((pack_alpha, pack_beta), (pack_beta, pack_alpha)):
        reg = DomainPackRegistry(discover=False)
        for p in order:
            reg.register(p)
        note_beta = _write_note(
            vault,
            "beta_shared",
            domain="beta",
            sweep_profile="shared",
        )
        art = compile_review_note(vault, note_beta, registry=reg, dry_run=True)
        assert [c.slice_id for c in art.checks.cases] == ["beta_s1"]
        assert art.checks.cases[0].params == {"shade": "cobalt"}


# --- B9: Missing invariant pack -> MISSING_DOMAIN_PACK; unknown kind -> UNKNOWN_CHECK_KIND ---


def test_b9_missing_invariant_pack_vs_unknown_kind_in_registered_pack(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])
    note = _write_note(
        vault,
        "fern_ghost",
        domain="fern",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_fern\n"
            "  label: Fern ghost check\n"
            "  kind: fern.ghost\n"
            "  params: {}\n"
            "```\n"
        ),
    )

    # No 'fern' pack registered -> MISSING_DOMAIN_PACK
    reg_empty = DomainPackRegistry(discover=False)
    with pytest.raises(MissingDomainPackError) as exc_mdp:
        compile_review_note(vault, note, registry=reg_empty, dry_run=True)
    assert exc_mdp.value.code == "MISSING_DOMAIN_PACK"

    # 'fern' pack registered without 'fern.ghost' -> UNKNOWN_CHECK_KIND
    reg_with_fern = DomainPackRegistry(discover=False)
    reg_with_fern.register(
        DomainPack(
            name="fern",
            domain="fern",
            invariant_checkers={},
            oracle_runners={},
            sweep_profiles={},
        )
    )
    with pytest.raises(UnknownCheckKindError) as exc_unk:
        compile_review_note(vault, note, registry=reg_with_fern, dry_run=True)
    assert exc_unk.value.code == "UNKNOWN_CHECK_KIND"


# --- B10: ADK execution error exits 2 with typed EvalRuntimeError ---


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
def test_b10_adk_llm_runtime_error_exits_2_not_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse

    vault, _ = _setup_promoted_shade_vault(tmp_path)

    class _ExplodingLlm(BaseLlm):
        model: str = "exploding-offline-llm"

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del llm_request, stream
            raise RuntimeError("boom inside offline LLM")
            yield  # pragma: no cover

    agent = LlmAgent(name="boom_agent", model=_ExplodingLlm(), instruction="Base.")
    app = App(name="boom_app", root_agent=agent, plugins=[])

    mod_name = "_guidevault_test_boom_app_mod"
    fake_mod = pytypes.ModuleType(mod_name)
    fake_mod.__dict__["app"] = app
    monkeypatch.setitem(sys.modules, mod_name, fake_mod)

    with pytest.raises(EvalRuntimeError) as exc_info:
        evaluate_vault_checks(vault, card_ids=("card_shade",), app_spec=f"{mod_name}:app")
    assert exc_info.value.code == "EVAL_RUNTIME_ERROR"
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    exit_code = cli_main(
        ["eval", "--vault", str(vault), "--card", "card_shade", "--app", f"{mod_name}:app"]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    assert "EVAL_RUNTIME_ERROR" in capsys.readouterr().err


# --- B11: Unhashable YAML mapping keys & huge regex quantifiers produce typed errors (exit 2) ---


def test_b11_unhashable_yaml_keys_and_regex_overflow_return_typed_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])

    # 1. Unhashable YAML mapping key {[a, b]: c}
    note_unhashable = _write_note(
        vault,
        "unhashable",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_bad_key\n"
            "  label: Bad YAML key\n"
            "  kind: core.tool_called\n"
            "  params: {[a, b]: c}\n"
            "```\n"
        ),
    )
    with pytest.raises(CompileError):
        compile_review_note(vault, note_unhashable, dry_run=True)
    assert cli_main(["compile", "inbox/unhashable.md", "--dry-run", "--vault", str(vault)]) == int(
        EvalExitCode.ERROR
    )
    assert "COMPILE_ERROR" in capsys.readouterr().err

    # 2. Overflowing regex quantifier a{9999999999999}
    checker = get_core_invariant_checker("core.response_includes_pattern")
    with pytest.raises(ValidationError):
        checker.validate_params({"pattern": "a{9999999999999}"})

    note_overflow = _write_note(
        vault,
        "regex_overflow",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_overflow\n"
            "  label: Huge regex\n"
            "  kind: core.response_includes_pattern\n"
            "  params:\n"
            '    pattern: "a{9999999999999}"\n'
            "```\n"
        ),
    )
    with pytest.raises(CompileError):
        compile_review_note(vault, note_overflow, dry_run=True)
    assert cli_main(
        ["compile", "inbox/regex_overflow.md", "--dry-run", "--vault", str(vault)]
    ) == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in capsys.readouterr().err


# --- N1: EvalSet / checks.json pair consistency ---


def test_n1_lint_detects_evalset_and_checks_case_drift(tmp_path: Path) -> None:
    vault, _ = _setup_promoted_shade_vault(tmp_path)
    evalset_path = vault / "evalsets" / "card_shade.evalset.json"
    data = json.loads(evalset_path.read_text(encoding="utf-8"))
    # Mutate expanded prompt in evalset.json so it drifts from checks.json
    data["eval_cases"][0]["conversation"][0]["user_content"]["parts"][0]["text"] = "Drifted prompt"
    evalset_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    report = lint_vault(vault)
    assert report.ok is False
    assert any(
        v.guard == "schema_and_ids" and "card_shade.evalset.json" in v.path
        for v in report.violations
    )


# --- N2: Strict owning-domain oracle resolution ---


def test_n2_oracle_resolution_fails_closed_when_domain_pack_missing_no_cross_domain_fallback(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep(vault, "colors", [("red", {"shade": "red"})])

    reg = DomainPackRegistry(discover=False)
    reg.register(
        DomainPack(
            name="meadow",
            domain="meadow",
            invariant_checkers={},
            oracle_runners={"meadow.check": _EchoOracleRunner("meadow.check")},
            sweep_profiles={},
        )
    )

    # Note domain is 'fern' (no fern pack), referencing meadow.check -> MUST NOT fall back to meadow
    note = _write_note(
        vault,
        "cross_domain_oracle",
        domain="fern",
        sec3="<!-- oracle only -->\n",
        sec4=('```yaml oracle\nkind: meadow.check\nspec:\n  expr: "shade = :shade"\n```\n'),
    )
    with pytest.raises(MissingDomainPackError) as exc_mdp:
        compile_review_note(vault, note, registry=reg, dry_run=True)
    assert exc_mdp.value.code == "MISSING_DOMAIN_PACK"


# --- N3: Lint surfaces invalid explicitly tagged structured blocks ---


def test_n3_lint_flags_invalid_tagged_structured_blocks_draft_warn_active_error(
    tmp_path: Path,
) -> None:
    # Draft with unknown core.ghost -> WARNING (lint passes with warning)
    v_draft = init_vault(tmp_path / "v_draft")
    _write_note(
        v_draft,
        "bad_draft",
        status="draft",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_ghost\n"
            "  label: Ghost check\n"
            "  kind: core.ghost\n"
            "  params: {}\n"
            "```\n"
        ),
    )
    r_draft = lint_vault(v_draft)
    assert r_draft.ok is True
    assert any(
        w.severity is LintSeverity.WARNING and "core.ghost" in w.message for w in r_draft.warnings
    )

    # Active with unknown core.ghost -> ERROR (lint fails!)
    v_active = init_vault(tmp_path / "v_active")
    _write_note(
        v_active,
        "bad_active",
        status="active",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_ghost\n"
            "  label: Ghost check\n"
            "  kind: core.ghost\n"
            "  params: {}\n"
            "```\n"
        ),
    )
    r_active = lint_vault(v_active)
    assert r_active.ok is False
    assert any(
        v.severity is LintSeverity.ERROR and "core.ghost" in v.message for v in r_active.violations
    )
