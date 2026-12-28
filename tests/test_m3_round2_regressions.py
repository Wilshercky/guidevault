"""Regression tests for Astra 6.3 Round-2 findings on M3 Draft PR #8."""

from __future__ import annotations

import json
import sys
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
    verify_checks_spec_freshness,
)
from guidevault.errors import CompileError, EvalRuntimeError, StaleEvalSpecError
from guidevault.evaluator import evaluate_vault_checks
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


class _OrchardSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expr: str


class _OrchardOracle:
    @property
    def kind(self) -> str:
        return "orchard.ref"

    def validate_spec(self, spec: Mapping[str, Any]) -> _OrchardSpec:
        return _OrchardSpec.model_validate(spec)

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


def _write_sweep_raw(vault: Path, name: str, yaml_text: str) -> Path:
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    path = sweeps_dir / f"{name}.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return path


def _write_note(
    vault: Path,
    slug: str,
    *,
    trace_id: str = "inv_r2",
    target_card_id: str = "card_ivy",
    domain: str = "commerce",
    status: str = "draft",
    prompt_template: str = "Describe shade {{shade}}.",
    sweep_profile: str | None = "colors",
    sec3: str = (
        "```yaml invariants\n"
        "- id: inv_resp\n"
        "  label: Mentions shade\n"
        "  kind: core.response_includes_pattern\n"
        "  params:\n"
        '    pattern: "shade"\n'
        "```\n"
    ),
    sec4: str = "<!-- Optional -->\n",
    sec5: str = "- Reviewer: `@alice`\n- [x] Approved\n",
) -> Path:
    sweep_line = f"sweep_profile: {sweep_profile}\n" if sweep_profile is not None else ""
    md = (
        "---\n"
        "note_type: review_note\n"
        f"trace_id: {trace_id}\n"
        f"target_card_id: {target_card_id}\n"
        "title: Ivy rule\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - shade\n"
        f"status: {status}\n"
        f'prompt_template: "{prompt_template}"\n'
        f"{sweep_line}"
        "---\n\n"
        "## 1. What went wrong\n"
        "Shade omitted.\n\n"
        "## 2. General rule\n"
        "Always state the requested shade clearly.\n\n"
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


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def _orchard_thicket_registry() -> DomainPackRegistry:
    reg = DomainPackRegistry(discover=False)
    reg.register(
        DomainPack(
            name="orchard",
            domain="orchard",
            invariant_checkers={},
            oracle_runners={"orchard.ref": _OrchardOracle()},
            sweep_profiles={
                "shared": SweepProfile(
                    name="shared",
                    slices=(SweepSlice(slice_id="o1", params={"shade": "apple"}),),
                )
            },
        )
    )
    reg.register(
        DomainPack(
            name="thicket",
            domain="thicket",
            invariant_checkers={},
            oracle_runners={},
            sweep_profiles={},
        )
    )
    return reg


# --- 1. B3: Markdown emphasis in Section 5 sign-off ---


@pytest.mark.parametrize(
    "emphasized_bad_sec5",
    [
        "**Reviewer:** @reviewer\n",
        "- **Reviewer:**\n",
        "- __Reviewer:__ `@reviewer`\n",
        "*Reviewer:* TODO\n",
        "**@reviewer**\n",
    ],
)
def test_r2_b3_section5_strips_markdown_emphasis_and_rejects_placeholders(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    emphasized_bad_sec5: str,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    _write_note(vault, "emph_bad", sec5=emphasized_bad_sec5)
    before = _snapshot_tree(vault)

    exit_code = cli_main(["promote", "inbox/emph_bad.md", "--vault", str(vault), "--by", "alice"])
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


def test_r2_b3_section5_allows_emphasized_genuine_reviewer(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note = _write_note(
        vault,
        "emph_ok",
        sec5="- **Reviewer:** `@alice_smith`\n- [x] **Approved**\n",
    )
    res = promote_review_note(vault, note, approved_by="alice_smith")
    assert res.card_id == "card_ivy"


# --- 2. B6: Recursive strict bool-vs-int comparison for nested replay params ---


@pytest.mark.parametrize("record_format", ["case_run_record", "invocation_trace"])
@pytest.mark.parametrize(
    ("replay_params", "should_pass"),
    [
        ({"shade": "red", "flags": [1], "choice": {"n": 1}}, True),
        ({"shade": "red", "flags": [True], "choice": {"n": 1}}, False),
        ({"shade": "red", "flags": [1], "choice": {"n": True}}, False),
    ],
)
def test_r2_b6_nested_bool_vs_int_replay_params_rejected(
    tmp_path: Path,
    record_format: str,
    replay_params: dict[str, Any],
    should_pass: bool,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "nested",
        "name: nested\n"
        "slices:\n"
        "  - slice_id: s1\n"
        "    params:\n"
        "      shade: red\n"
        "      flags: [1]\n"
        "      choice:\n"
        "        n: 1\n",
    )
    note = _write_note(vault, "rev_nested", sweep_profile="nested")
    res = promote_review_note(vault, note, approved_by="alice")

    traces = tmp_path / f"{record_format}.jsonl"
    if record_format == "case_run_record":
        row: dict[str, Any] = {
            "eval_id": "card_ivy__s1",
            "invocation_id": "inv_1",
            "params": replay_params,
            "user_prompt": "Describe shade red.",
            "injected_cards": [{"card_id": "card_ivy", "spec_hash": res.card_spec_hash}],
            "final_response": "The shade is red.",
            "session_state_empty": True,
        }
    else:
        row = InvocationTrace(
            invocation_id="card_ivy__s1",
            user_prompt="Describe shade red.",
            matched_cards=(InjectedCardRef(card_id="card_ivy", spec_hash=res.card_spec_hash),),
            final_response="The shade is red.",
            session_state_empty=True,
        ).model_dump(mode="json")
        row["params"] = replay_params
    traces.write_text(json.dumps(row) + "\n", encoding="utf-8")

    if should_pass:
        rep = evaluate_vault_checks(vault, card_ids=("card_ivy",), traces_path=traces)
        assert rep.exit_code is EvalExitCode.PASS
    else:
        with pytest.raises(EvalRuntimeError):
            evaluate_vault_checks(vault, card_ids=("card_ivy",), traces_path=traces)


# --- 3. B8: No fallback across domain change or after deleting vault-backed sweep YAML ---


def test_r2_b8_domain_change_and_deleted_vault_sweep_fail_dry_run_promote_and_compile(
    tmp_path: Path,
) -> None:
    # Part A: Domain change orchard -> thicket with 'shared' only in orchard
    vault_dom = init_vault(tmp_path / "vault_dom")
    reg = _orchard_thicket_registry()
    note_orchard = _write_note(
        vault_dom,
        "v1_orchard",
        domain="orchard",
        sweep_profile="shared",
    )
    promote_review_note(vault_dom, note_orchard, approved_by="alice", registry=reg)

    note_thicket = _write_note(
        vault_dom,
        "v2_thicket",
        trace_id="inv_r2_b",
        domain="thicket",
        sweep_profile="shared",
    )
    with pytest.raises(CompileError):
        compile_review_note(vault_dom, note_thicket, registry=reg, dry_run=True)
    with pytest.raises(CompileError):
        promote_review_note(vault_dom, note_thicket, approved_by="alice", registry=reg)

    # Part B: Deleting vault-backed world/sweeps/colors.yaml fails dry-run, promote, compile
    vault_del = init_vault(tmp_path / "vault_del")
    sweep_file = _write_sweep_raw(
        vault_del,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note1 = _write_note(vault_del, "v1_colors", sweep_profile="colors")
    promote_review_note(vault_del, note1, approved_by="alice")
    sweep_file.unlink()

    note2 = _write_note(vault_del, "v2_colors", trace_id="inv_r2_c", sweep_profile="colors")
    with pytest.raises(CompileError):
        compile_review_note(vault_del, note2, dry_run=True)
    with pytest.raises(CompileError):
        promote_review_note(vault_del, note2, approved_by="alice")
    with pytest.raises(CompileError):
        compile_card_evalset(vault_del, "card_ivy")
    with pytest.raises(CompileError):
        compile_all_evalsets(vault_del)


# --- 4. B10: Import-time exception in --app loader becomes EvalRuntimeError (exit 2) ---


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
def test_r2_b10_app_module_import_runtime_error_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note = _write_note(vault, "v1")
    promote_review_note(vault, note, approved_by="alice")

    bad_mod_dir = tmp_path / "bad_mods"
    bad_mod_dir.mkdir()
    (bad_mod_dir / "_guidevault_r2_exploding_import.py").write_text(
        'raise RuntimeError("scripted app initialization failure")\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "path", [str(bad_mod_dir), *sys.path])

    with pytest.raises(EvalRuntimeError) as exc_info:
        evaluate_vault_checks(
            vault,
            card_ids=("card_ivy",),
            app_spec="_guidevault_r2_exploding_import:app",
        )
    assert exc_info.value.code == "EVAL_RUNTIME_ERROR"
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    exit_code = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_ivy",
            "--app",
            "_guidevault_r2_exploding_import:app",
        ]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    assert "EVAL_RUNTIME_ERROR" in capsys.readouterr().err


# --- 5. Round-2 regression: STALE_EVAL_SPEC on all four tampered states ---


@pytest.mark.parametrize(
    "tamper_mode",
    ["card_hash_only", "self_pin_only", "both_stale", "delete_self_pin"],
)
def test_r2_stale_eval_spec_on_all_four_tampered_states(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tamper_mode: str,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note = _write_note(vault, "v1")
    res = promote_review_note(vault, note, approved_by="alice")

    checks_path = vault / "evalsets" / "card_ivy.checks.json"
    raw = json.loads(checks_path.read_text(encoding="utf-8"))
    stale_digest = "1" * 64

    if tamper_mode == "card_hash_only":
        raw["card_spec_hash"] = stale_digest
    elif tamper_mode == "self_pin_only":
        for inv in raw["property_invariants"]:
            if inv["kind"] == "core.guidance_injected":
                inv["params"]["spec_hash"] = stale_digest
    elif tamper_mode == "both_stale":
        raw["card_spec_hash"] = stale_digest
        for inv in raw["property_invariants"]:
            if inv["kind"] == "core.guidance_injected":
                inv["params"]["spec_hash"] = stale_digest
    elif tamper_mode == "delete_self_pin":
        raw["property_invariants"] = [
            inv for inv in raw["property_invariants"] if inv["kind"] != "core.guidance_injected"
        ]

    checks_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    # lint fails with exit 1 and STALE_EVAL_SPEC (NOT schema_and_ids)
    lint_rep = lint_vault(vault)
    assert lint_rep.ok is False
    assert any(
        v.guard == "approval_integrity" and "STALE_EVAL_SPEC" in v.message
        for v in lint_rep.violations
    )
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "STALE_EVAL_SPEC" in capsys.readouterr().err

    # verify_checks_spec_freshness & eval fail with exit 2 and STALE_EVAL_SPEC
    loaded = load_checks_spec(vault, "card_ivy")
    with pytest.raises(StaleEvalSpecError) as exc_stale:
        verify_checks_spec_freshness(vault, loaded)
    assert exc_stale.value.code == "STALE_EVAL_SPEC"

    traces = tmp_path / "traces.jsonl"
    traces.write_text(
        CaseRunRecord(
            eval_id="card_ivy__red",
            invocation_id="i1",
            params={"shade": "red"},
            user_prompt="Describe shade red.",
            injected_cards=(InjectedCardRef(card_id="card_ivy", spec_hash=res.card_spec_hash),),
            final_response="shade red",
            session_state_empty=True,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    assert cli_main(
        ["eval", "--vault", str(vault), "--card", "card_ivy", "--traces", str(traces)]
    ) == int(EvalExitCode.ERROR)
    assert "STALE_EVAL_SPEC" in capsys.readouterr().err


# --- 6. B7 whitespace dedup ---


def test_r2_b7_whitespace_padded_self_card_id_collapses_without_duplicate(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note = _write_note(
        vault,
        "ws_self",
        target_card_id="ivy",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_self_ws\n"
            "  label: Padded self card id\n"
            "  kind: core.guidance_injected\n"
            "  params:\n"
            '    card_id: " ivy "\n'
            "```\n"
        ),
    )
    art = compile_review_note(vault, note, dry_run=True)
    self_pins = [
        inv
        for inv in art.checks.property_invariants
        if inv.kind == "core.guidance_injected"
        and str(inv.params.get("card_id", "")).strip() == "ivy"
    ]
    assert len(self_pins) == 1
    assert self_pins[0].params["card_id"] == "ivy"
    assert self_pins[0].params["spec_hash"] == art.checks.card_spec_hash


# --- 7. N1 multipart EvalSet drift ---


def test_r2_n1_lint_rejects_multipart_evalset_user_content(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_sweep_raw(
        vault,
        "colors",
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
    )
    note = _write_note(vault, "v1")
    promote_review_note(vault, note, approved_by="alice")

    evalset_path = vault / "evalsets" / "card_ivy.evalset.json"
    data = json.loads(evalset_path.read_text(encoding="utf-8"))
    data["eval_cases"][0]["conversation"][0]["user_content"]["parts"].append(
        {"text": "Extra appended part"}
    )
    evalset_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)
    assert "evalset.json" in capsys.readouterr().err


# --- 8. N3 pack & oracle semantic lint validation ---


@pytest.mark.parametrize("status", ["draft", "active"])
def test_r2_n3_lint_validates_pack_invariants_and_oracle_specs(
    tmp_path: Path,
    status: str,
) -> None:
    reg = _orchard_thicket_registry()

    # 1. Unknown invariant in registered orchard pack (orchard.ghost)
    v1 = init_vault(tmp_path / f"v_inv_{status}")
    _write_note(
        v1,
        "bad_pack_inv",
        domain="orchard",
        status=status,
        sweep_profile="shared",
        sec3=(
            "```yaml invariants\n"
            "- id: inv_orch\n"
            "  label: Ghost orchard invariant\n"
            "  kind: orchard.ghost\n"
            "  params: {}\n"
            "```\n"
        ),
    )
    r1 = lint_vault(v1, registry=reg)
    if status == "draft":
        assert r1.ok is True
        assert any(
            w.severity is LintSeverity.WARNING and "orchard.ghost" in w.message for w in r1.warnings
        )
    else:
        assert r1.ok is False
        assert any(
            v.severity is LintSeverity.ERROR and "orchard.ghost" in v.message for v in r1.violations
        )

    # 2. Unknown oracle kind (orchard.missing) & extra oracle spec key
    v2 = init_vault(tmp_path / f"v_oracle_{status}")
    _write_note(
        v2,
        "bad_oracle_kind",
        domain="orchard",
        status=status,
        sweep_profile="shared",
        sec3="<!-- oracle only -->\n",
        sec4=('```yaml oracle\nkind: orchard.missing\nspec:\n  expr: "x"\n```\n'),
    )
    r2 = lint_vault(v2, registry=reg)
    if status == "draft":
        assert r2.ok is True
        assert any(
            w.severity is LintSeverity.WARNING and "orchard.missing" in w.message
            for w in r2.warnings
        )
    else:
        assert r2.ok is False
        assert any(
            v.severity is LintSeverity.ERROR and "orchard.missing" in v.message
            for v in r2.violations
        )

    v3 = init_vault(tmp_path / f"v_oracle_spec_{status}")
    _write_note(
        v3,
        "bad_oracle_spec",
        domain="orchard",
        status=status,
        sweep_profile="shared",
        sec3="<!-- oracle only -->\n",
        sec4=(
            '```yaml oracle\nkind: orchard.ref\nspec:\n  expr: "x"\n  unexpected_key: 123\n```\n'
        ),
    )
    r3 = lint_vault(v3, registry=reg)
    if status == "draft":
        assert r3.ok is True
        assert any(
            w.severity is LintSeverity.WARNING and "unexpected_key" in w.message
            for w in r3.warnings
        )
    else:
        assert r3.ok is False
        assert any(
            v.severity is LintSeverity.ERROR and "unexpected_key" in v.message
            for v in r3.violations
        )
