"""Regression tests for Astra 6.3 Round-3 surgical blockers (B3 and B8)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.compiler import (
    compile_all_evalsets,
    compile_card_evalset,
    compile_review_note,
    load_checks_spec,
)
from guidevault.errors import CompileError
from guidevault.lint import lint_vault
from guidevault.models import EvalExitCode, SweepProfile, SweepSlice
from guidevault.promote import promote_review_note
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.vault import init_vault, load_approvals


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }


def _write_note(
    vault: Path,
    slug: str,
    *,
    trace_id: str = "inv_r3",
    target_card_id: str = "card_local",
    domain: str = "commerce",
    prompt_template: str = "Describe shade {{shade}}.",
    sweep_profile: str | None = "local",
    sec3: str,
    sec5: str = "- Reviewer: `@alice`\n- [x] Approved\n",
) -> Path:
    sweep_line = f"sweep_profile: {sweep_profile}\n" if sweep_profile is not None else ""
    md = (
        "---\n"
        "note_type: review_note\n"
        f"trace_id: {trace_id}\n"
        f"target_card_id: {target_card_id}\n"
        "title: Local inline sweep rule\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - shade\n"
        "status: draft\n"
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
        "<!-- Optional -->\n\n"
        "## 5. Human sign-off\n"
        f"{sec5}"
    )
    path = vault / "inbox" / f"{slug}.md"
    path.write_text(md, encoding="utf-8")
    return path


_BASE_INVARIANT = (
    "```yaml invariants\n"
    "- id: inv_resp\n"
    "  label: Mentions shade\n"
    "  kind: core.response_includes_pattern\n"
    "  params:\n"
    '    pattern: "shade"\n'
    "```\n"
)

_SINGLE_INLINE_SWEEP = (
    _BASE_INVARIANT
    + "\n"
    + "```yaml sweep\n"
    + "name: local\n"
    + "slices:\n"
    + "  - slice_id: red\n"
    + "    params:\n"
    + "      shade: red\n"
    + "```\n"
)

_TWO_INLINE_SWEEPS = (
    _BASE_INVARIANT
    + "\n"
    + "```yaml sweep\n"
    + "name: local\n"
    + "slices:\n"
    + "  - slice_id: red\n"
    + "    params:\n"
    + "      shade: red\n"
    + "```\n\n"
    + "```yaml sweep\n"
    + "name: other\n"
    + "slices:\n"
    + "  - slice_id: blue\n"
    + "    params:\n"
    + "      shade: blue\n"
    + "```\n"
)

_TWO_INLINE_SWEEPS_OTHER_FIRST = (
    _BASE_INVARIANT
    + "\n"
    + "```yaml sweep\n"
    + "name: other\n"
    + "slices:\n"
    + "  - slice_id: blue\n"
    + "    params:\n"
    + "      shade: blue\n"
    + "```\n\n"
    + "```yaml sweep\n"
    + "name: local\n"
    + "slices:\n"
    + "  - slice_id: red\n"
    + "    params:\n"
    + "      shade: red\n"
    + "```\n"
)


# --- B3: Unchecked box inside Markdown emphasis ---


@pytest.mark.parametrize(
    "bad_sec5",
    [
        "**[ ] approve**\n",
        "- **[ ] approve**\n",
        "_[ ] approve_\n",
        "`[ ] approve`\n",
        "- **_[ ] verify rule_**\n",
        "- **[x] Reviewer: `@reviewer`**\n",
    ],
)
def test_r3_b3_unchecked_box_inside_markdown_emphasis_fails_with_zero_writes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_sec5: str,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_note(vault, "emph_unchecked", sec3=_SINGLE_INLINE_SWEEP, sec5=bad_sec5)
    before = _snapshot_tree(vault)

    exit_code = cli_main(
        ["promote", "inbox/emph_unchecked.md", "--vault", str(vault), "--by", "alice"]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    capsys.readouterr()
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


@pytest.mark.parametrize(
    "good_sec5",
    [
        "- **[x] Approved by alice**\n",
        "**Approved by alice**\n",
        "- Reviewer: `@alice`\n- [x] Verified parametric rule\n",
    ],
)
def test_r3_b3_genuine_emphasized_and_checked_approvals_still_pass(
    tmp_path: Path,
    good_sec5: str,
) -> None:
    vault = init_vault(tmp_path / "vault")
    note = _write_note(vault, "emph_good", sec3=_SINGLE_INLINE_SWEEP, sec5=good_sec5)
    res = promote_review_note(vault, note, approved_by="alice")
    assert res.card_id == "card_local"


# --- B8: Explicitly selected inline Sweep Profile full lifecycle & fail-closed controls ---


@pytest.mark.parametrize(
    ("label", "sec3_body"),
    [
        ("single_inline", _SINGLE_INLINE_SWEEP),
        ("two_inline_disambiguated", _TWO_INLINE_SWEEPS),
        ("two_inline_other_first", _TWO_INLINE_SWEEPS_OTHER_FIRST),
    ],
)
def test_r3_b8_named_inline_sweep_full_compile_promote_and_sync_hash_lifecycle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    label: str,
    sec3_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_{label}")
    _write_note(vault, "rev_inline", sweep_profile="local", sec3=sec3_body)

    # 1. compile --dry-run (0)
    assert cli_main(["compile", "inbox/rev_inline.md", "--dry-run", "--vault", str(vault)]) == int(
        EvalExitCode.PASS
    )
    capsys.readouterr()

    # 2. promote (0)
    assert cli_main(
        ["promote", "inbox/rev_inline.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    # 3. initial lint (0)
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    # 4. compile --card (0) and compile --all (0)
    assert cli_main(["compile", "--card", "card_local", "--vault", str(vault)]) == int(
        EvalExitCode.PASS
    )
    capsys.readouterr()
    assert cli_main(["compile", "--all", "--vault", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    # 5. edit active card -> approve -> compile --card --sync-hash (0) -> lint (0)
    card_path = vault / "guidance" / "card_local.md"
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nAdditional parametric clarification.\n",
        encoding="utf-8",
    )
    assert cli_main(["approve", "card_local", "--vault", str(vault), "--by", "alice"]) == int(
        EvalExitCode.PASS
    )
    capsys.readouterr()

    assert cli_main(
        ["compile", "--card", "card_local", "--sync-hash", "--vault", str(vault)]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert lint_vault(vault).ok is True


def test_r3_b8_deleted_vault_sweep_and_cross_domain_inline_still_fail_closed(
    tmp_path: Path,
) -> None:
    # 1. Deleted vault-backed world/sweeps/colors.yaml still fails closed
    vault_del = init_vault(tmp_path / "vault_del")
    sweeps_dir = vault_del / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: red\n    params:\n      shade: red\n",
        encoding="utf-8",
    )
    n1 = _write_note(vault_del, "v1_colors", sweep_profile="colors", sec3=_BASE_INVARIANT)
    promote_review_note(vault_del, n1, approved_by="alice")
    colors_yaml.unlink()

    with pytest.raises(CompileError):
        compile_card_evalset(vault_del, "card_local")
    with pytest.raises(CompileError):
        compile_all_evalsets(vault_del)

    # 2. Cross-domain orchard -> thicket must NOT reuse archived orchard inline/pack profile
    vault_dom = init_vault(tmp_path / "vault_dom")
    reg = DomainPackRegistry(discover=False)
    reg.register(
        DomainPack(
            name="orchard",
            domain="orchard",
            invariant_checkers={},
            oracle_runners={},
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
    n_orch = _write_note(
        vault_dom,
        "v1_orchard",
        domain="orchard",
        sweep_profile="local",
        sec3=_SINGLE_INLINE_SWEEP,
    )
    promote_review_note(vault_dom, n_orch, approved_by="alice", registry=reg)

    n_thicket = _write_note(
        vault_dom,
        "v2_thicket",
        trace_id="inv_r3_b",
        domain="thicket",
        sweep_profile="local",
        sec3=_BASE_INVARIANT,
    )
    with pytest.raises(CompileError):
        compile_review_note(vault_dom, n_thicket, registry=reg, dry_run=True)
    with pytest.raises(CompileError):
        promote_review_note(vault_dom, n_thicket, approved_by="alice", registry=reg)


# --- Round-4 B8: Unselected / superseded archived inline Sweep Profile isolation ---


def _inline_sweep_block(name: str, slice_id: str, shade: str) -> str:
    return (
        "```yaml sweep\n"
        f"name: {name}\n"
        "slices:\n"
        f"  - slice_id: {slice_id}\n"
        "    params:\n"
        f"      shade: {shade}\n"
        "```\n"
    )


def test_r4_b8_deleted_external_sweep_does_not_resurrect_unselected_archived_inline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r4_collision")

    # Step 1: Promote Note 1 with two inline profiles (local + unselected colors=gold),
    # explicitly selecting local.
    sec3_note1 = (
        _BASE_INVARIANT
        + "\n"
        + _inline_sweep_block("local", "local_spring", "coral")
        + "\n"
        + _inline_sweep_block("colors", "colors_spring", "gold")
    )
    _write_note(
        vault,
        "n1_local",
        trace_id="inv_r4_1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=sec3_note1,
    )
    assert cli_main(["promote", "inbox/n1_local.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # Step 2: Create world/sweeps/colors.yaml (violet) and promote Note 2 selecting colors
    # without inline blocks.
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: colors_spring\n    params:\n      shade: violet\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_colors",
        trace_id="inv_r4_2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_BASE_INVARIANT,
    )
    assert cli_main(["promote", "inbox/n2_colors.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    checks_after_n2 = load_checks_spec(vault, "ivy")
    assert [c.user_prompt for c in checks_after_n2.cases] == ["Show ivy shade violet."]

    # Step 3: Delete world/sweeps/colors.yaml; all 4 operations must fail closed with exit 2
    colors_yaml.unlink()
    _write_note(
        vault,
        "n3_colors",
        trace_id="inv_r4_3",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_BASE_INVARIANT,
    )
    before = _snapshot_tree(vault)

    rc_dry = cli_main(["compile", "inbox/n3_colors.md", "--dry-run", "--vault", str(vault)])
    err_dry = capsys.readouterr().err
    assert rc_dry == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_dry
    assert _snapshot_tree(vault) == before

    rc_promote = cli_main(["promote", "inbox/n3_colors.md", "--vault", str(vault), "--by", "alice"])
    err_promote = capsys.readouterr().err
    assert rc_promote == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_promote
    assert _snapshot_tree(vault) == before

    rc_card = cli_main(["compile", "--card", "ivy", "--vault", str(vault)])
    err_card = capsys.readouterr().err
    assert rc_card == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_card
    assert _snapshot_tree(vault) == before

    rc_all = cli_main(["compile", "--all", "--vault", str(vault)])
    err_all = capsys.readouterr().err
    assert rc_all == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_all
    assert _snapshot_tree(vault) == before

    checks_final = json.loads((vault / "evalsets" / "ivy.checks.json").read_text(encoding="utf-8"))
    assert checks_final["cases"][0]["user_prompt"] == "Show ivy shade violet."


def test_r4_b8_same_domain_omitted_selector_inherits_selected_inline_profile(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r4_inherit")

    # Note 1 defines and selects inline local (coral)
    _write_note(
        vault,
        "n1_local",
        trace_id="inv_r4_inh1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_BASE_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(["promote", "inbox/n1_local.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # Note 2 omits sweep_profile and defines no inline blocks (amending rule text only)
    _write_note(
        vault,
        "n2_rule_only",
        trace_id="inv_r4_inh2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_BASE_INVARIANT,
    )

    # Dry-run keeps its note-only contract (cannot see archived inline profiles)
    rc_dry = cli_main(["compile", "inbox/n2_rule_only.md", "--dry-run", "--vault", str(vault)])
    err_dry = capsys.readouterr().err
    assert rc_dry == int(EvalExitCode.ERROR)
    assert "MISSING_SWEEP_PARAM" in err_dry

    # Promote inherits local (coral) cleanly, and compile --card / --all continue to resolve it
    assert cli_main(
        ["promote", "inbox/n2_rule_only.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    assert cli_main(["compile", "--card", "ivy", "--vault", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(["compile", "--all", "--vault", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    checks = load_checks_spec(vault, "ivy")
    assert checks.sweep_profile == "local"
    assert [c.user_prompt for c in checks.cases] == ["Show ivy shade coral."]


def test_r4_b8_zombie_switch_back_after_external_sweep_deleted_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r4_zombie")

    # Note 1 defines and selects inline local (coral)
    _write_note(
        vault,
        "n1_local",
        trace_id="inv_r4_z1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_BASE_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(["promote", "inbox/n1_local.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # Note 2 binds external world/sweeps/other.yaml (teal) with no inline blocks
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    other_yaml = sweeps_dir / "other.yaml"
    other_yaml.write_text(
        "name: other\nslices:\n  - slice_id: other_spring\n    params:\n      shade: teal\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_other",
        trace_id="inv_r4_z2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="other",
        sec3=_BASE_INVARIANT,
    )
    assert cli_main(["promote", "inbox/n2_other.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()
    assert [c.user_prompt for c in load_checks_spec(vault, "ivy").cases] == ["Show ivy shade teal."]

    # Delete world/sweeps/other.yaml
    other_yaml.unlink()
    before_compile = _snapshot_tree(vault)

    rc_card = cli_main(["compile", "--card", "ivy", "--vault", str(vault)])
    err_card = capsys.readouterr().err
    assert rc_card == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_card
    assert _snapshot_tree(vault) == before_compile

    rc_all = cli_main(["compile", "--all", "--vault", str(vault)])
    err_all = capsys.readouterr().err
    assert rc_all == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_all
    assert _snapshot_tree(vault) == before_compile

    # Note 3a omitting sweep_profile cannot resurrect Note 1's local when Note 2's other is missing
    note_omit = _write_note(
        vault,
        "n3_omit",
        trace_id="inv_r4_z3a",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_BASE_INVARIANT,
    )
    before_omit = _snapshot_tree(vault)
    rc_omit = cli_main(["promote", "inbox/n3_omit.md", "--vault", str(vault), "--by", "alice"])
    err_omit = capsys.readouterr().err
    assert rc_omit == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_omit
    assert _snapshot_tree(vault) == before_omit
    note_omit.unlink()

    # Note 3b explicitly selecting local without inline blocks or vault file must also fail closed
    _write_note(
        vault,
        "n3_local_ref",
        trace_id="inv_r4_z3b",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_BASE_INVARIANT,
    )
    before_ref = _snapshot_tree(vault)
    rc_ref_dry = cli_main(["compile", "inbox/n3_local_ref.md", "--dry-run", "--vault", str(vault)])
    err_ref_dry = capsys.readouterr().err
    assert rc_ref_dry == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_ref_dry
    assert _snapshot_tree(vault) == before_ref

    rc_ref_prom = cli_main(
        ["promote", "inbox/n3_local_ref.md", "--vault", str(vault), "--by", "alice"]
    )
    err_ref_prom = capsys.readouterr().err
    assert rc_ref_prom == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_ref_prom
    assert _snapshot_tree(vault) == before_ref


def test_r4_b8_same_domain_inline_update_picks_newest_selected_definition(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r4_update")

    _write_note(
        vault,
        "n1_coral",
        trace_id="inv_r4_u1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_BASE_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(["promote", "inbox/n1_coral.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    _write_note(
        vault,
        "n2_pink",
        trace_id="inv_r4_u2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_BASE_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "pink"),
    )
    assert cli_main(["promote", "inbox/n2_pink.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    assert cli_main(["compile", "--all", "--vault", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.PASS)
    capsys.readouterr()

    checks = load_checks_spec(vault, "ivy")
    assert [c.user_prompt for c in checks.cases] == ["Show ivy shade pink."]


def test_r4_b8_same_name_external_replacement_does_not_fall_back_to_prior_inline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r4_same_name")

    # Note 1 defines and selects inline colors (gold)
    _write_note(
        vault,
        "n1_colors_inline",
        trace_id="inv_r4_sn1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_BASE_INVARIANT + "\n" + _inline_sweep_block("colors", "colors_spring", "gold"),
    )
    assert cli_main(
        ["promote", "inbox/n1_colors_inline.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    # Note 2 selects external world/sweeps/colors.yaml (violet) with no inline blocks
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: colors_spring\n    params:\n      shade: violet\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_colors_ext",
        trace_id="inv_r4_sn2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_BASE_INVARIANT,
    )
    assert cli_main(
        ["promote", "inbox/n2_colors_ext.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert [c.user_prompt for c in load_checks_spec(vault, "ivy").cases] == [
        "Show ivy shade violet."
    ]

    # Deleting world/sweeps/colors.yaml must NOT silently revert to Note 1's inline gold
    colors_yaml.unlink()
    before = _snapshot_tree(vault)
    for argv in (
        ["compile", "--card", "ivy", "--vault", str(vault)],
        ["compile", "--all", "--vault", str(vault)],
    ):
        rc = cli_main(argv)
        err = capsys.readouterr().err
        assert rc == int(EvalExitCode.ERROR)
        assert "COMPILE_ERROR" in err
        assert _snapshot_tree(vault) == before


# --- Round-5 B8.1, B8.2, B8.3: Evidence-gated archive reuse, duplicate names, tagged invalid ---

_NO_DENY_INVARIANT = (
    "```yaml invariants\n"
    "- id: inv_no_deny\n"
    "  label: No tiergate deny\n"
    "  kind: core.no_tiergate_deny\n"
    "  params: {}\n"
    "```\n"
)


def _assert_all_fail_closed_preserve_violet(
    vault: Path,
    capsys: pytest.CaptureFixture[str],
    *,
    tag: str,
) -> None:
    before_compile = _snapshot_tree(vault)
    for argv in (
        ["compile", "--card", "ivy", "--vault", str(vault)],
        ["compile", "--all", "--vault", str(vault)],
    ):
        rc = cli_main(argv)
        err = capsys.readouterr().err
        assert rc == int(EvalExitCode.ERROR)
        assert "COMPILE_ERROR" in err
        assert _snapshot_tree(vault) == before_compile

    note_omit = _write_note(
        vault,
        f"n3_omit_{tag}",
        trace_id=f"inv_r5_omit_{tag}",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_NO_DENY_INVARIANT,
    )
    before_omit = _snapshot_tree(vault)
    rc_omit = cli_main(
        ["promote", f"inbox/n3_omit_{tag}.md", "--vault", str(vault), "--by", "alice"]
    )
    err_omit = capsys.readouterr().err
    assert rc_omit == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_omit
    assert _snapshot_tree(vault) == before_omit
    note_omit.unlink()

    note_explicit = _write_note(
        vault,
        f"n3_explicit_{tag}",
        trace_id=f"inv_r5_exp_{tag}",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT,
    )
    before_exp = _snapshot_tree(vault)
    rc_exp = cli_main(
        ["promote", f"inbox/n3_explicit_{tag}.md", "--vault", str(vault), "--by", "alice"]
    )
    err_exp = capsys.readouterr().err
    assert rc_exp == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_exp
    assert _snapshot_tree(vault) == before_exp
    note_explicit.unlink()

    checks_final = json.loads((vault / "evalsets" / "ivy.checks.json").read_text(encoding="utf-8"))
    assert checks_final["cases"][0]["user_prompt"] == "Show ivy shade violet."


def test_r5_b8_1_shadowed_inline_block_on_same_note_fails_closed_after_external_deleted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r5_h1")

    # Note 1: inline local (coral)
    _write_note(
        vault,
        "n1_local",
        trace_id="inv_r5_h1_1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(["promote", "inbox/n1_local.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # External world/sweeps/colors.yaml (violet) shadows inline colors (gold) on Note 2
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: colors_spring\n    params:\n      shade: violet\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_shadowed",
        trace_id="inv_r5_h1_2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("colors", "colors_spring", "gold"),
    )
    assert cli_main(
        ["promote", "inbox/n2_shadowed.md", "--vault", str(vault), "--by", "alice"]
    ) == (int(EvalExitCode.PASS))
    capsys.readouterr()
    assert [c.user_prompt for c in load_checks_spec(vault, "ivy").cases] == [
        "Show ivy shade violet."
    ]

    colors_yaml.unlink()
    _assert_all_fail_closed_preserve_violet(vault, capsys, tag="h1")


def test_r5_b8_1_omitted_selector_switched_to_external_fails_closed_after_external_deleted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r5_h2")

    # Note 1: selects inline colors (gold)
    _write_note(
        vault,
        "n1_colors",
        trace_id="inv_r5_h2_1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("colors", "colors_spring", "gold"),
    )
    assert cli_main(["promote", "inbox/n1_colors.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # External world/sweeps/colors.yaml (violet) created; Note 2 omits selector and inline blocks
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: colors_spring\n    params:\n      shade: violet\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_omitted",
        trace_id="inv_r5_h2_2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_NO_DENY_INVARIANT,
    )
    assert cli_main(["promote", "inbox/n2_omitted.md", "--vault", str(vault), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()
    assert [c.user_prompt for c in load_checks_spec(vault, "ivy").cases] == [
        "Show ivy shade violet."
    ]

    colors_yaml.unlink()
    _assert_all_fail_closed_preserve_violet(vault, capsys, tag="h2")


def test_r5_b8_1_shadowed_note_does_not_fall_through_and_enforces_strict_param_types(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Part A: No-fallthrough from Note 2 (shadowed gold) to Note 1 (matching violet)
    vault = init_vault(tmp_path / "vault_r5_nofall")
    _write_note(
        vault,
        "n1_violet_inline",
        trace_id="inv_r5_nf1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("colors", "colors_spring", "violet"),
    )
    assert cli_main(
        ["promote", "inbox/n1_violet_inline.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    colors_yaml = sweeps_dir / "colors.yaml"
    colors_yaml.write_text(
        "name: colors\nslices:\n  - slice_id: colors_spring\n    params:\n      shade: violet\n",
        encoding="utf-8",
    )
    _write_note(
        vault,
        "n2_shadow_gold",
        trace_id="inv_r5_nf2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("colors", "colors_spring", "gold"),
    )
    assert cli_main(
        ["promote", "inbox/n2_shadow_gold.md", "--vault", str(vault), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()

    colors_yaml.unlink()
    _assert_all_fail_closed_preserve_violet(vault, capsys, tag="nofall")

    # Part B: Recursive type-sensitive param check (bool vs int and int vs float)
    vault_t = init_vault(tmp_path / "vault_r5_types")
    sweeps_t = vault_t / "world" / "sweeps"
    sweeps_t.mkdir(parents=True, exist_ok=True)
    typed_yaml = sweeps_t / "colors.yaml"
    typed_yaml.write_text(
        "name: colors\n"
        "slices:\n"
        "  - slice_id: colors_spring\n"
        "    params:\n"
        "      shade: violet\n"
        "      nested:\n"
        "        flags: [true]\n"
        "        ratio: 1.0\n",
        encoding="utf-8",
    )
    shadowed_typed_inline = (
        "```yaml sweep\n"
        "name: colors\n"
        "slices:\n"
        "  - slice_id: colors_spring\n"
        "    params:\n"
        "      shade: violet\n"
        "      nested:\n"
        "        flags: [1]\n"
        "        ratio: 1\n"
        "```\n"
    )
    _write_note(
        vault_t,
        "n1_typed_shadow",
        trace_id="inv_r5_ts1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="colors",
        sec3=_NO_DENY_INVARIANT + "\n" + shadowed_typed_inline,
    )
    assert cli_main(
        ["promote", "inbox/n1_typed_shadow.md", "--vault", str(vault_t), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()
    typed_yaml.unlink()
    _assert_all_fail_closed_preserve_violet(vault_t, capsys, tag="typed")


def test_r5_b8_2_duplicate_inline_sweep_names_rejected_on_dry_run_and_promote(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_r5_dup")
    sec3_dup = (
        _NO_DENY_INVARIANT
        + "\n"
        + _inline_sweep_block("local", "local_coral", "coral")
        + "\n"
        + _inline_sweep_block("local", "local_pink", "pink")
    )
    _write_note(
        vault,
        "n1_dup_local",
        trace_id="inv_r5_dup1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=sec3_dup,
    )
    before = _snapshot_tree(vault)

    rc_dry = cli_main(["compile", "inbox/n1_dup_local.md", "--dry-run", "--vault", str(vault)])
    err_dry = capsys.readouterr().err
    assert rc_dry == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_dry
    assert _snapshot_tree(vault) == before

    rc_prom = cli_main(["promote", "inbox/n1_dup_local.md", "--vault", str(vault), "--by", "alice"])
    err_prom = capsys.readouterr().err
    assert rc_prom == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_prom
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


@pytest.mark.parametrize(
    ("case_name", "bad_sweep_yaml"),
    [
        ("list_non_mapping", "```yaml sweep\n- invalid\n```\n"),
        ("missing_required_keys", "```yaml sweep\nfoo: bar\n```\n"),
        ("empty_null", "```yaml sweep\n\n```\n"),
    ],
)
def test_r5_b8_3_incoming_explicitly_tagged_invalid_yaml_sweep_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case_name: str,
    bad_sweep_yaml: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_r5_bad_{case_name}")
    _write_note(
        vault,
        "n1_bad_sweep",
        trace_id=f"inv_r5_bad_{case_name}",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Describe ivy.",
        sweep_profile=None,
        sec3=_NO_DENY_INVARIANT + "\n" + bad_sweep_yaml,
    )
    before = _snapshot_tree(vault)

    rc_dry = cli_main(["compile", "inbox/n1_bad_sweep.md", "--dry-run", "--vault", str(vault)])
    err_dry = capsys.readouterr().err
    assert rc_dry == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_dry
    assert _snapshot_tree(vault) == before

    rc_prom = cli_main(["promote", "inbox/n1_bad_sweep.md", "--vault", str(vault), "--by", "alice"])
    err_prom = capsys.readouterr().err
    assert rc_prom == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_prom
    assert _snapshot_tree(vault) == before
    assert load_approvals(vault) == ()


def test_r5_b8_3_archived_invalid_tagged_yaml_sweep_stops_walk_and_untagged_ignored(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Part A: Archived selector-free Note 2 with `yaml sweep` `- invalid` above Note 1 (coral)
    vault_a = init_vault(tmp_path / "vault_r5_arch_a")
    _write_note(
        vault_a,
        "n1_coral",
        trace_id="inv_r5_aa1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(["promote", "inbox/n1_coral.md", "--vault", str(vault_a), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    _write_note(
        vault_a,
        "n2_amend",
        trace_id="inv_r5_aa2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_NO_DENY_INVARIANT,
    )
    assert cli_main(["promote", "inbox/n2_amend.md", "--vault", str(vault_a), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()

    # Inject explicitly tagged non-mapping `yaml sweep` into archived selector-free Note 2
    archived_n2 = vault_a / "inbox" / "processed" / "n2_amend.md"
    archived_n2.write_text(
        archived_n2.read_text(encoding="utf-8").replace(
            "## 4. Optional reference formula",
            "```yaml sweep\n- invalid\n```\n\n## 4. Optional reference formula",
        ),
        encoding="utf-8",
    )

    before_a = _snapshot_tree(vault_a)
    for argv in (
        ["compile", "--card", "ivy", "--vault", str(vault_a)],
        ["compile", "--all", "--vault", str(vault_a)],
    ):
        rc = cli_main(argv)
        err = capsys.readouterr().err
        assert rc == int(EvalExitCode.ERROR)
        assert "COMPILE_ERROR" in err
        assert _snapshot_tree(vault_a) == before_a

    _write_note(
        vault_a,
        "n3_omit",
        trace_id="inv_r5_aa3",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile=None,
        sec3=_NO_DENY_INVARIANT,
    )
    before_a_prom = _snapshot_tree(vault_a)
    rc_a_prom = cli_main(["promote", "inbox/n3_omit.md", "--vault", str(vault_a), "--by", "alice"])
    err_a_prom = capsys.readouterr().err
    assert rc_a_prom == int(EvalExitCode.ERROR)
    assert "COMPILE_ERROR" in err_a_prom
    assert _snapshot_tree(vault_a) == before_a_prom

    # Part B: Variant replacing an archived `pink` binding with invalid tagged `yaml sweep`
    vault_b2 = init_vault(tmp_path / "vault_r5_arch_b2")
    _write_note(
        vault_b2,
        "n1_coral",
        trace_id="inv_r5_ab2_1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "coral"),
    )
    assert cli_main(
        ["promote", "inbox/n1_coral.md", "--vault", str(vault_b2), "--by", "alice"]
    ) == (int(EvalExitCode.PASS))
    capsys.readouterr()
    _write_note(
        vault_b2,
        "n2_pink",
        trace_id="inv_r5_ab2_2",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=_NO_DENY_INVARIANT + "\n" + _inline_sweep_block("local", "local_spring", "pink"),
    )
    assert cli_main(["promote", "inbox/n2_pink.md", "--vault", str(vault_b2), "--by", "alice"]) == (
        int(EvalExitCode.PASS)
    )
    capsys.readouterr()
    archived_pink = vault_b2 / "inbox" / "processed" / "n2_pink.md"
    archived_pink.write_text(
        archived_pink.read_text(encoding="utf-8")
        .replace("sweep_profile: local\n", "")
        .replace(
            _inline_sweep_block("local", "local_spring", "pink"), "```yaml sweep\n- invalid\n```\n"
        ),
        encoding="utf-8",
    )
    before_b2 = _snapshot_tree(vault_b2)
    for argv in (
        ["compile", "--card", "ivy", "--vault", str(vault_b2)],
        ["compile", "--all", "--vault", str(vault_b2)],
    ):
        rc = cli_main(argv)
        err = capsys.readouterr().err
        assert rc == int(EvalExitCode.ERROR)
        assert "COMPILE_ERROR" in err
        assert _snapshot_tree(vault_b2) == before_b2

    # Part C: Untagged non-sweep `yaml` fences (list and unrelated mapping) continue to be ignored
    vault_c = init_vault(tmp_path / "vault_r5_untagged")
    sec3_untagged = (
        _NO_DENY_INVARIANT
        + "\n```yaml\n- informative_note_item\n```\n\n```yaml\nfoo: bar\n```\n\n"
        + _inline_sweep_block("local", "local_spring", "coral")
    )
    _write_note(
        vault_c,
        "n1_untagged",
        trace_id="inv_r5_uc1",
        target_card_id="ivy",
        domain="orchard",
        prompt_template="Show ivy shade {{shade}}.",
        sweep_profile="local",
        sec3=sec3_untagged,
    )
    assert cli_main(
        ["compile", "inbox/n1_untagged.md", "--dry-run", "--vault", str(vault_c)]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(
        ["promote", "inbox/n1_untagged.md", "--vault", str(vault_c), "--by", "alice"]
    ) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert cli_main(["compile", "--card", "ivy", "--vault", str(vault_c)]) == int(EvalExitCode.PASS)
    capsys.readouterr()
    assert [c.user_prompt for c in load_checks_spec(vault_c, "ivy").cases] == [
        "Show ivy shade coral."
    ]
