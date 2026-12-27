"""Regression tests for Astra 6.3 Round-3 surgical blockers (B3 and B8)."""

from __future__ import annotations

from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.compiler import compile_all_evalsets, compile_card_evalset, compile_review_note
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
