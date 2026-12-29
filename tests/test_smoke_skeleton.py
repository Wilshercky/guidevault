"""Smoke tests for the guidevault v0.1.0 bootstrap skeleton."""

from __future__ import annotations

from importlib.metadata import EntryPoint, version
from pathlib import Path

import pytest
from pydantic import ValidationError

import guidevault
from guidevault.cli import main as cli_main
from guidevault.errors import (
    MissingDomainPackError,
    MissingSweepParamError,
    StaleEvalSpecError,
    TamperOrUnapprovedError,
    UnknownCheckKindError,
)
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    EvalExitCode,
    InjectedCardRef,
    SweepProfile,
    SweepSlice,
)
from guidevault.registry import DomainPackRegistry
from tests._optional_deps import has_google_adk, has_tiergate

REPO_ROOT = Path(__file__).resolve().parent.parent

GLOSSARY_TERMS: tuple[str, ...] = (
    "Guidance Vault",
    "Guidance Card",
    "World Fact",
    "Incident Retro",
    "Approval Record",
    "Review Note",
    "Property Invariant",
    "Dynamic Oracle",
    "Domain Pack",
    "Sweep Profile",
    "Guidance Runtime",
)

EXPECTED_ADRS: tuple[str, ...] = (
    "0001-split-mutability-vault-and-hash-gated-approvals.md",
    "0002-sibling-adk-plugin-ahead-of-frozen-tiergate.md",
    "0003-paired-adk-evalset-and-checks-via-core-runner.md",
    "0004-isolated-text2sql-pack-and-reexecuted-sqlite-oracle.md",
    "0005-decoupled-core-python-runtime-and-mcp-adapter.md",
)


def test_core_version() -> None:
    assert guidevault.__version__ == "0.2.0"


@pytest.mark.skipif(
    not (has_google_adk() and has_tiergate()),
    reason="requires optional guidevault[adk] and dev companion tiergate",
)
def test_version_and_companion_imports() -> None:
    from google.adk.apps import App
    from google.adk.plugins import BasePlugin
    from tiergate.adapters.adk import TiergateAdkPlugin

    assert guidevault.__version__ == "0.2.0"
    assert version("tiergate") == "0.5.0"
    assert version("google-adk") == "2.17.1"
    assert TiergateAdkPlugin is not None
    assert App is not None
    assert BasePlugin is not None


def test_error_codes_are_explicit() -> None:
    assert TamperOrUnapprovedError("tampered").code == "TAMPER_OR_UNAPPROVED"
    assert StaleEvalSpecError("stale").code == "STALE_EVAL_SPEC"
    assert MissingSweepParamError("missing").code == "MISSING_SWEEP_PARAM"
    assert UnknownCheckKindError("unknown").code == "UNKNOWN_CHECK_KIND"
    assert MissingDomainPackError("missing pack").code == "MISSING_DOMAIN_PACK"


def test_core_models_are_frozen_and_forbid_extra() -> None:
    ref = InjectedCardRef(card_id="card_01", spec_hash="abc123")
    record = CaseRunRecord(
        eval_id="card_01__slice_a",
        invocation_id="inv_001",
        params={"region": "EMEA"},
        user_prompt="Top 3 customers in EMEA",
        injected_cards=(ref,),
    )
    result = CheckResult(
        card_id="card_01",
        eval_id="card_01__slice_a",
        check_id="inv_1",
        kind="core.guidance_injected",
        verdict=CheckVerdict.PASS,
    )
    profile = SweepProfile(
        name="standard",
        slices=(SweepSlice(slice_id="s1", params={"region": "EMEA"}),),
    )

    assert EvalExitCode.PASS == 0
    assert EvalExitCode.FAIL == 1
    assert EvalExitCode.ERROR == 2
    assert record.injected_cards[0].card_id == "card_01"
    assert result.verdict is CheckVerdict.PASS
    assert profile.slices[0].slice_id == "s1"

    with pytest.raises(ValidationError):
        InjectedCardRef.model_validate({"card_id": "c1", "spec_hash": "h1", "extra_field": True})

    with pytest.raises(ValidationError):
        ref.card_id = "mutated"  # type: ignore[misc]


def test_registry_discovers_text2sql_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    registry = DomainPackRegistry()
    assert "text2sql" in registry.list_pack_names()

    if importlib.util.find_spec("sqlglot") is None:
        with pytest.raises(MissingDomainPackError) as no_sqlglot_exc:
            registry.get_pack("text2sql")
        assert no_sqlglot_exc.value.code == "MISSING_DOMAIN_PACK"
    else:
        pack = registry.get_pack("text2sql")
        assert pack.name == "text2sql"
        assert pack.domain == "text2sql"

    with pytest.raises(MissingDomainPackError) as missing_exc:
        registry.get_pack("nonexistent_pack")
    assert missing_exc.value.code == "MISSING_DOMAIN_PACK"

    with pytest.raises(UnknownCheckKindError) as unknown_inv:
        registry.get_invariant_checker("unknown.invariant")
    assert unknown_inv.value.code == "UNKNOWN_CHECK_KIND"

    with pytest.raises(UnknownCheckKindError) as unknown_oracle:
        registry.get_oracle_runner("unknown.oracle")
    assert unknown_oracle.value.code == "UNKNOWN_CHECK_KIND"

    broken_registry = DomainPackRegistry(discover=False)
    broken_ep = EntryPoint(
        name="broken_pack",
        value="nonexistent_optional_dep_pkg:get_pack",
        group=DomainPackRegistry.ENTRY_POINT_GROUP,
    )
    monkeypatch.setattr(broken_registry, "_entry_points", {"broken_pack": broken_ep})
    with pytest.raises(MissingDomainPackError) as opt_exc:
        broken_registry.get_pack("broken_pack")
    assert opt_exc.value.code == "MISSING_DOMAIN_PACK"
    assert "broken_pack" in broken_registry.load_errors()


def test_cli_version_and_m3_subcommands_fail_closed_without_args(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli_main(["--version"]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "guidevault 0.2.0"

    assert cli_main(["compile"]) == int(EvalExitCode.ERROR)
    assert "compile" in capsys.readouterr().err

    assert cli_main(["eval"]) == int(EvalExitCode.ERROR)
    assert "eval" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["promote"])
    assert exc_info.value.code == 2
    capsys.readouterr()


def test_glossary_and_adrs_present() -> None:
    glossary = (REPO_ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
    for term in GLOSSARY_TERMS:
        assert f"**{term}**:" in glossary

    adr_dir = REPO_ROOT / "docs" / "adr"
    for filename in EXPECTED_ADRS:
        adr_path = adr_dir / filename
        assert adr_path.is_file(), f"Missing ADR: {filename}"
        content = adr_path.read_text(encoding="utf-8")
        assert "Status: accepted" in content
