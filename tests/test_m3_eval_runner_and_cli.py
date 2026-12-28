"""M3 TDD tests for CheckEvaluator, --traces & --app drivers, pack options, reports & exit codes."""

from __future__ import annotations

import json
import sys
import types as pytypes
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, PrivateAttr

from guidevault.cli import main as cli_main
from guidevault.errors import (
    PathFenceViolationError,
    StaleEvalSpecError,
)
from guidevault.evaluator import evaluate_vault_checks
from guidevault.models import (
    ApprovalAction,
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    EvalExitCode,
    InjectedCardRef,
    InvocationTrace,
    SanitizedTraceEvent,
    SweepProfile,
    SweepSlice,
)
from guidevault.promote import promote_review_note
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.vault import append_approval, init_vault, load_guidance_cards
from tests._optional_deps import has_google_adk, has_tiergate


class _OptionOracleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_token: str


class _PackOptionOracle:
    @property
    def kind(self) -> str:
        return "optpack.check_option"

    def validate_spec(self, spec: Mapping[str, Any]) -> _OptionOracleSpec:
        return _OptionOracleSpec.model_validate(spec)

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        del comparison, tolerance
        validated = self.validate_spec(spec)
        opts = dict(pack_options or {})
        seed_val = opts.get("seed", "")
        ok = (
            record.final_response is not None
            and validated.expected_token in record.final_response
            and seed_val == "42"
        )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="dynamic_oracle",
            kind=self.kind,
            verdict=CheckVerdict.PASS if ok else CheckVerdict.FAIL,
            message=f"seed={seed_val!r}",
            details={"seed": seed_val},
        )


def _setup_promoted_vault(
    tmp_path: Path,
    *,
    with_oracle: bool = False,
) -> tuple[Path, str, DomainPackRegistry]:
    vault = init_vault(tmp_path / "vault")
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    (sweeps_dir / "reg.yaml").write_text(
        "name: reg\n"
        "slices:\n"
        "  - slice_id: emea\n"
        "    params:\n"
        "      region: EMEA\n"
        "  - slice_id: apac\n"
        "    params:\n"
        "      region: APAC\n",
        encoding="utf-8",
    )

    sec4 = (
        '```yaml oracle\nkind: optpack.check_option\nspec:\n  expected_token: "net revenue"\n```\n'
        if with_oracle
        else "<!-- Optional -->\n"
    )
    domain = "optpack" if with_oracle else "commerce"

    note_path = vault / "inbox" / "rev_eval.md"
    note_path.write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_eval_seed\n"
        "target_card_id: card_eval_rev\n"
        "title: Net revenue evaluation card\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - revenue\n"
        "  - net\n"
        "status: draft\n"
        'prompt_template: "Compute net revenue for {{region}}."\n'
        "sweep_profile: reg\n"
        "---\n\n"
        "## 1. What went wrong\n"
        "Refunds were included.\n\n"
        "## 2. General rule\n"
        "Always exclude refunded orders when computing net revenue.\n\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        "```yaml invariants\n"
        "- id: inv_resp_inc\n"
        "  label: Response mentions net revenue\n"
        "  kind: core.response_includes_pattern\n"
        "  params:\n"
        '    pattern: "net revenue"\n'
        "- id: inv_state_clean\n"
        "  label: Session state unmutated\n"
        "  kind: core.session_state_unmutated\n"
        "  params: {}\n"
        "- id: inv_no_deny\n"
        "  label: No tiergate deny\n"
        "  kind: core.no_tiergate_deny\n"
        "  params: {}\n"
        "```\n\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        f"{sec4}\n"
        "## 5. Human sign-off\n"
        "- Reviewer: `@alice`\n"
        "- [x] Approved\n",
        encoding="utf-8",
    )

    reg = DomainPackRegistry(discover=False)
    if with_oracle:
        reg.register(
            DomainPack(
                name="optpack",
                domain="optpack",
                invariant_checkers={},
                oracle_runners={"optpack.check_option": _PackOptionOracle()},
                sweep_profiles={
                    "reg": SweepProfile(
                        name="reg",
                        slices=(
                            SweepSlice(slice_id="emea", params={"region": "EMEA"}),
                            SweepSlice(slice_id="apac", params={"region": "APAC"}),
                        ),
                    )
                },
            )
        )

    res = promote_review_note(vault, note_path, approved_by="alice", registry=reg)
    return vault, res.card_spec_hash, reg


def test_eval_traces_driver_exit_codes_0_1_2_and_reports(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, spec_hash, _ = _setup_promoted_vault(tmp_path)

    # Exit code 0: all PASS
    traces_pass = tmp_path / "traces_pass.jsonl"
    rec1 = CaseRunRecord(
        eval_id="card_eval_rev__emea",
        invocation_id="inv_e1",
        params={"region": "EMEA"},
        user_prompt="Compute net revenue for EMEA.",
        injected_cards=(InjectedCardRef(card_id="card_eval_rev", spec_hash=spec_hash),),
        final_response="Computed net revenue excluding refunds.",
        session_state_empty=True,
    )
    rec2 = CaseRunRecord(
        eval_id="card_eval_rev__apac",
        invocation_id="inv_e2",
        params={"region": "APAC"},
        user_prompt="Compute net revenue for APAC.",
        injected_cards=(InjectedCardRef(card_id="card_eval_rev", spec_hash=spec_hash),),
        final_response="Computed net revenue excluding refunds.",
        session_state_empty=True,
    )
    traces_pass.write_text(
        rec1.model_dump_json() + "\n" + rec2.model_dump_json() + "\n",
        encoding="utf-8",
    )

    exit_pass = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--traces",
            str(traces_pass),
            "--run-id",
            "run_pass_01",
        ]
    )
    assert exit_pass == int(EvalExitCode.PASS), capsys.readouterr().err
    capsys.readouterr()

    report_file = vault / "state" / "reports" / "run_pass_01.json"
    assert report_file.is_file()
    report_data = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_data["exit_code"] == 0
    assert report_data["failed"] == 0
    assert report_data["errored"] == 0
    assert report_data["passed"] == 8  # 4 invariants x 2 slices

    # Exit code 1: FAIL when session_state_empty is unobserved (None)
    traces_fail = tmp_path / "traces_fail.jsonl"
    rec1_unobs = rec1.model_copy(update={"session_state_empty": None})
    traces_fail.write_text(
        rec1_unobs.model_dump_json() + "\n" + rec2.model_dump_json() + "\n",
        encoding="utf-8",
    )
    exit_fail = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--traces",
            str(traces_fail),
            "--output",
            "state/reports/fail_report.json",
        ]
    )
    assert exit_fail == int(EvalExitCode.FAIL)
    capsys.readouterr()
    fail_data = json.loads((vault / "state" / "reports" / "fail_report.json").read_text())
    assert fail_data["failed"] == 1
    assert fail_data["errored"] == 0

    # Exit code 2: ERROR when a required eval_id is missing from traces
    traces_missing = tmp_path / "traces_missing.jsonl"
    traces_missing.write_text(rec1.model_dump_json() + "\n", encoding="utf-8")
    exit_err = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--traces",
            str(traces_missing),
        ]
    )
    assert exit_err == int(EvalExitCode.ERROR)
    capsys.readouterr()

    # Path-fenced --output rejects escaping vault root
    with pytest.raises(PathFenceViolationError):
        evaluate_vault_checks(
            vault,
            card_ids=("card_eval_rev",),
            traces_path=traces_pass,
            output_path=tmp_path / "outside_report.json",
        )


def test_eval_traces_driver_accepts_invocation_trace_jsonl(tmp_path: Path) -> None:
    vault, spec_hash, _ = _setup_promoted_vault(tmp_path)
    traces_path = tmp_path / "inv_traces.jsonl"
    t1 = InvocationTrace(
        invocation_id="card_eval_rev__emea",
        user_prompt="Compute net revenue for EMEA.",
        matched_cards=(InjectedCardRef(card_id="card_eval_rev", spec_hash=spec_hash),),
        events=(
            SanitizedTraceEvent(
                invocation_id="card_eval_rev__emea",
                event_id="e1",
                author="agent",
                text_parts=("Net revenue is ready.",),
                is_final_response=True,
            ),
        ),
        session_state_empty=True,
        final_response="Net revenue is ready.",
    )
    t2 = t1.model_copy(
        update={
            "invocation_id": "card_eval_rev__apac",
            "user_prompt": "Compute net revenue for APAC.",
            "events": (
                SanitizedTraceEvent(
                    invocation_id="card_eval_rev__apac",
                    event_id="e2",
                    author="agent",
                    text_parts=("Net revenue is ready.",),
                    is_final_response=True,
                ),
            ),
        }
    )
    traces_path.write_text(
        t1.model_dump_json() + "\n" + t2.model_dump_json() + "\n",
        encoding="utf-8",
    )
    report = evaluate_vault_checks(vault, card_ids=("card_eval_rev",), traces_path=traces_path)
    assert report.exit_code is EvalExitCode.PASS


def test_eval_stale_eval_spec_fails_closed_with_exit_code_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, spec_hash, _ = _setup_promoted_vault(tmp_path)
    traces_path = tmp_path / "traces.jsonl"
    traces_path.write_text(
        CaseRunRecord(
            eval_id="card_eval_rev__emea",
            invocation_id="i1",
            user_prompt="x",
            injected_cards=(InjectedCardRef(card_id="card_eval_rev", spec_hash=spec_hash),),
            final_response="net revenue",
            session_state_empty=True,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    # Revoke active card -> STALE_EVAL_SPEC
    card = load_guidance_cards(vault)[0]
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="alice",
        action=ApprovalAction.REVOKE,
        note="revoked",
    )

    with pytest.raises(StaleEvalSpecError) as exc_info:
        evaluate_vault_checks(vault, card_ids=("card_eval_rev",), traces_path=traces_path)
    assert exc_info.value.code == "STALE_EVAL_SPEC"

    exit_code = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--traces",
            str(traces_path),
        ]
    )
    assert exit_code == int(EvalExitCode.ERROR)
    assert "STALE_EVAL_SPEC" in capsys.readouterr().err


def test_eval_pack_options_passed_to_dynamic_oracle(tmp_path: Path) -> None:
    vault, spec_hash, reg = _setup_promoted_vault(tmp_path, with_oracle=True)
    traces_path = tmp_path / "traces.jsonl"
    lines = [
        CaseRunRecord(
            eval_id=f"card_eval_rev__{s}",
            invocation_id=f"inv_{s}",
            params={"region": s.upper()},
            user_prompt=f"Compute net revenue for {s.upper()}.",
            injected_cards=(InjectedCardRef(card_id="card_eval_rev", spec_hash=spec_hash),),
            final_response="Calculated net revenue.",
            session_state_empty=True,
        ).model_dump_json()
        for s in ("emea", "apac")
    ]
    traces_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # seed=42 -> PASS
    rep_ok = evaluate_vault_checks(
        vault,
        card_ids=("card_eval_rev",),
        traces_path=traces_path,
        pack_options={"seed": "42"},
        registry=reg,
    )
    assert rep_ok.exit_code is EvalExitCode.PASS

    # seed=99 -> FAIL
    rep_bad = evaluate_vault_checks(
        vault,
        card_ids=("card_eval_rev",),
        traces_path=traces_path,
        pack_options={"seed": "99"},
        registry=reg,
    )
    assert rep_bad.exit_code is EvalExitCode.FAIL


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
def test_eval_app_driver_runs_offline_scripted_base_llm_with_guidevault_plugin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    from guidevault.adk_plugin import GuidevaultAdkPlugin

    vault, _, _ = _setup_promoted_vault(tmp_path)

    class _ScriptedLlm(BaseLlm):
        model: str = "offline-scripted"
        _response_text: str = PrivateAttr(default="Computed net revenue excluding refunds.")

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del llm_request, stream
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=self._response_text)],
                ),
                turn_complete=True,
            )

    agent = LlmAgent(
        name="eval_analytics_agent",
        model=_ScriptedLlm(),
        instruction="Answer commerce analytics questions.",
    )
    gv_plugin = GuidevaultAdkPlugin(vault_root=vault)
    app = App(name="offline_eval_app", root_agent=agent, plugins=[gv_plugin])

    fake_mod_name = "_guidevault_test_offline_app_mod"
    fake_mod = pytypes.ModuleType(fake_mod_name)
    fake_mod.app = app  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    exit_code = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--app",
            f"{fake_mod_name}:app",
            "--output",
            "state/reports/app_run.json",
        ]
    )
    assert exit_code == int(EvalExitCode.PASS), capsys.readouterr().err
    report_data = json.loads((vault / "state" / "reports" / "app_run.json").read_text())
    assert report_data["driver"] == "app"
    assert report_data["exit_code"] == 0
    assert report_data["passed"] == 8
    assert report_data["failed"] == 0
    assert report_data["errored"] == 0


@pytest.mark.skipif(
    not (has_google_adk() and has_tiergate()),
    reason="requires optional extra guidevault[adk] and dev companion tiergate",
)
def test_eval_app_driver_catches_real_tiergate_deny_and_lazy_import_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from typing import cast

    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins import BasePlugin
    from google.genai import types
    from tiergate import Stage
    from tiergate.adapters.adk import TiergateAdkPlugin
    from tiergate.policies import ToolPolicy

    from guidevault.adk_plugin import GuidevaultAdkPlugin

    vault, _, _ = _setup_promoted_vault(tmp_path)

    def _undeclared_tool() -> str:
        return "should never run"

    class _ToolCallingLlm(BaseLlm):
        model: str = "offline-tool-caller"

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del stream
            if len(llm_request.contents) == 1:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    name="_undeclared_tool",
                                    args={},
                                )
                            )
                        ],
                    ),
                    turn_complete=True,
                )
            else:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[types.Part.from_text(text="Computed net revenue.")],
                    ),
                    turn_complete=True,
                )

    agent = LlmAgent(
        name="eval_tiergate_agent",
        model=_ToolCallingLlm(),
        instruction="Answer commerce questions.",
        tools=[_undeclared_tool],
    )
    gv_plugin = GuidevaultAdkPlugin(vault_root=vault)
    tg_adapter = TiergateAdkPlugin(
        scenario_id="m3-tiergate-deny-test",
        default_stage=Stage.EXECUTE,
        policy=ToolPolicy(rules={}),
    )
    tg_plugin = cast(BasePlugin, tg_adapter.as_google_adk_plugin())
    app = App(name="offline_tg_app", root_agent=agent, plugins=[gv_plugin, tg_plugin])

    fake_mod_name = "_guidevault_test_offline_tg_app_mod"
    fake_mod = pytypes.ModuleType(fake_mod_name)
    fake_mod.__dict__["app"] = app
    monkeypatch.setitem(sys.modules, fake_mod_name, fake_mod)

    # core.no_tiergate_deny must FAIL (exit code 1) when tiergate blocks _undeclared_tool!
    exit_code = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--app",
            f"{fake_mod_name}:app",
        ]
    )
    assert exit_code == int(EvalExitCode.FAIL)
    err_out = capsys.readouterr().err
    assert "core.no_tiergate_deny" in err_out

    # Malformed --pack-option fails closed with exit code 2
    assert cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_eval_rev",
            "--app",
            f"{fake_mod_name}:app",
            "--pack-option",
            "missing_equals",
        ]
    ) == int(EvalExitCode.ERROR)
    capsys.readouterr()


def test_m3_exports_never_eagerly_import_google_adk() -> None:
    import subprocess

    # Verify M3 exports in guidevault still import with ZERO eager google.adk import
    code = (
        "import importlib.abc, sys\n"
        "class _BlockAdk(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'google.adk' or fullname.startswith('google.adk.'):\n"
        "            raise ModuleNotFoundError('google.adk blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockAdk())\n"
        "import guidevault\n"
        "assert 'google.adk' not in sys.modules\n"
        "assert guidevault.compile_review_note is not None\n"
        "assert guidevault.promote_review_note is not None\n"
        "assert guidevault.CheckEvaluator is not None\n"
        "assert guidevault.CORE_INVARIANT_CHECKERS is not None\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
