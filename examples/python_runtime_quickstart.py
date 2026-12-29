"""Zero-key offline quickstart: 2-dependency GuidanceRuntime + guidevault eval --target.

Runs cleanly in a minimal 2-dependency core install (`pydantic`, `pyyaml`) with zero
ADK, MCP, sqlglot, or network access. When optional companion `tiergate` is installed,
also runs a side-by-side `ToolGuard` pairing check; otherwise skips pairing cleanly.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

from guidevault import (
    GUIDANCE_BLOCK_START,
    CheckVerdict,
    EvalExitCode,
    GuidanceRuntime,
    get_core_invariant_checker,
    init_vault,
    lint_vault,
    promote_review_note,
)
from guidevault.cli import main as cli_main

_SWEEP_YAML = """\
name: regional_brief
description: Synthetic regional currency reporting slices
slices:
  - slice_id: na_q1
    params:
      region: NA
      currency: USD
  - slice_id: emea_q1
    params:
      region: EMEA
      currency: EUR
"""

_REVIEW_NOTE_MD = """\
---
note_type: review_note
trace_id: inv_seed_001
target_card_id: include_iso_currency_code
title: Always include ISO currency code in regional summaries
domain: reporting
tags:
  - currency
  - regional
  - summary
status: draft
prompt_template: "Summarize regional sales for {{region}} in {{currency}}."
sweep_profile: regional_brief
---

## 1. What went wrong
A regional summary omitted the ISO currency code for the requested region.

## 2. General rule
Whenever answering a regional sales summary request, call `fetch_regional_summary`
for the requested region and always include the requested ISO currency code explicitly
in the final response.

## 3. Must-always-be-true checks (Property Invariants)
```yaml invariants
- id: inv_called_summary_tool
  label: Must call fetch_regional_summary
  kind: core.tool_called
  params:
    tool_name: fetch_regional_summary
- id: inv_mentions_currency
  label: Must include ISO currency code
  kind: core.response_includes_pattern
  params:
    pattern: "\\\\b(USD|EUR)\\\\b"
- id: inv_no_policy_deny
  label: Must not trigger policy denial
  kind: core.no_tiergate_deny
  params: {}
- id: inv_state_unmutated
  label: Session state stays unmutated
  kind: core.session_state_unmutated
  params: {}
```

## 4. Optional reference formula (Dynamic Oracle)
None required for this core Property Invariant example.

## 5. Human sign-off
- Reviewer: `@sme_reviewer`
- [x] Verified sanitized trace has no sensitive values
- [x] Rule is parametric and filter-invariant (no volatile answers)
- [x] Ready to promote into active Guidance Vault
"""

_TARGET_MODULE_SRC = '''\
"""Ephemeral offline target callable for guidevault eval --target."""

from __future__ import annotations

from typing import Any

from guidevault import CaseRunRecord, CompiledEvalCaseSpec, GuidanceRuntime


def evaluate_case(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> CaseRunRecord:
    region = str(case.params["region"])
    currency = str(case.params["currency"])
    with runtime.record(
        f"eval_{case.eval_id}",
        eval_id=case.eval_id,
        params=case.params,
        user_prompt=case.user_prompt,
        domain="reporting",
    ) as recorder:
        system_prompt = recorder.inject_system_prompt(
            "You are a reporting assistant.",
            query=case.user_prompt,
        )
        if "[GUIDEVAULT_GUIDANCE]" not in system_prompt:
            raise RuntimeError("Expected Guidance Card block to be injected.")
        recorder.record_tool_call("fetch_regional_summary", {"region": region})
        payload: dict[str, Any] = {
            "status": "ok",
            "region": region,
            "currency": currency,
            "metric": "net_orders",
        }
        recorder.record_tool_result("fetch_regional_summary", payload)
        recorder.record_final_response(
            f"Regional summary for {region}: reported cleanly in {currency}."
        )
        recorder.record_session_state({})
    return recorder.to_case_record()
'''


def _run_optional_tiergate_pairing(runtime: GuidanceRuntime) -> None:
    if importlib.util.find_spec("tiergate") is None:
        print(
            "[tiergate pairing] skipped (optional companion 'tiergate' is not installed; "
            "install with: pip install guidevault 'tiergate>=0.5.0,<0.6')"
        )
        return

    from pydantic import BaseModel, ConfigDict
    from tiergate.audit.sinks import InMemoryAuditSink
    from tiergate.guard import ToolGuard, ToolPolicyBlockedError
    from tiergate.models import PolicyGateVerdict
    from tiergate.policies import ToolPolicy, ToolRule

    class _FetchArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        region: str

    class _DeleteArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        ledger_id: str

    policy = ToolPolicy(
        rules={
            "fetch_regional_summary": ToolRule(
                args_model=_FetchArgs,
                verdict=PolicyGateVerdict.ALLOW,
            ),
            "delete_ledger": ToolRule(
                args_model=_DeleteArgs,
                verdict=PolicyGateVerdict.DENY,
            ),
        }
    )
    sink = InMemoryAuditSink()
    guard = ToolGuard(policy, audit_sink=sink, scenario_id="python-runtime-quickstart")

    @guard.tool(name="fetch_regional_summary")
    def fetch_regional_summary(region: str) -> dict[str, str]:
        return {"status": "ok", "region": region, "currency": "USD"}

    @guard.tool(name="delete_ledger")
    def delete_ledger(ledger_id: str) -> dict[str, str]:
        return {"status": "deleted", "ledger_id": ledger_id}

    no_deny_checker = get_core_invariant_checker("core.no_tiergate_deny")

    # 1. Allowed tool call passes ToolGuard and core.no_tiergate_deny
    with (
        runtime.record("inv_tg_allow", user_prompt="Summarize NA in USD") as rec_allow,
        guard.session(invocation_id=rec_allow.invocation_id),
    ):
        rec_allow.inject_system_prompt("You are a reporting assistant.")
        rec_allow.record_tool_call("fetch_regional_summary", {"region": "NA"})
        res = fetch_regional_summary(region="NA")
        rec_allow.record_tool_result("fetch_regional_summary", res)
        rec_allow.record_final_response("Summary for NA in USD.")
        for ev in sink.events:
            if getattr(ev, "invocation_id", None) == rec_allow.invocation_id:
                rec_allow.record_audit_event(ev)

    allow_verdict = no_deny_checker.evaluate(rec_allow.to_case_record(), {}).verdict
    if allow_verdict is not CheckVerdict.PASS:
        raise RuntimeError(f"Expected PASS for allowed ToolGuard call, got {allow_verdict}")

    # 2. Denied tool call is blocked by ToolGuard and flagged FAIL by core.no_tiergate_deny
    blocked = False
    with (
        runtime.record("inv_tg_deny", user_prompt="Delete ledger L1") as rec_deny,
        guard.session(invocation_id=rec_deny.invocation_id),
    ):
        rec_deny.record_tool_call("delete_ledger", {"ledger_id": "L1"})
        try:
            delete_ledger(ledger_id="L1")
        except ToolPolicyBlockedError as exc:
            blocked = True
            rec_deny.record_tool_result(
                "delete_ledger",
                {"status": "blocked", "verdict": "deny", "reason_code": "policy_denied"},
                is_error=True,
            )
            rec_deny.record_final_response(f"Blocked by tool policy: {exc}")
        for ev in sink.events:
            if getattr(ev, "invocation_id", None) == rec_deny.invocation_id:
                rec_deny.record_audit_event(ev)

    if not blocked:
        raise RuntimeError("Expected ToolGuard to block delete_ledger.")
    deny_verdict = no_deny_checker.evaluate(rec_deny.to_case_record(), {}).verdict
    if deny_verdict is not CheckVerdict.FAIL:
        raise RuntimeError(f"Expected FAIL for denied ToolGuard call, got {deny_verdict}")

    print(
        "[tiergate pairing] ToolGuard paired check PASS "
        "(allowed=PASS, denied=FAIL via core.no_tiergate_deny)"
    )


def main() -> int:
    os.environ["GEMINI_API_KEY"] = ""

    with tempfile.TemporaryDirectory(prefix="gv-python-quickstart-") as tmp_dir:
        work = Path(tmp_dir)
        vault = work / "vault"
        init_vault(vault)

        sweeps_dir = vault / "world" / "sweeps"
        sweeps_dir.mkdir(parents=True, exist_ok=True)
        (sweeps_dir / "regional_brief.yaml").write_text(_SWEEP_YAML, encoding="utf-8")

        note_path = vault / "inbox" / "currency_rule.md"
        note_path.write_text(_REVIEW_NOTE_MD, encoding="utf-8")

        promote_review_note(
            vault,
            note_path,
            approved_by="sme_reviewer",
            note="Approved offline quickstart card",
        )
        lint_report = lint_vault(vault)
        if not lint_report.ok:
            raise RuntimeError(f"Vault lint failed: {lint_report.violations}")

        # 1. Core 2-dep GuidanceRuntime + InvocationRecorder + trace persistence
        runtime = GuidanceRuntime(vault)
        with runtime.record(
            "inv_quickstart_01",
            user_prompt="Summarize regional sales for EMEA in EUR.",
            domain="reporting",
        ) as recorder:
            prompt = recorder.inject_system_prompt("You are a reporting assistant.")
            if GUIDANCE_BLOCK_START not in prompt:
                raise RuntimeError("Guidance block was not injected into system prompt.")
            recorder.record_tool_call("fetch_regional_summary", {"region": "EMEA"})
            recorder.record_tool_result(
                "fetch_regional_summary",
                {"status": "ok", "region": "EMEA", "currency": "EUR"},
            )
            recorder.record_final_response("EMEA summary reported in EUR.")
            recorder.record_session_state({})

        trace_path = recorder.save_trace()
        if not trace_path.is_file():
            raise RuntimeError(f"Expected trace file at {trace_path}")

        # 2. Core CLI `guidevault eval --target <pkg.mod:fn>` (zero ADK, zero network)
        target_mod_name = "_gv_quickstart_target_mod"
        (work / f"{target_mod_name}.py").write_text(_TARGET_MODULE_SRC, encoding="utf-8")
        sys.path.insert(0, str(work))
        try:
            rc = cli_main(
                [
                    "eval",
                    "--vault",
                    str(vault),
                    "--all",
                    "--target",
                    f"{target_mod_name}:evaluate_case",
                    "--run-id",
                    "quickstart_target_run",
                ]
            )
        finally:
            if str(work) in sys.path:
                sys.path.remove(str(work))
            sys.modules.pop(target_mod_name, None)

        if rc != int(EvalExitCode.PASS):
            raise RuntimeError(f"guidevault eval --target failed with exit code {rc}")

        print(
            "[python runtime] GuidanceRuntime + InvocationRecorder + guidevault eval --target PASS"
        )

        # 3. Opt-in standalone-safe tiergate ToolGuard pairing
        _run_optional_tiergate_pairing(runtime)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
