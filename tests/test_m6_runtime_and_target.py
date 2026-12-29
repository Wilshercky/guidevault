"""M6 Red-Green TDD tests for GuidanceRuntime, InvocationRecorder, and eval --target."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import types as pytypes
from collections.abc import Generator, Mapping
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict

import guidevault
from guidevault.cli import main as cli_main
from guidevault.errors import (
    EvalRuntimeError,
    PathFenceViolationError,
    StaleEvalSpecError,
    TamperOrUnapprovedError,
    TraceNotFoundError,
)
from guidevault.evaluator import evaluate_vault_checks, run_target_eval
from guidevault.models import (
    ApprovalAction,
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    CompiledEvalCaseSpec,
    EvalExitCode,
    SweepProfile,
    SweepSlice,
)
from guidevault.promote import promote_review_note
from guidevault.registry import DomainPack, DomainPackRegistry
from guidevault.retriever import GUIDANCE_BLOCK_END, GUIDANCE_BLOCK_START
from guidevault.runtime import (
    DEFAULT_MAX_EVENTS_PER_INVOCATION,
    DEFAULT_MAX_INVOCATIONS,
    GuidanceRuntime,
    InvocationRecorder,
)
from guidevault.trace import load_invocation_trace
from guidevault.vault import (
    APPROVALS_REL_PATH,
    append_approval,
    init_vault,
    load_guidance_cards,
)


class _ParamOracleSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    region_template: str


class _ParameterizedOracle:
    """Dynamic Oracle requiring canonical case.params['region'] to pass."""

    @property
    def kind(self) -> str:
        return "m6pack.region_oracle"

    def validate_spec(self, spec: Mapping[str, Any]) -> _ParamOracleSpec:
        return _ParamOracleSpec.model_validate(spec)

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
        region = record.params.get("region")
        ok = (
            isinstance(region, str)
            and bool(region)
            and record.final_response is not None
            and f"region={region}" in record.final_response
        )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="dynamic_oracle",
            kind=self.kind,
            verdict=CheckVerdict.PASS if ok else CheckVerdict.FAIL,
            message=f"observed region param={region!r}",
            details={"region": region},
        )


def _setup_two_card_vault(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a vault with two approved active Guidance Cards (net_revenue + unrelated)."""
    vault = init_vault(tmp_path / "vault")
    card_a = vault / "guidance" / "net_revenue.md"
    card_a.write_text(
        "---\n"
        "id: card_net_revenue\n"
        "title: Exclude refunds from net revenue\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "  - refunds\n"
        "status: active\n"
        "priority: policy\n"
        "---\n"
        "Always exclude refunded orders when computing net revenue.\n",
        encoding="utf-8",
    )
    card_b = vault / "guidance" / "unrelated_tax.md"
    card_b.write_text(
        "---\n"
        "id: card_unrelated_tax\n"
        "title: Separate VAT display\n"
        "domain: accounting\n"
        "tags:\n"
        "  - vat\n"
        "  - invoices\n"
        "status: active\n"
        "priority: runbook\n"
        "---\n"
        "Always show VAT as a separate line item on invoices.\n",
        encoding="utf-8",
    )
    for card in load_guidance_cards(vault):
        append_approval(
            vault,
            card_id=card.id,
            spec_hash=card.spec_hash,
            approved_by="sme_alice",
            action=ApprovalAction.APPROVE,
            note="approved",
        )
    return vault, card_a, card_b


def _setup_promoted_target_vault(
    tmp_path: Path,
    *,
    with_oracle: bool = False,
    add_unrelated_active: bool = False,
) -> tuple[Path, str, DomainPackRegistry]:
    vault = init_vault(tmp_path / "vault")
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    (sweeps_dir / "regions.yaml").write_text(
        "name: regions\n"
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
        '```yaml oracle\nkind: m6pack.region_oracle\nspec:\n  region_template: "{{region}}"\n```\n'
        if with_oracle
        else "<!-- Optional -->\n"
    )
    domain = "m6pack" if with_oracle else "commerce"

    note_path = vault / "inbox" / "rev_m6.md"
    note_path.write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_m6_seed\n"
        "target_card_id: card_m6_rev\n"
        "title: Exclude refunds from net revenue\n"
        f"domain: {domain}\n"
        "tags:\n"
        "  - revenue\n"
        "  - net\n"
        "status: draft\n"
        'prompt_template: "Compute net revenue for {{region}}."\n'
        "sweep_profile: regions\n"
        "---\n\n"
        "## 1. What went wrong\n"
        "Refunds were included in net revenue.\n\n"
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
                name="m6pack",
                domain="m6pack",
                invariant_checkers={},
                oracle_runners={"m6pack.region_oracle": _ParameterizedOracle()},
                sweep_profiles={
                    "regions": SweepProfile(
                        name="regions",
                        slices=(
                            SweepSlice(slice_id="emea", params={"region": "EMEA"}),
                            SweepSlice(slice_id="apac", params={"region": "APAC"}),
                        ),
                    )
                },
            )
        )

    res = promote_review_note(vault, note_path, approved_by="alice", registry=reg)

    if add_unrelated_active:
        unrelated = vault / "guidance" / "unrelated_card.md"
        unrelated.write_text(
            "---\n"
            "id: card_unrelated\n"
            "title: Unrelated rule\n"
            "domain: billing\n"
            "tags: [billing]\n"
            "status: active\n"
            "priority: runbook\n"
            "---\n"
            "Always round invoice totals to two decimals.\n",
            encoding="utf-8",
        )
        uc = next(c for c in load_guidance_cards(vault) if c.id == "card_unrelated")
        append_approval(
            vault,
            card_id=uc.id,
            spec_hash=uc.spec_hash,
            approved_by="alice",
            action=ApprovalAction.APPROVE,
            note="approved",
        )

    return vault, res.card_spec_hash, reg


def _register_ephemeral_module(
    monkeypatch: pytest.MonkeyPatch,
    mod_name: str,
    attrs: Mapping[str, Any],
) -> None:
    mod = pytypes.ModuleType(mod_name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, mod_name, mod)


# ---------------------------------------------------------------------------
# 1. Core Exports & Zero-ADK Isolation
# ---------------------------------------------------------------------------


def test_top_level_exports_include_runtime_and_target_without_eager_adk() -> None:
    assert guidevault.GuidanceRuntime is GuidanceRuntime
    assert guidevault.InvocationRecorder is InvocationRecorder
    assert guidevault.DEFAULT_MAX_INVOCATIONS == DEFAULT_MAX_INVOCATIONS == 1000
    assert guidevault.DEFAULT_MAX_EVENTS_PER_INVOCATION == DEFAULT_MAX_EVENTS_PER_INVOCATION == 500
    assert guidevault.run_target_eval is run_target_eval

    code = (
        "import sys, guidevault\n"
        "assert 'google.adk' not in sys.modules\n"
        "assert 'mcp' not in sys.modules\n"
        "assert guidevault.GuidanceRuntime is not None\n"
        "assert guidevault.InvocationRecorder is not None\n"
        "assert guidevault.run_target_eval is not None\n"
        "assert guidevault.DEFAULT_MAX_INVOCATIONS == 1000\n"
        "assert guidevault.DEFAULT_MAX_EVENTS_PER_INVOCATION == 500\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. GuidanceRuntime Validation, Per-Call SHA-256 Gate, and R3-1 Premarked Prompt
# ---------------------------------------------------------------------------


def test_guidance_runtime_constructor_validation(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    with pytest.raises(ValueError, match="top_k"):
        GuidanceRuntime(vault, top_k=-1)
    with pytest.raises(ValueError, match="char_budget"):
        GuidanceRuntime(vault, char_budget=-1)
    with pytest.raises(ValueError, match="max_invocations"):
        GuidanceRuntime(vault, max_invocations=0)
    with pytest.raises(ValueError, match="max_events_per_invocation"):
        GuidanceRuntime(vault, max_events_per_invocation=0)


def test_guidance_runtime_per_call_sha256_gate_on_tampered_and_corrupt_vault(
    tmp_path: Path,
) -> None:
    vault, card_a, card_b = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    # Initial verified calls succeed
    cards = runtime.verify_active_cards()
    assert [c.id for c in cards] == ["card_net_revenue", "card_unrelated_tax"]
    res = runtime.retrieve("Compute net revenue excluding refunds")
    assert [m.card.id for m in res.matches] == ["card_net_revenue"]

    # 1. Tamper unrelated active card -> verify, retrieve, AND premarked inject_system_prompt fail
    original_b = card_b.read_text(encoding="utf-8")
    card_b.write_text(original_b + "\nTampered unrelated.\n", encoding="utf-8")
    for fn in (
        lambda: runtime.verify_active_cards(),
        lambda: runtime.retrieve("Compute net revenue"),
        lambda: runtime.inject_system_prompt(
            f"Base\n\n{GUIDANCE_BLOCK_START}\nold\n{GUIDANCE_BLOCK_END}",
            "Compute net revenue",
        ),
    ):
        with pytest.raises(TamperOrUnapprovedError) as exc_info:
            fn()
        assert exc_info.value.code == "TAMPER_OR_UNAPPROVED"
    card_b.write_text(original_b, encoding="utf-8")

    # 2. Tamper selected card -> fails closed immediately
    original_a = card_a.read_text(encoding="utf-8")
    card_a.write_text(original_a + "\nTampered selected.\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        runtime.inject_system_prompt("Base prompt", "Compute net revenue")
    card_a.write_text(original_a, encoding="utf-8")

    # 3. Corrupt approvals.jsonl -> fails closed immediately
    (vault / APPROVALS_REL_PATH).write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        runtime.verify_active_cards()


def test_guidance_runtime_premarked_prompt_r3_1_return_shapes_and_no_false_credit(
    tmp_path: Path,
) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault)
    premarked = (
        f"Base system prompt.\n\n{GUIDANCE_BLOCK_START}\n- preexisting\n{GUIDANCE_BLOCK_END}"
    )

    # 1. GuidanceRuntime.inject_system_prompt returns (base_prompt, RetrievalResult)
    with runtime.record("inv_premarked_rt", user_prompt="Compute net revenue") as rec1:
        returned = runtime.inject_system_prompt(
            premarked,
            "Compute net revenue",
            target="analytics_agent",
            recorder=rec1,
        )
        assert isinstance(returned, tuple)
        assert len(returned) == 2
        prompt_out, result_out = returned
        assert prompt_out == premarked
        assert [m.card.id for m in result_out.matches] == ["card_net_revenue"]

    case1 = rec1.to_case_record()
    assert case1.injected_cards == ()
    trace1 = rec1.to_invocation_trace()
    assert trace1.matched_cards == ()
    assert trace1.guidance_block == ""
    assert trace1.user_prompt == "Compute net revenue"
    assert trace1.agent_name == "analytics_agent"

    # 2. InvocationRecorder.inject_system_prompt returns unchanged base_prompt str
    with runtime.record("inv_premarked_rec") as rec2:
        str_out = rec2.inject_system_prompt(
            premarked,
            "Compute net revenue",
            target="analytics_agent",
        )
        assert isinstance(str_out, str)
        assert str_out == premarked

    case2 = rec2.to_case_record()
    assert case2.injected_cards == ()
    trace2 = rec2.to_invocation_trace()
    assert trace2.matched_cards == ()
    assert trace2.guidance_block == ""
    assert trace2.user_prompt == "Compute net revenue"
    assert trace2.agent_name == "analytics_agent"


def test_guidance_runtime_fresh_injection_empty_base_and_zero_match(tmp_path: Path) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    # Fresh injection on non-empty prompt
    with runtime.record("inv_fresh") as rec:
        prompt = rec.inject_system_prompt("You are helpful.", "Compute net revenue")
        assert prompt.startswith("You are helpful.\n\n" + GUIDANCE_BLOCK_START)
        assert GUIDANCE_BLOCK_END in prompt
        # Second call on already-injected prompt is idempotent and does not duplicate block
        prompt_again = rec.inject_system_prompt(prompt, "Compute net revenue")
        assert prompt_again == prompt

    case = rec.to_case_record()
    assert [ref.card_id for ref in case.injected_cards] == ["card_net_revenue"]
    trace = rec.to_invocation_trace()
    assert trace.missing_card_ids == ("card_unrelated_tax",)
    assert GUIDANCE_BLOCK_START in trace.guidance_block

    # Empty base_prompt returns formatted block directly (no leading blank lines)
    with runtime.record("inv_empty_base") as rec_empty:
        prompt_empty = rec_empty.inject_system_prompt("", "Compute net revenue")
        assert prompt_empty.startswith(GUIDANCE_BLOCK_START)
        assert prompt_empty.endswith(GUIDANCE_BLOCK_END)

    # Zero-match retrieval returns unchanged prompt and updates missing_card_ids
    with runtime.record("inv_zero_match") as rec_zero:
        prompt_zero = rec_zero.inject_system_prompt("Base.", "quantum astronomy xylophone")
        assert prompt_zero == "Base."
    trace_zero = rec_zero.to_invocation_trace()
    assert trace_zero.matched_cards == ()
    assert trace_zero.guidance_block == ""
    assert trace_zero.missing_card_ids == ("card_net_revenue", "card_unrelated_tax")


# ---------------------------------------------------------------------------
# 3. InvocationRecorder Lifecycle, ID Fence, Duplicate ID, FIFO Eviction, Redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        " inv_leading",
        "inv_trailing ",
        "inv_newline\n",
        "../escape",
        "nested/slash",
        "bad..dots",
        "has space",
    ],
)
def test_invocation_id_exact_raw_equality_fence(tmp_path: Path, bad_id: str) -> None:
    vault = init_vault(tmp_path / "vault")
    runtime = GuidanceRuntime(vault)
    with pytest.raises(PathFenceViolationError) as exc_info:
        runtime.record(bad_id)
    assert exc_info.value.code == "PATH_FENCE_VIOLATION"


def test_duplicate_id_rejected_and_post_exit_read_vs_write_and_fifo_eviction(
    tmp_path: Path,
) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault, max_invocations=2, max_events_per_invocation=2)

    with runtime.record("inv_1", eval_id="eval_explicit_1", params={"region": "EMEA"}) as rec1:
        # Duplicate retained ID rejected with ValueError
        with pytest.raises(ValueError, match="inv_1"):
            runtime.record("inv_1")

        rec1.record_tool_call("run_sql", {"sql": "SELECT 1"})
        rec1.record_tool_result("run_sql", {"rows": [1]}, is_error=False)
        rec1.record_final_response("Final answer 1")
        rec1.record_session_state({})

    # Post-exit writes MUST raise RuntimeError
    with pytest.raises(RuntimeError):
        rec1.inject_system_prompt("Base", "revenue")
    with pytest.raises(RuntimeError):
        runtime.inject_system_prompt("Base", "revenue", recorder=rec1)
    with pytest.raises(RuntimeError):
        rec1.record_tool_call("run_sql", {})
    with pytest.raises(RuntimeError):
        rec1.record_tool_result("run_sql", {})
    with pytest.raises(RuntimeError):
        rec1.record_tool_error("run_sql", "boom")
    with pytest.raises(RuntimeError):
        rec1.record_audit_event({"verdict": "allow"})
    with pytest.raises(RuntimeError):
        rec1.record_final_response("late")
    with pytest.raises(RuntimeError):
        rec1.record_session_state({})
    with pytest.raises(RuntimeError), rec1:
        pass

    # Post-exit reads continue to succeed while retained
    case1 = rec1.to_case_record()
    assert case1.eval_id == "eval_explicit_1"
    assert case1.params == {"region": "EMEA"}
    assert case1.final_response == "Final answer 1"
    assert case1.session_state_empty is True
    assert not hasattr(case1, "events")
    # Explicit eval_id override takes precedence
    assert rec1.to_case_record(eval_id="override_id").eval_id == "override_id"
    # Max events per invocation capped at 2 (tool_result + final_response kept)
    assert len(runtime.get_trace_events("inv_1")) == 2
    saved_path = rec1.save_trace()
    assert saved_path.is_file()
    assert load_invocation_trace(vault, "inv_1").invocation_id == "inv_1"

    # FIFO eviction: inv_2 and inv_3 evict inv_1 (max_invocations=2)
    with runtime.record("inv_2") as rec2:
        rec2.record_final_response("Two")
    with runtime.record("inv_3") as rec3:
        rec3.record_final_response("Three")

    assert runtime.list_invocation_ids() == ("inv_2", "inv_3")
    for op in (
        lambda: runtime.get_trace_events("inv_1"),
        lambda: runtime.get_injected_cards("inv_1"),
        lambda: runtime.get_case_run_record("inv_1"),
        lambda: runtime.build_invocation_trace("inv_1"),
        lambda: runtime.save_trace("inv_1"),
        lambda: rec1.to_case_record(),
        lambda: rec1.to_invocation_trace(),
        lambda: rec1.save_trace(),
    ):
        with pytest.raises(TraceNotFoundError) as exc_info:
            op()
        assert exc_info.value.code == "TRACE_NOT_FOUND"

    # Synchronous clear() empties all retained buffers
    runtime.clear()
    assert runtime.list_invocation_ids() == ()
    with pytest.raises(TraceNotFoundError):
        rec2.to_case_record()


async def test_invocation_recorder_async_context_manager_and_exception_propagation(
    tmp_path: Path,
) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    async def _run_failing_async_recorder() -> InvocationRecorder:
        async with runtime.record("inv_async_1") as rec_inner:
            rec_inner.record_tool_call("fetch", {"id": 1})
            raise KeyError("sentinel")

    with pytest.raises(KeyError, match="sentinel"):
        await _run_failing_async_recorder()

    # Exception was not swallowed; buffer retained recorded tool call
    case = runtime.get_case_run_record("inv_async_1")
    assert case.eval_id == "inv_async_1"
    assert len(case.tool_calls) == 1

    # Also verify direct async __aenter__/__aexit__ closes recorder on exception
    rec_ctx = runtime.record("inv_async_2")
    with pytest.raises(KeyError, match="sentinel2"):
        async with rec_ctx:
            raise KeyError("sentinel2")
    with pytest.raises(RuntimeError):
        rec_ctx.record_final_response("after error")


def test_key_and_value_secret_redaction_with_collision_disambiguation_and_no_caller_mutation(
    tmp_path: Path,
) -> None:
    class _AuditModel(BaseModel):
        verdict: str
        detail: str

    vault = init_vault(tmp_path / "vault")
    secret_tok = "sk" + "-" + ("Q" * 24)
    runtime = GuidanceRuntime(vault, extra_denylist=("corp_blocked_term",))

    caller_args: dict[str, Any] = {
        "alice@example.com": f"value with {secret_tok}",
        "bob@example.com": "value with corp_blocked_term",
        "carol@example.com": "plain",
        "api_key": "raw_key_val",
        "nested": {"corp_blocked_term_field": "corp_blocked_term inside"},
    }
    caller_resp: dict[str, Any] = {
        "user1@example.com": "ok",
        "user2@example.com": "ok2",
    }
    caller_state: dict[str, Any] = {"alice@example.com": 1, "safe_key": 2}
    caller_audit: dict[str, Any] = {
        "verdict": "allow",
        "alice@example.com": secret_tok,
    }

    with runtime.record("inv_redact") as rec:
        rec.record_tool_call("tool_corp_blocked_term", caller_args)
        rec.record_tool_result("tool_a", caller_resp, is_error=True)
        rec.record_tool_error("tool_b", ValueError(f"failed with {secret_tok}"))
        rec.record_audit_event(caller_audit)
        rec.record_audit_event(_AuditModel(verdict="allow", detail=f"tok={secret_tok}"))
        rec.record_audit_event(f"fallback audit {secret_tok}")
        rec.record_session_state(caller_state)
        rec.record_final_response(f"Done for alice@example.com with {secret_tok}")

        # Mismatched invocation_id in audit event raises ValueError
        with pytest.raises(ValueError, match="invocation_id"):
            rec.record_audit_event({"invocation_id": "other_inv", "verdict": "allow"})

    # Caller containers were NEVER mutated
    assert "alice@example.com" in caller_args
    assert caller_args["api_key"] == "raw_key_val"
    assert "is_error" not in caller_resp
    assert "invocation_id" not in caller_audit
    assert caller_state == {"alice@example.com": 1, "safe_key": 2}

    case = rec.to_case_record()
    # Tool call key + value redaction + deterministic collision disambiguation
    call_entry = case.tool_calls[0]
    assert call_entry["name"] == "tool_[REDACTED]"
    call_args = call_entry["args"]
    assert set(call_args.keys()) == {
        "[REDACTED]",
        "[REDACTED]_2",
        "[REDACTED]_3",
        "api_key",
        "nested",
    }
    assert call_args["[REDACTED]"] == "value with [REDACTED]"
    assert call_args["[REDACTED]_2"] == "value with [REDACTED]"
    assert call_args["[REDACTED]_3"] == "plain"
    assert call_args["api_key"] == "[REDACTED]"
    assert call_args["nested"] == {"[REDACTED]_field": "[REDACTED] inside"}

    # Tool result preserves is_error without mutating caller dict and disambiguates keys
    resp_entry = case.tool_responses[0]["response"]
    assert resp_entry["is_error"] is True
    assert "[REDACTED]" in resp_entry
    assert "[REDACTED]_2" in resp_entry

    # Tool error shape & redaction
    err_entry = case.tool_responses[1]["response"]
    assert err_entry["status"] == "error"
    assert err_entry["error_type"] == "ValueError"
    assert secret_tok not in err_entry["error"]
    assert "[REDACTED]" in err_entry["error"]

    # Audit events normalized (dict, Pydantic model, fallback) and stamped with invocation_id
    assert len(case.audit_events) == 3
    audit_ev = case.audit_events[0]
    assert audit_ev["invocation_id"] == "inv_redact"
    assert audit_ev["[REDACTED]"] == "[REDACTED]"
    assert case.audit_events[1]["invocation_id"] == "inv_redact"
    assert case.audit_events[1]["detail"] == "tok=[REDACTED]"
    assert case.audit_events[2]["invocation_id"] == "inv_redact"
    assert case.audit_events[2]["detail"] == "fallback audit [REDACTED]"

    # Session state keys sanitized
    assert case.session_state_empty is False
    assert case.session_state_mutated is True
    assert case.session_state_keys == ("[REDACTED]", "safe_key")

    # Final response redacted
    assert case.final_response == "Done for [REDACTED] with [REDACTED]"

    # Full serialized dump contains zero raw secret / PII / denylist strings
    dumped = json.dumps(rec.to_invocation_trace().model_dump(mode="json"))
    assert secret_tok not in dumped
    assert "alice@example.com" not in dumped
    assert "bob@example.com" not in dumped
    assert "corp_blocked_term" not in dumped
    assert "raw_key_val" not in dumped


def test_guidance_runtime_thread_safe_concurrent_recorders(tmp_path: Path) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    runtime = GuidanceRuntime(vault, max_invocations=50)
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            with runtime.record(f"inv_t_{idx}") as rec:
                rec.inject_system_prompt("Base", "net revenue")
                rec.record_tool_call("run_sql", {"idx": idx})
                rec.record_final_response(f"Answer {idx}")
                rec.record_session_state({})
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert len(runtime.list_invocation_ids()) == 12


# ---------------------------------------------------------------------------
# 4. Generic Callable Runner (guidevault eval --target & run_target_eval)
# ---------------------------------------------------------------------------


def test_target_eval_6step_preimport_tamper_gate_zero_pack_or_target_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, _ = _setup_promoted_target_vault(
        tmp_path,
        with_oracle=True,
        add_unrelated_active=True,
    )

    pack_factory_calls = 0
    target_calls = 0

    def _spy_pack_factory() -> DomainPack:
        nonlocal pack_factory_calls
        pack_factory_calls += 1
        return DomainPack(
            name="m6pack",
            domain="m6pack",
            invariant_checkers={},
            oracle_runners={"m6pack.region_oracle": _ParameterizedOracle()},
            sweep_profiles={},
        )

    def _spy_target(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> dict[str, Any]:
        nonlocal target_calls
        target_calls += 1
        del runtime
        return {"eval_id": case.eval_id, "invocation_id": "inv_x", "user_prompt": case.user_prompt}

    _register_ephemeral_module(
        monkeypatch,
        "_m6_spy_pack_mod",
        {"get_pack": _spy_pack_factory},
    )
    _register_ephemeral_module(
        monkeypatch,
        "_m6_spy_target_mod",
        {"run_case": _spy_target},
    )

    # Registry with an unloaded entry point for m6pack
    reg = DomainPackRegistry(discover=False)
    reg._entry_points["m6pack"] = EntryPoint(  # type: ignore[attr-defined]
        name="m6pack",
        value="_m6_spy_pack_mod:get_pack",
        group=DomainPackRegistry.ENTRY_POINT_GROUP,
    )

    # Case A: Tampered UNRELATED active card -> TamperOrUnapprovedError BEFORE pack or target!
    unrelated_path = vault / "guidance" / "unrelated_card.md"
    orig_unrelated = unrelated_path.read_text(encoding="utf-8")
    unrelated_path.write_text(orig_unrelated + "\nTampered!\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_spy_target_mod:run_case",
            registry=reg,
        )
    assert pack_factory_calls == 0
    assert target_calls == 0
    unrelated_path.write_text(orig_unrelated, encoding="utf-8")

    # Case B: Tampered SELECTED active card -> TamperOrUnapprovedError BEFORE pack or target!
    selected_path = vault / "guidance" / "card_m6_rev.md"
    orig_selected = selected_path.read_text(encoding="utf-8")
    selected_path.write_text(orig_selected + "\nTampered selected!\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_spy_target_mod:run_case",
            registry=reg,
        )
    assert pack_factory_calls == 0
    assert target_calls == 0
    selected_path.write_text(orig_selected, encoding="utf-8")

    # Case C: Corrupt state/approvals.jsonl -> TamperOrUnapprovedError BEFORE pack or target!
    approvals_path = vault / APPROVALS_REL_PATH
    orig_approvals = approvals_path.read_text(encoding="utf-8")
    approvals_path.write_text("{corrupt\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_spy_target_mod:run_case",
            registry=reg,
        )
    assert pack_factory_calls == 0
    assert target_calls == 0
    approvals_path.write_text(orig_approvals, encoding="utf-8")

    # Case D: Genuinely stale checks.json with VALID approvals -> StaleEvalSpecError, 0 target calls
    selected_path.write_text(orig_selected + "\nReapproved updated rule.\n", encoding="utf-8")
    updated_card = next(c for c in load_guidance_cards(vault) if c.id == "card_m6_rev")
    append_approval(
        vault,
        card_id=updated_card.id,
        spec_hash=updated_card.spec_hash,
        approved_by="alice",
        action=ApprovalAction.APPROVE,
        note="reapproved without recompile",
    )
    with pytest.raises(StaleEvalSpecError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_spy_target_mod:run_case",
            registry=reg,
        )
    assert target_calls == 0


def test_target_eval_omitted_params_canonical_projection_and_conflict_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=True)

    # Target returns Mapping with OMITTED params AND attempts to mutate case_copy.params!
    def _omitted_params_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> dict[str, Any]:
        region = case.params["region"]
        case.params["region"] = "MUTATED_BY_TARGET"
        with runtime.record(f"inv_{case.slice_id}") as rec:
            rec.inject_system_prompt("System.", case.user_prompt)
            rec.record_final_response(f"Computed net revenue for region={region}.")
            rec.record_session_state({})
        record = rec.to_case_record(eval_id=case.eval_id)
        dumped = record.model_dump(mode="json")
        dumped.pop("params", None)
        return dumped

    _register_ephemeral_module(
        monkeypatch,
        "_m6_omitted_target",
        {"run_case": _omitted_params_target},
    )

    report = evaluate_vault_checks(
        vault,
        card_ids=["card_m6_rev"],
        target_spec="_m6_omitted_target:run_case",
        registry=reg,
    )
    assert report.driver == "target"
    assert report.exit_code is EvalExitCode.PASS
    assert report.failed == 0
    assert report.errored == 0
    assert report.passed == 8  # (3 invariants + 1 oracle) x 2 slices

    # Conflicting nonempty record.params -> rejected as target_execution ERROR row
    def _conflict_params_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> dict[str, Any]:
        del runtime
        return {
            "eval_id": case.eval_id,
            "invocation_id": f"inv_bad_{case.slice_id}",
            "user_prompt": case.user_prompt,
            "params": {"region": "WRONG_REGION"},
            "final_response": "net revenue",
            "session_state_empty": True,
        }

    _register_ephemeral_module(
        monkeypatch,
        "_m6_conflict_target",
        {"run_case": _conflict_params_target},
    )
    bad_report = evaluate_vault_checks(
        vault,
        card_ids=["card_m6_rev"],
        target_spec="_m6_conflict_target:run_case",
        registry=reg,
    )
    assert bad_report.exit_code is EvalExitCode.ERROR
    assert bad_report.errored == 2
    assert all(r.check_id == "target_execution" for r in bad_report.results)
    assert all(r.kind == "core.target_execution" for r in bad_report.results)


def test_target_eval_supports_async_def_callable_instance_and_custom_awaitable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    async def _async_fn(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> CaseRunRecord:
        await asyncio.sleep(0)
        with runtime.record(f"inv_async_{case.slice_id}") as rec:
            rec.inject_system_prompt("Base", case.user_prompt)
            rec.record_final_response("Computed net revenue.")
            rec.record_session_state({})
        return rec.to_case_record(eval_id=case.eval_id)

    class _CallableInstance:
        def __call__(self, case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> CaseRunRecord:
            with runtime.record(f"inv_cls_{case.slice_id}") as rec:
                rec.inject_system_prompt("Base", case.user_prompt)
                rec.record_final_response("Computed net revenue.")
                rec.record_session_state({})
            return rec.to_case_record(eval_id=case.eval_id)

    class _CustomAwaitable:
        def __init__(self, case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> None:
            self._case = case
            self._runtime = runtime

        def __await__(self) -> Generator[Any, None, CaseRunRecord]:
            yield from asyncio.sleep(0).__await__()
            with self._runtime.record(f"inv_await_{self._case.slice_id}") as rec:
                rec.inject_system_prompt("Base", self._case.user_prompt)
                rec.record_final_response("Computed net revenue.")
                rec.record_session_state({})
            return rec.to_case_record(eval_id=self._case.eval_id)

    def _custom_awaitable_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> _CustomAwaitable:
        return _CustomAwaitable(case, runtime)

    _register_ephemeral_module(
        monkeypatch,
        "_m6_callable_kinds",
        {
            "async_fn": _async_fn,
            "callable_obj": _CallableInstance(),
            "custom_await": _custom_awaitable_target,
        },
    )

    for attr in ("async_fn", "callable_obj", "custom_await"):
        report = evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec=f"_m6_callable_kinds:{attr}",
            registry=reg,
        )
        assert report.exit_code is EvalExitCode.PASS, (attr, report)
        assert report.driver == "target"


async def test_target_eval_rejects_pending_and_completed_foreign_loop_futures_and_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    outer_loop = asyncio.get_running_loop()

    # Build a completed task on the outer (foreign) loop
    async def _done_coro() -> dict[str, Any]:
        return {
            "eval_id": "card_m6_rev__emea",
            "invocation_id": "inv_foreign_task",
            "user_prompt": "Compute net revenue for EMEA.",
            "final_response": "net revenue",
            "session_state_empty": True,
        }

    completed_task: asyncio.Task[dict[str, Any]] = outer_loop.create_task(_done_coro())
    await completed_task

    def _pending_future_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> asyncio.Future[dict[str, Any]]:
        del case, runtime
        return outer_loop.create_future()

    def _completed_future_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> asyncio.Future[dict[str, Any]]:
        del runtime
        fut: asyncio.Future[dict[str, Any]] = outer_loop.create_future()
        fut.set_result(
            {
                "eval_id": case.eval_id,
                "invocation_id": f"inv_done_fut_{case.slice_id}",
                "user_prompt": case.user_prompt,
                "final_response": "net revenue",
                "session_state_empty": True,
            }
        )
        return fut

    def _completed_task_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> asyncio.Task[dict[str, Any]]:
        del case, runtime
        return completed_task

    _register_ephemeral_module(
        monkeypatch,
        "_m6_foreign_loop_targets",
        {
            "pending_fut": _pending_future_target,
            "completed_fut": _completed_future_target,
            "completed_task": _completed_task_target,
        },
    )

    for attr in ("pending_fut", "completed_fut", "completed_task"):
        report = evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec=f"_m6_foreign_loop_targets:{attr}",
            registry=reg,
        )
        assert report.exit_code is EvalExitCode.ERROR, (attr, report)
        assert report.errored == 2, (attr, report)
        assert all(r.check_id == "target_execution" for r in report.results)
        assert all("another event loop" in r.message for r in report.results)


def test_target_eval_mid_sweep_tamper_propagates_sync_and_async(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    card_path = vault / "guidance" / "card_m6_rev.md"
    original_card = card_path.read_text(encoding="utf-8")

    def _sync_tamper_target(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> CaseRunRecord:
        card_path.write_text(original_card + "\nMid-sweep tamper!\n", encoding="utf-8")
        with runtime.record(f"inv_st_{case.slice_id}") as rec:
            rec.inject_system_prompt("Base", case.user_prompt)
        return rec.to_case_record(eval_id=case.eval_id)

    async def _async_tamper_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> CaseRunRecord:
        await asyncio.sleep(0)
        card_path.write_text(original_card + "\nMid-sweep async tamper!\n", encoding="utf-8")
        with runtime.record(f"inv_at_{case.slice_id}") as rec:
            rec.inject_system_prompt("Base", case.user_prompt)
        return rec.to_case_record(eval_id=case.eval_id)

    _register_ephemeral_module(
        monkeypatch,
        "_m6_mid_tamper",
        {
            "sync_tamper": _sync_tamper_target,
            "async_tamper": _async_tamper_target,
        },
    )

    for attr in ("sync_tamper", "async_tamper"):
        card_path.write_text(original_card, encoding="utf-8")
        with pytest.raises(TamperOrUnapprovedError):
            evaluate_vault_checks(
                vault,
                card_ids=["card_m6_rev"],
                target_spec=f"_m6_mid_tamper:{attr}",
                registry=reg,
            )


async def test_target_eval_mid_sweep_tamper_propagates_under_running_loop_worker_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    card_path = vault / "guidance" / "card_m6_rev.md"
    original_card = card_path.read_text(encoding="utf-8")

    async def _worker_tamper_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> CaseRunRecord:
        await asyncio.sleep(0)
        card_path.write_text(original_card + "\nWorker-thread tamper!\n", encoding="utf-8")
        with runtime.record(f"inv_wt_{case.slice_id}") as rec:
            rec.inject_system_prompt("Base", case.user_prompt)
        return rec.to_case_record(eval_id=case.eval_id)

    _register_ephemeral_module(
        monkeypatch,
        "_m6_worker_tamper",
        {"run_case": _worker_tamper_target},
    )

    with pytest.raises(TamperOrUnapprovedError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_worker_tamper:run_case",
            registry=reg,
        )


def test_target_eval_ordinary_error_continues_remaining_cases_and_cli_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    secret_tok = "sk" + "-" + ("W" * 24)

    def _partial_error_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> CaseRunRecord:
        if case.slice_id == "emea":
            raise ValueError(f"synthetic target failure leaking {secret_tok}")
        with runtime.record(f"inv_ok_{case.slice_id}") as rec:
            rec.inject_system_prompt("Base", case.user_prompt)
            rec.record_final_response("Computed net revenue for APAC.")
            rec.record_session_state({})
        return rec.to_case_record(eval_id=case.eval_id)

    _register_ephemeral_module(
        monkeypatch,
        "_m6_partial_target",
        {"run_case": _partial_error_target, "not_callable": 123},
    )

    # CLI --target executes both cases: EMEA ERROR (redacted), APAC PASS -> exit 2 + report written
    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--card",
            "card_m6_rev",
            "--target",
            "_m6_partial_target:run_case",
            "--run-id",
            "m6_partial_run",
        ]
    )
    captured = capsys.readouterr()
    assert rc == int(EvalExitCode.ERROR)
    assert secret_tok not in captured.err

    report_path = vault / "state" / "reports" / "m6_partial_run.json"
    assert report_path.is_file()
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data["driver"] == "target"
    assert report_data["exit_code"] == 2
    assert report_data["errored"] == 1
    assert report_data["passed"] == 3  # APAC passed all 3 invariants
    assert secret_tok not in report_path.read_text(encoding="utf-8")

    # Malformed / non-callable target -> exit 2 / EvalRuntimeError
    for bad_spec in (
        "no_colon",
        ":missing_mod",
        "missing_attr:",
        "_m6_partial_target:not_callable",
    ):
        with pytest.raises(EvalRuntimeError):
            evaluate_vault_checks(
                vault,
                card_ids=["card_m6_rev"],
                target_spec=bad_spec,
            )

    # Mismatched eval_id and unsupported return type -> target_execution ERROR rows
    def _bad_eval_id_target(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> dict[str, Any]:
        del runtime
        return {
            "eval_id": "wrong_eval_id",
            "invocation_id": f"inv_wrong_{case.slice_id}",
            "user_prompt": case.user_prompt,
        }

    def _bad_type_target(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> int:
        del case, runtime
        return 42

    _register_ephemeral_module(
        monkeypatch,
        "_m6_invalid_returns",
        {"bad_eval_id": _bad_eval_id_target, "bad_type": _bad_type_target},
    )
    for attr in ("bad_eval_id", "bad_type"):
        rep = evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec=f"_m6_invalid_returns:{attr}",
        )
        assert rep.exit_code is EvalExitCode.ERROR
        assert rep.errored == 2
        assert all(r.check_id == "target_execution" for r in rep.results)

    # Mutual exclusivity of --traces, --app, --target
    with pytest.raises(EvalRuntimeError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            traces_path=tmp_path / "x.jsonl",
            target_spec="_m6_partial_target:run_case",
        )

    # Direct run_target_eval enforces runtime.vault_root consistency and pre-import tamper gate
    other_vault = init_vault(tmp_path / "other_vault")
    other_rt = GuidanceRuntime(other_vault)
    with pytest.raises(EvalRuntimeError, match="vault_root"):
        run_target_eval(vault, "_m6_partial_target:run_case", [], runtime=other_rt)

    # Direct run_target_eval fails closed BEFORE importing target on tampered vault
    card_file = vault / "guidance" / "card_m6_rev.md"
    orig_card = card_file.read_text(encoding="utf-8")
    card_file.write_text(orig_card + "\nTampered direct.\n", encoding="utf-8")
    with pytest.raises(TamperOrUnapprovedError):
        run_target_eval(vault, "nonexistent_mod_never_imported:fn", [])
    card_file.write_text(orig_card, encoding="utf-8")

    # Cancellation propagates immediately (never downgraded to ERROR row)
    async def _cancelled_target(
        case: CompiledEvalCaseSpec,
        runtime: GuidanceRuntime,
    ) -> CaseRunRecord:
        del case, runtime
        raise asyncio.CancelledError("cancelled")

    _register_ephemeral_module(
        monkeypatch,
        "_m6_cancelled_target",
        {"run_case": _cancelled_target},
    )
    with pytest.raises(asyncio.CancelledError):
        evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec="_m6_cancelled_target:run_case",
        )


# ---------------------------------------------------------------------------
# 5. PR #19 Round-1 Astra Review Regressions (B1-B5, B7, N1-N2)
# ---------------------------------------------------------------------------


def test_r1_b1_invalid_run_id_with_output_path_stops_in_inert_step1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=True)
    verify_calls = 0
    pack_calls = 0
    target_calls = 0

    import guidevault.evaluator as eval_mod

    orig_verify = eval_mod.load_verified_active_cards

    def _spy_verify(vroot: Path | str) -> Any:
        nonlocal verify_calls
        verify_calls += 1
        return orig_verify(vroot)

    def _spy_pack_factory() -> DomainPack:
        nonlocal pack_calls
        pack_calls += 1
        return DomainPack(
            name="m6pack",
            domain="m6pack",
            invariant_checkers={},
            oracle_runners={"m6pack.region_oracle": _ParameterizedOracle()},
            sweep_profiles={},
        )

    def _spy_target(case: CompiledEvalCaseSpec, runtime: GuidanceRuntime) -> CaseRunRecord:
        nonlocal target_calls
        target_calls += 1
        return runtime.record(eval_id=case.eval_id).to_case_record()

    monkeypatch.setattr(eval_mod, "load_verified_active_cards", _spy_verify)
    _register_ephemeral_module(monkeypatch, "_b1_pack_mod", {"get_pack": _spy_pack_factory})
    _register_ephemeral_module(monkeypatch, "_b1_target_mod", {"run_case": _spy_target})

    reg = DomainPackRegistry(discover=False)
    reg._entry_points["m6pack"] = EntryPoint(  # type: ignore[attr-defined]
        name="m6pack",
        value="_b1_pack_mod:get_pack",
        group=DomainPackRegistry.ENTRY_POINT_GROUP,
    )

    for bad_run_id in ("../bad", " padded_id "):
        with pytest.raises(PathFenceViolationError) as exc_info:
            evaluate_vault_checks(
                vault,
                card_ids=["card_m6_rev"],
                target_spec="_b1_target_mod:run_case",
                registry=reg,
                output_path="state/result.json",
                run_id=bad_run_id,
            )
        assert exc_info.value.code == "PATH_FENCE_VIOLATION"

    assert verify_calls == 0
    assert pack_calls == 0
    assert target_calls == 0


def test_r1_b2_evicted_popped_and_cleared_recorders_cannot_attach_to_reused_id(
    tmp_path: Path,
) -> None:
    vault, _, _ = _setup_two_card_vault(tmp_path)
    rt = GuidanceRuntime(vault, max_invocations=1)

    # 1. Capacity=1 FIFO eviction + ID reuse: closed stale read raises TraceNotFoundError
    with rt.record("same", eval_id="old", params={"region": "EMEA"}) as old:
        old.record_final_response("first")
    rt.record("other")
    new = rt.record("same", eval_id="new", params={"region": "APAC"})
    new.record_final_response("second")

    for op in (
        lambda: old.to_case_record(),
        lambda: old.to_invocation_trace(),
        lambda: old.save_trace(),
    ):
        with pytest.raises(TraceNotFoundError):
            op()

    # Public runtime ID-based lookup still resolves the active replacement cleanly
    assert rt.get_case_run_record("same").eval_id == "new"
    assert rt.get_case_run_record("same").final_response == "second"

    # 2. Capacity=1 FIFO eviction + ID reuse: open stale write raises TraceNotFoundError
    rt.clear()
    stale_open = rt.record("same", eval_id="stale_open")
    rt.record("other")
    replacement = rt.record("same", eval_id="replacement")
    replacement.record_final_response("replacement answer")

    for write_op in (
        lambda: stale_open.record_final_response("stale write"),
        lambda: stale_open.record_tool_call("t", {}),
        lambda: stale_open.record_tool_result("t", {}),
        lambda: stale_open.record_tool_error("t", "err"),
        lambda: stale_open.record_audit_event({"verdict": "allow"}),
        lambda: stale_open.record_session_state({}),
        lambda: stale_open.inject_system_prompt("Base", "net revenue"),
        lambda: rt.inject_system_prompt("Base", "net revenue", recorder=stale_open),
    ):
        with pytest.raises(TraceNotFoundError):
            write_op()

    assert replacement.to_case_record().final_response == "replacement answer"

    # 3. Reuse after pop_trace()
    rt.clear()
    with rt.record("reused_pop", eval_id="pop_old") as pop_old:
        pop_old.record_final_response("before pop")
    rt.pop_trace("reused_pop")
    with rt.record("reused_pop", eval_id="pop_new") as pop_new:
        pop_new.record_final_response("after pop")
    with pytest.raises(TraceNotFoundError):
        pop_old.to_case_record()
    assert pop_new.to_case_record().final_response == "after pop"

    # 4. Reuse after clear()
    rt.clear()
    with rt.record("reused_pop", eval_id="after_clear") as after_clear:
        after_clear.record_final_response("fresh after clear")
    with pytest.raises(TraceNotFoundError):
        pop_new.to_case_record()
    assert after_clear.to_case_record().final_response == "fresh after clear"


def test_r1_b3_returned_case_run_record_instances_are_detached_and_revalidated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    def _build_valid(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
            rec.record_audit_event({"kind": "done"})
        return rec.to_case_record()

    # 1. Mutated nested audit_events[0]["invocation_id"] on EMEA only -> 1 ERROR, APAC passes
    def _mutated_audit_target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        rec = _build_valid(case, rt)
        if case.slice_id == "emea":
            rec.audit_events[0]["invocation_id"] = "different"
        return rec

    # 2. model_copy(update={"invocation_id": None}) on EMEA only -> 1 ERROR, APAC passes
    def _invalid_copy_target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        rec = _build_valid(case, rt)
        if case.slice_id == "emea":
            return rec.model_copy(update={"invocation_id": None})
        return rec

    _register_ephemeral_module(
        monkeypatch,
        "_b3_targets",
        {
            "mutated_audit": _mutated_audit_target,
            "invalid_copy": _invalid_copy_target,
        },
    )

    for attr in ("mutated_audit", "invalid_copy"):
        report = evaluate_vault_checks(
            vault,
            card_ids=["card_m6_rev"],
            target_spec=f"_b3_targets:{attr}",
            registry=reg,
        )
        assert report.exit_code is EvalExitCode.ERROR, (attr, report)
        assert report.errored == 1, (attr, report)
        assert report.passed == 3, (attr, report)
        err_rows = [r for r in report.results if r.verdict is CheckVerdict.ERROR]
        assert len(err_rows) == 1
        assert err_rows[0].eval_id == "card_m6_rev__emea"
        assert err_rows[0].check_id == "target_execution"


def test_r1_b4_target_resolution_and_validation_diagnostics_omit_secrets_and_raw_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    sample_tok = "sk" + "-" + ("Q" * 24)

    # 1. Module import raising a synthetic token-shaped string -> absent from stderr
    bad_mod_dir = tmp_path / "b4_mods"
    bad_mod_dir.mkdir()
    (bad_mod_dir / "_b4_exploding_mod.py").write_text(
        f"raise ValueError({sample_tok!r})\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "path", [str(bad_mod_dir), *sys.path])

    rc_import = cli_main(["eval", "--vault", str(vault), "--target", "_b4_exploding_mod:run_case"])
    err_import = capsys.readouterr().err
    assert rc_import == int(EvalExitCode.ERROR)
    assert sample_tok not in err_import
    assert "[REDACTED]" in err_import

    # 2. Malformed secret-shaped specifiers -> absent from stderr (both with & without ':')
    for bad_target in (f"bad_spec_{sample_tok}", f"{sample_tok}:run_case"):
        rc_spec = cli_main(["eval", "--vault", str(vault), "--target", bad_target])
        err_spec = capsys.readouterr().err
        assert rc_spec == int(EvalExitCode.ERROR)
        assert sample_tok not in err_spec

    # 3. Custom runtime denylist term on direct run_target_eval resolution failure -> redacted
    custom_rt = GuidanceRuntime(vault, extra_denylist=("custom_b4_secret",))
    with pytest.raises(EvalRuntimeError) as exc_info:
        run_target_eval(vault, "bad_custom_b4_secret_mod:fn", [], runtime=custom_rt)
    assert "custom_b4_secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # 4. Invalid mapping with extra api_key="fixture_only_value" -> absent from BOTH stderr & JSON
    def _extra_api_key_target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> dict[str, Any]:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        payload = dict(rec.to_case_record().model_dump())
        payload["api_key"] = "fixture_only_value"
        return payload

    _register_ephemeral_module(
        monkeypatch,
        "_b4_mapping_mod",
        {"run_case": _extra_api_key_target},
    )
    rc_map = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--target",
            "_b4_mapping_mod:run_case",
            "--run-id",
            "b4_invalid_map",
        ]
    )
    err_map = capsys.readouterr().err
    saved_report = (vault / "state" / "reports" / "b4_invalid_map.json").read_text(encoding="utf-8")
    assert rc_map == int(EvalExitCode.ERROR)
    assert "fixture_only_value" not in err_map
    assert "fixture_only_value" not in saved_report
    assert "api_key" in saved_report
    assert "extra_forbidden" in saved_report


def test_r1_b5_session_state_key_collision_disambiguation_and_repeat_stability(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    rt = GuidanceRuntime(vault)

    # 1. Two email-shaped keys disambiguate to [REDACTED] and [REDACTED]_2
    with rt.record("inv_b5_emails") as rec_emails:
        rec_emails.record_session_state({"a@example.org": 1, "b@example.org": 2})
        # Repeated identical snapshot keeps stable keys without inflating suffixes
        rec_emails.record_session_state({"a@example.org": 1, "b@example.org": 2})

    assert rec_emails.to_case_record().session_state_keys == ("[REDACTED]", "[REDACTED]_2")
    saved_emails = json.loads(rec_emails.save_trace().read_text(encoding="utf-8"))
    assert saved_emails["session_state_keys"] == ["[REDACTED]", "[REDACTED]_2"]

    # 2. Integer 1 and string "1" disambiguate to "1" and "1_2"
    with rt.record("inv_b5_int_str") as rec_num:
        rec_num.record_session_state({1: "a", "1": "b"})
        rec_num.record_session_state({1: "a", "1": "b"})

    assert rec_num.to_case_record().session_state_keys == ("1", "1_2")


def test_r1_b7_colliding_eval_ids_fail_closed_and_duplicate_card_ids_deduplicated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path / "dup", with_oracle=False)

    # 1. Duplicate card_ids=["card_m6_rev", "card_m6_rev"] -> 2 calls, 2 error rows (not 8)
    fail_calls = 0

    def _always_fail(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        nonlocal fail_calls
        del case, rt
        fail_calls += 1
        raise ValueError("ordinary")

    _register_ephemeral_module(monkeypatch, "_b7_fail_mod", {"run_case": _always_fail})
    dup_report = evaluate_vault_checks(
        vault,
        card_ids=["card_m6_rev", "card_m6_rev"],
        target_spec="_b7_fail_mod:run_case",
        registry=reg,
    )
    assert fail_calls == 2
    assert dup_report.errored == 2
    assert len(dup_report.results) == 2

    # 2. Two promoted cards alpha (beta__gamma) and alpha__beta (gamma) collide on
    # alpha__beta__gamma
    col_vault, _, col_reg = _setup_promoted_target_vault(tmp_path / "col", with_oracle=False)
    template = (col_vault / "inbox" / "processed" / "rev_m6.md").read_text(encoding="utf-8")
    for card, sid, region in (
        ("alpha", "beta__gamma", "EMEA"),
        ("alpha__beta", "gamma", "APAC"),
    ):
        note = col_vault / "inbox" / f"{card}.md"
        note.write_text(
            template.replace("card_m6_rev", card)
            .replace("inv_m6_seed", f"inv_{card}")
            .replace("sweep_profile: regions", f"sweep_profile: {card}"),
            encoding="utf-8",
        )
        (col_vault / "world" / "sweeps" / f"{card}.yaml").write_text(
            f"name: {card}\nslices:\n  - slice_id: {sid}\n    params:\n      region: {region}\n",
            encoding="utf-8",
        )
        promote_review_note(col_vault, note, approved_by="alice", registry=col_reg)

    collision_calls = 0

    def _collision_target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        nonlocal collision_calls
        collision_calls += 1
        return rt.record(eval_id=case.eval_id).to_case_record()

    _register_ephemeral_module(monkeypatch, "_b7_col_mod", {"run_case": _collision_target})

    with pytest.raises(EvalRuntimeError, match="alpha__beta__gamma"):
        evaluate_vault_checks(
            col_vault,
            card_ids=["alpha", "alpha__beta"],
            target_spec="_b7_col_mod:run_case",
            registry=col_reg,
        )
    assert collision_calls == 0

    # Direct run_target_eval also rejects colliding eval_ids BEFORE target invocation
    from guidevault.compiler import load_checks_spec

    checks_pair = [
        load_checks_spec(col_vault, "alpha"),
        load_checks_spec(col_vault, "alpha__beta"),
    ]
    with pytest.raises(EvalRuntimeError, match="alpha__beta__gamma"):
        run_target_eval(col_vault, "_b7_col_mod:run_case", checks_pair)
    assert collision_calls == 0


def test_r1_n1_audit_events_bounded_by_max_events_per_invocation(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    rt = GuidanceRuntime(vault, max_events_per_invocation=1)
    with rt.record("bounded") as rec:
        for i in range(5):
            rec.record_final_response(str(i))
            rec.record_audit_event({"index": i})

    trace = rec.to_invocation_trace()
    assert len(trace.events) == 1
    assert len(trace.audit_events) == 1
    assert trace.events[0].text_parts == ("4",)
    assert trace.audit_events[0]["index"] == 4


def test_r1_n2_unprintable_target_exception_becomes_structured_error_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    class _Unprintable(Exception):
        def __str__(self) -> str:
            raise TypeError("no error formatting")

    def _unprintable_target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        del case, rt
        raise _Unprintable()

    _register_ephemeral_module(monkeypatch, "_n2_mod", {"run_case": _unprintable_target})

    report = evaluate_vault_checks(
        vault,
        card_ids=["card_m6_rev"],
        target_spec="_n2_mod:run_case",
        registry=reg,
    )
    assert report.exit_code is EvalExitCode.ERROR
    assert report.errored == 2
    assert all(r.check_id == "target_execution" for r in report.results)
    assert all("_Unprintable" in r.message for r in report.results)


# ---------------------------------------------------------------------------
# 6. PR #19 Round-2 Astra Closure Regressions (B3, B4, N3)
# ---------------------------------------------------------------------------


def test_r2_b3_copied_model_undeclared_vars_top_level_and_nested_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    def _build_valid(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        return rec.to_case_record()

    def _top_level_extra_copy(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        rec = _build_valid(case, rt)
        if case.slice_id == "emea":
            copied = rec.model_copy(update={"api_key": "fixture_only_value"})
            assert "api_key" in vars(copied)
            assert copied.model_extra is None
            return copied
        return rec

    def _nested_extra_copy(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        rec = _build_valid(case, rt)
        if case.slice_id == "emea":
            bad_ref = rec.injected_cards[0].model_copy(update={"extra": 42})
            return rec.model_copy(update={"injected_cards": (bad_ref,)})
        return rec

    _register_ephemeral_module(
        monkeypatch,
        "_r2_b3_mod",
        {
            "instance": _top_level_extra_copy,
            "nested": _nested_extra_copy,
        },
    )

    for mode in ("instance", "nested"):
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--target",
                f"_r2_b3_mod:{mode}",
                "--run-id",
                f"r2_b3_{mode}",
            ]
        )
        stderr_text = capsys.readouterr().err
        report_raw = (vault / "state" / "reports" / f"r2_b3_{mode}.json").read_text(
            encoding="utf-8"
        )
        report_data = json.loads(report_raw)
        assert rc == int(EvalExitCode.ERROR), (mode, report_data)
        assert report_data["passed"] == 3, (mode, report_data)
        assert report_data["errored"] == 1, (mode, report_data)
        assert "fixture_only_value" not in stderr_text
        assert "fixture_only_value" not in report_raw
        err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
        assert len(err_rows) == 1
        assert err_rows[0]["check_id"] == "target_execution"
        assert "extra_forbidden" in err_rows[0]["message"]


def test_r2_b4_raised_validation_errors_and_module_eval_runtime_error_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    # 1. Target directly raising CaseRunRecord.model_validate(..., api_key="fixture_only_value")
    def _raises_validation_target(
        case: CompiledEvalCaseSpec,
        rt: GuidanceRuntime,
    ) -> CaseRunRecord:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id == "emea":
            payload = dict(record.model_dump())
            payload["api_key"] = "fixture_only_value"
            return CaseRunRecord.model_validate(payload)
        return record

    _register_ephemeral_module(
        monkeypatch,
        "_r2_b4_raised_mod",
        {"run_case": _raises_validation_target},
    )
    rc_raised = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--target",
            "_r2_b4_raised_mod:run_case",
            "--run-id",
            "r2_b4_raised",
        ]
    )
    err_raised = capsys.readouterr().err
    report_path = vault / "state" / "reports" / "r2_b4_raised.json"
    report_raw = report_path.read_text(encoding="utf-8")
    report_data = json.loads(report_raw)
    assert rc_raised == int(EvalExitCode.ERROR)
    assert report_data["passed"] == 3
    assert report_data["errored"] == 1
    assert "fixture_only_value" not in err_raised
    assert "fixture_only_value" not in report_raw
    assert "extra_forbidden" in report_raw

    # 2. Imported target module raising ValidationError at import time -> no report, no raw value
    mod_dir = tmp_path / "r2_b4_mods"
    mod_dir.mkdir()
    (mod_dir / "_r2_b4_invalid_import.py").write_text(
        "from guidevault import CaseRunRecord\n"
        'CaseRunRecord(eval_id="a", invocation_id="i", user_prompt="test", '
        'api_key="fixture_only_value")\n',
        encoding="utf-8",
    )
    (mod_dir / "_r2_b4_raises_gv.py").write_text(
        'from guidevault.errors import EvalRuntimeError\nraise EvalRuntimeError("orchid_marker")\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "path", [str(mod_dir), *sys.path])

    rc_import = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--target",
            "_r2_b4_invalid_import:run",
            "--run-id",
            "r2_b4_resolution",
        ]
    )
    err_import = capsys.readouterr().err
    assert rc_import == int(EvalExitCode.ERROR)
    assert not (vault / "state" / "reports" / "r2_b4_resolution.json").exists()
    assert "fixture_only_value" not in err_import
    assert "extra_forbidden" in err_import

    # 3. Imported module raising EvalRuntimeError("orchid_marker") under runtime denylist
    rt = GuidanceRuntime(vault, extra_denylist=("orchid_marker",))
    with pytest.raises(EvalRuntimeError) as exc_info:
        run_target_eval(vault, "_r2_b4_raises_gv:fn", [], runtime=rt)
    assert "orchid_marker" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_r2_n3_legacy_traces_driver_preserves_v011_run_id_and_repeated_card_behavior(
    tmp_path: Path,
) -> None:
    vault, spec_hash, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    traces_file = tmp_path / "legacy_input.jsonl"
    from guidevault.models import InjectedCardRef

    lines: list[str] = []
    for slice_id, region in (("emea", "EMEA"), ("apac", "APAC")):
        rec = CaseRunRecord(
            eval_id=f"card_m6_rev__{slice_id}",
            invocation_id=f"inv_leg_{slice_id}",
            params={"region": region},
            user_prompt=f"Compute net revenue for {region}.",
            injected_cards=(InjectedCardRef(card_id="card_m6_rev", spec_hash=spec_hash),),
            final_response="Computed net revenue.",
            session_state_empty=True,
        )
        lines.append(rec.model_dump_json())
    traces_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 1. Default replay: exit 0, 6 passed, 1 card_id
    rep_default = evaluate_vault_checks(vault, traces_path=traces_file, registry=reg)
    assert rep_default.exit_code is EvalExitCode.PASS
    assert rep_default.passed == 6
    assert len(rep_default.card_ids) == 1

    # 2. Legacy padded run_id accepted & normalized on --traces
    rep_padded = evaluate_vault_checks(
        vault,
        traces_path=traces_file,
        registry=reg,
        run_id=" padded ",
    )
    assert rep_padded.exit_code is EvalExitCode.PASS
    assert rep_padded.passed == 6
    assert len(rep_padded.card_ids) == 1
    assert rep_padded.run_id == "padded"

    # 3. Legacy repeated card_ids evaluated as in v0.1.1 (12 passed, 2 card_ids)
    rep_dup = evaluate_vault_checks(
        vault,
        traces_path=traces_file,
        registry=reg,
        card_ids=["card_m6_rev", "card_m6_rev"],
    )
    assert rep_dup.exit_code is EvalExitCode.PASS
    assert rep_dup.passed == 12
    assert len(rep_dup.card_ids) == 2


# ---------------------------------------------------------------------------
# 7. PR #19 Round-3 Astra Closure Regressions (B8, R3-N1, R3-N2)
# ---------------------------------------------------------------------------


def _setup_list_param_vault(tmp_path: Path) -> tuple[Path, DomainPackRegistry]:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    template = (vault / "inbox" / "processed" / "rev_m6.md").read_text(encoding="utf-8")
    note = vault / "inbox" / "regions_list.md"
    note.write_text(
        template.replace("card_m6_rev", "list_card")
        .replace("inv_m6_seed", "inv_list")
        .replace("sweep_profile: regions", "sweep_profile: list_profile"),
        encoding="utf-8",
    )
    (vault / "world" / "sweeps" / "list_profile.yaml").write_text(
        "name: list_profile\n"
        "slices:\n"
        "  - slice_id: single\n"
        "    params:\n"
        "      region: EMEA\n"
        "      labels: [north]\n"
        "  - slice_id: pair\n"
        "    params:\n"
        "      region: APAC\n"
        "      labels: [north, south]\n",
        encoding="utf-8",
    )
    promote_review_note(vault, note, approved_by="alice", registry=reg)
    return vault, reg


def test_r3_b8_unordered_set_and_frozenset_rejected_against_list_across_hash_seeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    vault, reg = _setup_list_param_vault(tmp_path)

    # 1. In-process check: 1-element set, 2-element set, 2-element frozenset each fail single slice
    # while the other valid slice continues executing and passes all 3 checks.
    active_case: dict[str, Any] = {}

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> CaseRunRecord:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        if case.slice_id == active_case["bad_slice"]:
            return rec.to_case_record(
                params={**case.params, "labels": active_case["bad_value"]},
            )
        return rec.to_case_record(params=dict(case.params))

    _register_ephemeral_module(monkeypatch, "_r3_b8_mod", {"run_case": _target})

    for bad_slice, bad_value in (
        ("single", {"north"}),
        ("pair", {"north", "south"}),
        ("pair", frozenset(["north", "south"])),
    ):
        active_case["bad_slice"] = bad_slice
        active_case["bad_value"] = bad_value
        report = evaluate_vault_checks(
            vault,
            card_ids=["list_card"],
            target_spec="_r3_b8_mod:run_case",
            registry=reg,
        )
        assert report.exit_code is EvalExitCode.ERROR, (bad_slice, bad_value, report)
        assert report.passed == 3, (bad_slice, bad_value, report)
        assert report.errored == 1, (bad_slice, bad_value, report)
        err_rows = [r for r in report.results if r.verdict is CheckVerdict.ERROR]
        assert len(err_rows) == 1
        assert err_rows[0].check_id == "target_execution"
        assert err_rows[0].eval_id == f"list_card__{bad_slice}"

    # 2. Subprocess check under BOTH PYTHONHASHSEED=1 and PYTHONHASHSEED=3
    probe_code = (
        "import sys, types\n"
        "from pathlib import Path\n"
        "from guidevault.evaluator import evaluate_vault_checks\n"
        "from guidevault.models import EvalExitCode\n"
        f"vault = Path({str(vault)!r})\n"
        "state = {}\n"
        "def run_case(case, rt):\n"
        "    with rt.record(eval_id=case.eval_id) as rec:\n"
        "        rec.inject_system_prompt('', case.user_prompt)\n"
        "        rec.record_session_state({})\n"
        "        rec.record_final_response('net revenue')\n"
        "    if case.slice_id == state['bad_slice']:\n"
        "        return rec.to_case_record(params={**case.params, 'labels': state['bad_val']})\n"
        "    return rec.to_case_record(params=dict(case.params))\n"
        "mod = types.ModuleType('_b8_sub_target')\n"
        "mod.run_case = run_case\n"
        "sys.modules['_b8_sub_target'] = mod\n"
        "for bad_slice, bad_val in (\n"
        "    ('single', {'north'}),\n"
        "    ('pair', {'north', 'south'}),\n"
        "    ('pair', frozenset(['north', 'south'])),\n"
        "):\n"
        "    state['bad_slice'] = bad_slice\n"
        "    state['bad_val'] = bad_val\n"
        "    rep = evaluate_vault_checks(\n"
        "        vault, card_ids=['list_card'], target_spec='_b8_sub_target:run_case'\n"
        "    )\n"
        "    assert rep.exit_code is EvalExitCode.ERROR, (bad_slice, bad_val, rep)\n"
        "    assert rep.passed == 3 and rep.errored == 1, (bad_slice, bad_val, rep)\n"
    )
    for seed in ("1", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "GEMINI_API_KEY": ""}
        proc = subprocess.run(  # noqa: S603
            [sys.executable, "-c", probe_code],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"PYTHONHASHSEED={seed} failed: {proc.stderr}"


def test_r3_n1_reserved_looking_copied_attrs_rejected_consistently_with_mappings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, reg = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    active: dict[str, Any] = {}

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> Any:
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id != "emea":
            return record
        attr_name: str = active["attr"]
        if active["as_mapping"]:
            payload = dict(record.model_dump())
            payload[attr_name] = 42
            return payload
        return record.model_copy(update={attr_name: 42})

    _register_ephemeral_module(monkeypatch, "_r3_n1_mod", {"run_case": _target})

    for attr_name in ("__private_note", "__pydantic_note"):
        for as_mapping in (False, True):
            active["attr"] = attr_name
            active["as_mapping"] = as_mapping
            report = evaluate_vault_checks(
                vault,
                card_ids=["card_m6_rev"],
                target_spec="_r3_n1_mod:run_case",
                registry=reg,
            )
            assert report.exit_code is EvalExitCode.ERROR, (attr_name, as_mapping, report)
            assert report.passed == 3, (attr_name, as_mapping, report)
            assert report.errored == 1, (attr_name, as_mapping, report)
            err_rows = [r for r in report.results if r.verdict is CheckVerdict.ERROR]
            assert len(err_rows) == 1
            assert "extra_forbidden" in err_rows[0].message


def test_r3_n2_non_callable_type_name_respects_runtime_extra_denylist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    class Orchid_Marker:
        pass

    _register_ephemeral_module(monkeypatch, "_r3_n2_mod", {"obj": Orchid_Marker()})
    rt = GuidanceRuntime(vault, extra_denylist=("orchid_marker",))

    with pytest.raises(EvalRuntimeError) as exc_info:
        run_target_eval(vault, "_r3_n2_mod:obj", [], runtime=rt)

    msg = str(exc_info.value)
    assert "orchid_marker" not in msg.casefold()
    assert "[REDACTED]" in msg


# ---------------------------------------------------------------------------
# 8. PR #19 Round-4 Astra Closure Regressions (B9)
# ---------------------------------------------------------------------------


def test_r4_b9_injected_cards_containers_and_variants_revalidated_without_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from collections import deque

    from guidevault.models import InjectedCardRef

    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    class _SubRef(InjectedCardRef):
        sneaky: str = "fixture_only_sub_secret"

    state: dict[str, Any] = {}
    seen_slices: list[str] = []

    def _wrap_container(container_kind: str, ref: InjectedCardRef) -> Any:
        ref_any: Any = ref
        if container_kind == "tuple":
            return (ref_any,)
        if container_kind == "set":
            return {ref_any}
        if container_kind == "frozenset":
            return frozenset([ref_any])
        if container_kind == "deque":
            return deque([ref_any])
        if container_kind == "iter":
            return iter([ref_any])
        raise AssertionError(f"Unknown container kind: {container_kind}")

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> Any:
        seen_slices.append(case.slice_id)
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id != "emea":
            return record

        base_ref = record.injected_cards[0]
        variant: str = state["variant"]
        if variant == "valid":
            ref = base_ref
        elif variant == "ordinary_extra":
            ref = base_ref.model_copy(update={"ordinary_extra": "fixture_only_secret_42"})
        elif variant == "spec_hash_none":
            ref = base_ref.model_copy(update={"spec_hash": None})
        elif variant == "private_note":
            ref = base_ref.model_copy(update={"__private_note": "fixture_only_secret_priv"})
        elif variant == "pydantic_note":
            ref = base_ref.model_copy(update={"__pydantic_note": "fixture_only_secret_pyd"})
        elif variant == "subclass":
            ref = _SubRef(card_id=base_ref.card_id, spec_hash=base_ref.spec_hash)
        else:
            raise AssertionError(f"Unknown variant: {variant}")

        wrapped = _wrap_container(state["container"], ref)
        if state["return_form"] == "mapping":
            payload = dict(record.model_dump())
            payload["injected_cards"] = wrapped
            return payload
        return record.model_copy(update={"injected_cards": wrapped})

    _register_ephemeral_module(monkeypatch, "_r4_b9_mod", {"run_case": _target})

    secret_tokens = (
        "fixture_only_secret_42",
        "fixture_only_secret_priv",
        "fixture_only_secret_pyd",
        "fixture_only_sub_secret",
    )

    # 1. Full 2 x 3 x 5 matrix (return_form x container x variant)
    idx = 0
    for return_form in ("mapping", "instance"):
        for container in ("tuple", "set", "frozenset"):
            for variant in (
                "valid",
                "ordinary_extra",
                "spec_hash_none",
                "private_note",
                "pydantic_note",
            ):
                idx += 1
                seen_slices.clear()
                state["return_form"] = return_form
                state["container"] = container
                state["variant"] = variant
                run_id = f"r4_b9_m_{idx}"
                rc = cli_main(
                    [
                        "eval",
                        "--vault",
                        str(vault),
                        "--target",
                        "_r4_b9_mod:run_case",
                        "--run-id",
                        run_id,
                    ]
                )
                stderr_text = capsys.readouterr().err
                report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(
                    encoding="utf-8"
                )
                report_data = json.loads(report_raw)
                assert seen_slices == ["emea", "apac"], (return_form, container, variant)
                for tok in secret_tokens:
                    assert tok not in stderr_text, (return_form, container, variant, tok)
                    assert tok not in report_raw, (return_form, container, variant, tok)
                if variant == "valid":
                    assert rc == int(EvalExitCode.PASS), (return_form, container, report_data)
                    assert report_data["passed"] == 6
                    assert report_data["failed"] == 0
                    assert report_data["errored"] == 0
                else:
                    assert rc == int(EvalExitCode.ERROR), (
                        return_form,
                        container,
                        variant,
                        report_data,
                    )
                    assert report_data["passed"] == 3, (
                        return_form,
                        container,
                        variant,
                        report_data,
                    )
                    assert report_data["failed"] == 0
                    assert report_data["errored"] == 1
                    err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
                    assert len(err_rows) == 1
                    assert err_rows[0]["check_id"] == "target_execution"
                    assert err_rows[0]["eval_id"] == "card_m6_rev__emea"

    # 2. Subclass bypass inside set and frozenset + deque and iter containers on injected_cards
    extra_cases = (
        ("mapping", "set", "subclass"),
        ("instance", "set", "subclass"),
        ("mapping", "frozenset", "subclass"),
        ("instance", "frozenset", "subclass"),
        ("mapping", "deque", "ordinary_extra"),
        ("instance", "deque", "ordinary_extra"),
        ("mapping", "iter", "ordinary_extra"),
        ("instance", "iter", "ordinary_extra"),
    )
    for case_num, (return_form, container, variant) in enumerate(extra_cases, start=1):
        seen_slices.clear()
        state["return_form"] = return_form
        state["container"] = container
        state["variant"] = variant
        run_id = f"r4_b9_ex_{case_num}"
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--target",
                "_r4_b9_mod:run_case",
                "--run-id",
                run_id,
            ]
        )
        stderr_text = capsys.readouterr().err
        report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(encoding="utf-8")
        report_data = json.loads(report_raw)
        assert seen_slices == ["emea", "apac"], (return_form, container, variant)
        assert rc == int(EvalExitCode.ERROR), (return_form, container, variant, report_data)
        assert report_data["passed"] == 3
        assert report_data["failed"] == 0
        assert report_data["errored"] == 1
        for tok in secret_tokens:
            assert tok not in stderr_text
            assert tok not in report_raw


def test_r4_b9_unhashable_detached_set_in_non_schema_fields_fails_closed_per_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)
    mode_state: dict[str, str] = {}
    seen_slices: list[str] = []

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> Any:
        seen_slices.append(case.slice_id)
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id != "emea":
            return record
        valid_ref = record.injected_cards[0]
        tagged_ref: Any = valid_ref.model_copy(
            update={"ordinary_extra": "fixture_only_unhash_secret"}
        )
        mode = mode_state["mode"]
        if mode == "params_set":
            return rec.to_case_record(params={"labels": {tagged_ref}})
        if mode == "params_frozenset":
            return rec.to_case_record(params={"labels": frozenset([tagged_ref])})
        if mode == "extra_set":
            return record.model_copy(update={"ordinary_extra": {tagged_ref}})
        return record.model_copy(update={"ordinary_extra": frozenset([tagged_ref])})

    _register_ephemeral_module(monkeypatch, "_r4_b9_unhash_mod", {"run_case": _target})

    for mode in ("params_set", "params_frozenset", "extra_set", "extra_frozenset"):
        seen_slices.clear()
        mode_state["mode"] = mode
        run_id = f"r4_b9_{mode}"
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--target",
                "_r4_b9_unhash_mod:run_case",
                "--run-id",
                run_id,
            ]
        )
        stderr_text = capsys.readouterr().err
        report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(encoding="utf-8")
        report_data = json.loads(report_raw)
        assert seen_slices == ["emea", "apac"], mode
        assert rc == int(EvalExitCode.ERROR), (mode, report_data)
        assert report_data["passed"] == 3, (mode, report_data)
        assert report_data["failed"] == 0, (mode, report_data)
        assert report_data["errored"] == 1, (mode, report_data)
        err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
        assert len(err_rows) == 1
        assert err_rows[0]["check_id"] == "target_execution"
        assert err_rows[0]["eval_id"] == "card_m6_rev__emea"
        assert "non-hashable detached elements" in err_rows[0]["message"]
        assert "fixture_only_unhash_secret" not in stderr_text
        assert "fixture_only_unhash_secret" not in report_raw
        assert "non-hashable detached elements" in stderr_text


def test_r5_b10_legacy_getitem_sequences_revalidated_without_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from guidevault.models import InjectedCardRef

    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    class _LegacyLenSeq:
        def __init__(self, items: list[Any]) -> None:
            self._items = tuple(items)

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> Any:
            return self._items[idx]

    class _LegacyGetitemOnlySeq:
        def __init__(self, items: list[Any]) -> None:
            self._items = tuple(items)

        def __getitem__(self, idx: int) -> Any:
            return self._items[idx]

    class _SubRef(InjectedCardRef):
        sneaky: str = "fixture_only_sub_secret"

    state: dict[str, Any] = {}
    seen_slices: list[str] = []

    def _wrap_container(container_kind: str, ref: InjectedCardRef) -> Any:
        ref_any: Any = ref
        if container_kind == "tuple":
            return (ref_any,)
        if container_kind == "set":
            return {ref_any}
        if container_kind == "frozenset":
            return frozenset([ref_any])
        if container_kind == "legacy_len":
            return _LegacyLenSeq([ref_any])
        if container_kind == "legacy_getitem_only":
            return _LegacyGetitemOnlySeq([ref_any])
        raise AssertionError(f"Unknown container kind: {container_kind}")

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> Any:
        seen_slices.append(case.slice_id)
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id != "emea":
            return record

        base_ref = record.injected_cards[0]
        variant: str = state["variant"]
        if variant == "valid":
            ref = base_ref
        elif variant == "ordinary_extra":
            ref = base_ref.model_copy(update={"ordinary_extra": "fixture_only_extra_42"})
        elif variant == "spec_hash_none":
            ref = base_ref.model_copy(update={"spec_hash": None})
        elif variant == "private_note":
            ref = base_ref.model_copy(update={"__private_note": "fixture_only_priv"})
        elif variant == "pydantic_note":
            ref = base_ref.model_copy(update={"__pydantic_note": "fixture_only_pyd"})
        elif variant == "subclass":
            ref = _SubRef(card_id=base_ref.card_id, spec_hash=base_ref.spec_hash)
        else:
            raise AssertionError(f"Unknown variant: {variant}")

        wrapped = _wrap_container(state["container"], ref)
        if state["return_form"] == "mapping":
            payload = dict(record.model_dump())
            payload["injected_cards"] = wrapped
            return payload
        return record.model_copy(update={"injected_cards": wrapped})

    _register_ephemeral_module(monkeypatch, "_r5_b10_mod", {"run_case": _target})

    # Full 2 x 5 x 5 matrix covering tuple/set/frozenset + both legacy __getitem__ sequences
    idx = 0
    for return_form in ("mapping", "instance"):
        for container in ("tuple", "set", "frozenset", "legacy_len", "legacy_getitem_only"):
            for variant in (
                "valid",
                "ordinary_extra",
                "spec_hash_none",
                "private_note",
                "pydantic_note",
            ):
                idx += 1
                seen_slices.clear()
                state["return_form"] = return_form
                state["container"] = container
                state["variant"] = variant
                run_id = f"r5_b10_m_{idx}"
                rc = cli_main(
                    [
                        "eval",
                        "--vault",
                        str(vault),
                        "--target",
                        "_r5_b10_mod:run_case",
                        "--run-id",
                        run_id,
                    ]
                )
                stderr_text = capsys.readouterr().err
                report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(
                    encoding="utf-8"
                )
                report_data = json.loads(report_raw)
                assert seen_slices == ["emea", "apac"], (return_form, container, variant)
                if variant == "valid":
                    assert rc == int(EvalExitCode.PASS), (return_form, container, report_data)
                    assert report_data["passed"] == 6
                    assert report_data["failed"] == 0
                    assert report_data["errored"] == 0
                else:
                    assert rc == int(EvalExitCode.ERROR), (
                        return_form,
                        container,
                        variant,
                        report_data,
                    )
                    assert report_data["passed"] == 3
                    assert report_data["failed"] == 0
                    assert report_data["errored"] == 1
                    err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
                    assert len(err_rows) == 1
                    assert err_rows[0]["check_id"] == "target_execution"
                    assert err_rows[0]["eval_id"] == "card_m6_rev__emea"
                assert "fixture_only_" not in stderr_text
                assert "fixture_only_" not in report_raw

    # Subclass bypass inside both legacy __getitem__ sequences across mapping and instance
    for return_form in ("mapping", "instance"):
        for container in ("legacy_len", "legacy_getitem_only"):
            seen_slices.clear()
            state["return_form"] = return_form
            state["container"] = container
            state["variant"] = "subclass"
            run_id = f"r5_b10_sub_{return_form}_{container}"
            rc = cli_main(
                [
                    "eval",
                    "--vault",
                    str(vault),
                    "--target",
                    "_r5_b10_mod:run_case",
                    "--run-id",
                    run_id,
                ]
            )
            stderr_text = capsys.readouterr().err
            report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(
                encoding="utf-8"
            )
            report_data = json.loads(report_raw)
            assert seen_slices == ["emea", "apac"]
            assert rc == int(EvalExitCode.ERROR)
            assert report_data["passed"] == 3
            assert report_data["failed"] == 0
            assert report_data["errored"] == 1
            err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
            assert len(err_rows) == 1
            assert err_rows[0]["check_id"] == "target_execution"
            assert "fixture_only_" not in stderr_text
            assert "fixture_only_" not in report_raw


def test_r5_b10_legacy_getitem_other_sequences_and_hostile_iteration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from pydantic import BaseModel

    vault, _, _ = _setup_promoted_target_vault(tmp_path, with_oracle=False)

    class _LegacySeq:
        def __init__(self, items: list[Any]) -> None:
            self._items = tuple(items)

        def __getitem__(self, idx: int) -> Any:
            return self._items[idx]

    hostile_runtime_token = "sk" + "-" + "hostile1234567890abcdef1234"
    hostile_key_token = "sk" + "-" + "hostileabcdef12345678901234"

    class _HostileRuntimeSeq:
        def __getitem__(self, idx: int) -> Any:
            raise RuntimeError(f"boom {hostile_runtime_token} fixture_only_hostile")

    class _HostileKeySeq:
        def __getitem__(self, idx: int) -> Any:
            raise KeyError(f"bad-key {hostile_key_token} fixture_only_key")

    class _MiniTool(BaseModel):
        name: str
        ok: bool = True

    class _MiniAudit(BaseModel):
        invocation_id: str
        kind: str = "tool"

    mode_state: dict[str, str] = {}
    seen_slices: list[str] = []

    def _target(case: CompiledEvalCaseSpec, rt: GuidanceRuntime) -> Any:
        seen_slices.append(case.slice_id)
        with rt.record(eval_id=case.eval_id) as rec:
            rec.inject_system_prompt("", case.user_prompt)
            rec.record_session_state({})
            rec.record_final_response("net revenue")
        record = rec.to_case_record()
        if case.slice_id != "emea":
            return record
        valid_ref: Any = record.injected_cards[0].model_copy(
            update={"ordinary_extra": "fixture_only_unordered_secret"}
        )
        mode = mode_state["mode"]
        if mode == "tool_calls_legacy_model":
            return record.model_copy(update={"tool_calls": _LegacySeq([_MiniTool(name="calc")])})
        if mode == "audit_events_legacy_bad_inv":
            return record.model_copy(
                update={"audit_events": _LegacySeq([_MiniAudit(invocation_id="other_inv")])}
            )
        if mode == "tool_calls_set_model":
            return record.model_copy(update={"tool_calls": {valid_ref}})
        if mode == "audit_events_frozenset_model":
            return record.model_copy(update={"audit_events": frozenset([valid_ref])})
        if mode == "hostile_runtime":
            return record.model_copy(update={"injected_cards": _HostileRuntimeSeq()})
        return record.model_copy(update={"tool_calls": _HostileKeySeq()})

    _register_ephemeral_module(monkeypatch, "_r5_b10_other_mod", {"run_case": _target})

    # 1. Legacy __getitem__ sequence of BaseModel on tool_calls detaches to plain dict -> PASS
    seen_slices.clear()
    mode_state["mode"] = "tool_calls_legacy_model"
    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--target",
            "_r5_b10_other_mod:run_case",
            "--run-id",
            "r5_b10_tool_legacy",
        ]
    )
    capsys.readouterr()
    report_data = json.loads(
        (vault / "state" / "reports" / "r5_b10_tool_legacy.json").read_text(encoding="utf-8")
    )
    assert seen_slices == ["emea", "apac"]
    assert rc == int(EvalExitCode.PASS)
    assert report_data["passed"] == 6
    assert report_data["failed"] == 0
    assert report_data["errored"] == 0

    # 2. Legacy __getitem__ sequence on audit_events detaches model -> fails invocation_id check
    seen_slices.clear()
    mode_state["mode"] = "audit_events_legacy_bad_inv"
    rc = cli_main(
        [
            "eval",
            "--vault",
            str(vault),
            "--target",
            "_r5_b10_other_mod:run_case",
            "--run-id",
            "r5_b10_audit_legacy",
        ]
    )
    capsys.readouterr()
    report_data = json.loads(
        (vault / "state" / "reports" / "r5_b10_audit_legacy.json").read_text(encoding="utf-8")
    )
    assert seen_slices == ["emea", "apac"]
    assert rc == int(EvalExitCode.ERROR)
    assert report_data["passed"] == 3
    assert report_data["failed"] == 0
    assert report_data["errored"] == 1
    err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
    assert len(err_rows) == 1
    assert err_rows[0]["check_id"] == "target_execution"
    assert "value_error" in err_rows[0]["message"]

    # 3. Unordered set/frozenset of BaseModel on tool_calls/audit_events still fail closed
    for mode in ("tool_calls_set_model", "audit_events_frozenset_model"):
        seen_slices.clear()
        mode_state["mode"] = mode
        run_id = f"r5_b10_{mode}"
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--target",
                "_r5_b10_other_mod:run_case",
                "--run-id",
                run_id,
            ]
        )
        stderr_text = capsys.readouterr().err
        report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(encoding="utf-8")
        report_data = json.loads(report_raw)
        assert seen_slices == ["emea", "apac"], mode
        assert rc == int(EvalExitCode.ERROR), mode
        assert report_data["passed"] == 3
        assert report_data["failed"] == 0
        assert report_data["errored"] == 1
        err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
        assert len(err_rows) == 1
        assert err_rows[0]["check_id"] == "target_execution"
        assert "non-hashable detached elements" in err_rows[0]["message"]
        assert "fixture_only_" not in stderr_text
        assert "fixture_only_" not in report_raw

    # 4. Hostile __getitem__ raising RuntimeError or KeyError becomes safe per-slice ERROR
    for mode, secret in (
        ("hostile_runtime", hostile_runtime_token),
        ("hostile_key", hostile_key_token),
    ):
        seen_slices.clear()
        mode_state["mode"] = mode
        run_id = f"r5_b10_{mode}"
        rc = cli_main(
            [
                "eval",
                "--vault",
                str(vault),
                "--target",
                "_r5_b10_other_mod:run_case",
                "--run-id",
                run_id,
            ]
        )
        stderr_text = capsys.readouterr().err
        report_raw = (vault / "state" / "reports" / f"{run_id}.json").read_text(encoding="utf-8")
        report_data = json.loads(report_raw)
        assert seen_slices == ["emea", "apac"], mode
        assert rc == int(EvalExitCode.ERROR), mode
        assert report_data["passed"] == 3
        assert report_data["failed"] == 0
        assert report_data["errored"] == 1
        err_rows = [r for r in report_data["results"] if r["verdict"] == "ERROR"]
        assert len(err_rows) == 1
        assert err_rows[0]["check_id"] == "target_execution"
        assert err_rows[0]["eval_id"] == "card_m6_rev__emea"
        assert secret not in stderr_text
        assert secret not in report_raw
        assert "[REDACTED]" in err_rows[0]["message"]

    # 5. Verify custom runtime extra_denylist redacts hostile __getitem__ via run_target_eval
    from guidevault.compiler import load_checks_spec

    mode_state["mode"] = "hostile_runtime"
    seen_slices.clear()
    checks = load_checks_spec(vault, "card_m6_rev")
    rt = GuidanceRuntime(vault, extra_denylist=["fixture_only_hostile"])
    records, errs = run_target_eval(vault, "_r5_b10_other_mod:run_case", [checks], runtime=rt)
    assert seen_slices == ["emea", "apac"]
    assert "card_m6_rev__apac" in records
    assert len(errs) == 1
    assert errs[0].check_id == "target_execution"
    assert "fixture_only_hostile" not in errs[0].message
    assert hostile_runtime_token not in errs[0].message
