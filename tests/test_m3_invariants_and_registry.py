"""M3 TDD tests for CaseRunRecord tri-state honesty, 7 core.* invariants, and registry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import ValidationError

from guidevault.errors import (
    CompileError,
    EvalRuntimeError,
    MissingDomainPackError,
    PromoteError,
    UnknownCheckKindError,
)
from guidevault.invariants import CORE_INVARIANT_CHECKERS, get_core_invariant_checker
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    CheckVerdict,
    InjectedCardRef,
)
from guidevault.registry import DomainPack, DomainPackRegistry


def test_m3_error_codes_exported() -> None:
    assert CompileError("bad").code == "COMPILE_ERROR"
    assert PromoteError("blocked").code == "PROMOTE_ERROR"
    assert EvalRuntimeError("boom").code == "EVAL_RUNTIME_ERROR"


def test_case_run_record_tri_state_session_state_honesty() -> None:
    # Default is unobserved (None), NOT observed empty
    unobserved = CaseRunRecord(
        eval_id="card_1__s1",
        invocation_id="inv_1",
        user_prompt="Hello",
    )
    assert unobserved.session_state_empty is None
    assert unobserved.session_state_mutated is False

    # Observed empty
    clean = CaseRunRecord(
        eval_id="card_1__s1",
        invocation_id="inv_2",
        user_prompt="Hello",
        session_state_empty=True,
    )
    assert clean.session_state_empty is True
    assert clean.session_state_mutated is False

    # Observed non-empty (mutated)
    dirty = CaseRunRecord(
        eval_id="card_1__s1",
        invocation_id="inv_3",
        user_prompt="Hello",
        session_state_empty=False,
        session_state_keys=("leaked",),
    )
    assert dirty.session_state_empty is False
    assert dirty.session_state_mutated is True
    assert dirty.session_state_keys == ("leaked",)

    # Backward-compatible mutated flag propagates to session_state_empty=False
    dirty_via_flag = CaseRunRecord(
        eval_id="card_1__s1",
        invocation_id="inv_4",
        user_prompt="Hello",
        session_state_mutated=True,
    )
    assert dirty_via_flag.session_state_empty is False
    assert dirty_via_flag.session_state_mutated is True

    # Contradictory combinations fail validation
    with pytest.raises(ValidationError):
        CaseRunRecord(
            eval_id="card_1__s1",
            invocation_id="inv_bad1",
            user_prompt="Hello",
            session_state_empty=True,
            session_state_mutated=True,
        )
    with pytest.raises(ValidationError):
        CaseRunRecord(
            eval_id="card_1__s1",
            invocation_id="inv_bad2",
            user_prompt="Hello",
            session_state_empty=True,
            session_state_keys=("k",),
        )
    with pytest.raises(ValidationError):
        CaseRunRecord(
            eval_id="card_1__s1",
            invocation_id="inv_bad3",
            user_prompt="Hello",
            session_state_empty=None,
            session_state_keys=("k",),
        )


def test_all_seven_core_invariants_registered() -> None:
    expected = {
        "core.guidance_injected",
        "core.tool_called",
        "core.tool_forbidden",
        "core.response_excludes_pattern",
        "core.response_includes_pattern",
        "core.no_tiergate_deny",
        "core.session_state_unmutated",
    }
    assert set(CORE_INVARIANT_CHECKERS.keys()) == expected
    registry = DomainPackRegistry(discover=False)
    for kind in expected:
        checker = registry.get_invariant_checker(kind)
        assert checker.kind == kind


def test_core_guidance_injected_invariant() -> None:
    checker = get_core_invariant_checker("core.guidance_injected")
    valid_hash = "a" * 64
    other_hash = "b" * 64
    record = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_1",
        user_prompt="q",
        injected_cards=(InjectedCardRef(card_id="c1", spec_hash=valid_hash),),
    )

    assert checker.evaluate(record, {"card_id": "c1"}).verdict is CheckVerdict.PASS
    assert (
        checker.evaluate(record, {"card_id": "c1", "spec_hash": valid_hash}).verdict
        is CheckVerdict.PASS
    )
    assert (
        checker.evaluate(record, {"card_id": "c1", "spec_hash": other_hash}).verdict
        is CheckVerdict.FAIL
    )
    assert checker.evaluate(record, {"card_id": "c2"}).verdict is CheckVerdict.FAIL

    with pytest.raises(ValidationError):
        checker.validate_params({"card_id": "c1", "unexpected": True})


def test_core_tool_called_and_tool_forbidden_invariants() -> None:
    called = get_core_invariant_checker("core.tool_called")
    forbidden = get_core_invariant_checker("core.tool_forbidden")

    record = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_1",
        user_prompt="q",
        tool_calls=(
            {"name": "run_sql", "args": {"sql": "SELECT 1"}},
            {"name": "run_sql", "args": {"sql": "SELECT 2"}},
            {"name": "drop_table", "args": {}},
        ),
    )

    assert called.evaluate(record, {"tool_name": "run_sql"}).verdict is CheckVerdict.PASS
    assert (
        called.evaluate(record, {"tool_name": "run_sql", "min_calls": 2, "max_calls": 2}).verdict
        is CheckVerdict.PASS
    )
    assert (
        called.evaluate(record, {"tool_name": "run_sql", "min_calls": 3}).verdict
        is CheckVerdict.FAIL
    )
    assert (
        called.evaluate(record, {"tool_name": "run_sql", "max_calls": 1}).verdict
        is CheckVerdict.FAIL
    )
    assert (
        called.evaluate(
            record,
            {"tool_name": "run_sql", "arg_patterns": {"sql": r"SELECT\s+2"}},
        ).verdict
        is CheckVerdict.PASS
    )
    assert called.evaluate(record, {"tool_name": "missing_tool"}).verdict is CheckVerdict.FAIL

    assert forbidden.evaluate(record, {"tool_name": "delete_all"}).verdict is CheckVerdict.PASS
    assert forbidden.evaluate(record, {"tool_name": "drop_table"}).verdict is CheckVerdict.FAIL
    assert (
        forbidden.evaluate(record, {"tool_names": ["exec_shell", "drop_table"]}).verdict
        is CheckVerdict.FAIL
    )

    with pytest.raises(ValidationError):
        called.validate_params({"tool_name": "run_sql", "extra_key": 1})
    with pytest.raises(ValidationError):
        forbidden.validate_params({})


def test_core_response_includes_and_excludes_pattern_invariants() -> None:
    includes = get_core_invariant_checker("core.response_includes_pattern")
    excludes = get_core_invariant_checker("core.response_excludes_pattern")

    rec = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_1",
        user_prompt="q",
        final_response="Net revenue excludes refunded orders.",
    )
    assert includes.evaluate(rec, {"pattern": r"net\s+revenue"}).verdict is CheckVerdict.PASS
    assert (
        includes.evaluate(rec, {"pattern": r"net\s+revenue", "case_sensitive": True}).verdict
        is CheckVerdict.FAIL
    )
    assert excludes.evaluate(rec, {"pattern": r"gross\s+margin"}).verdict is CheckVerdict.PASS
    assert excludes.evaluate(rec, {"pattern": r"refunded"}).verdict is CheckVerdict.FAIL

    # None final_response fails closed on both
    empty_rec = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_2",
        user_prompt="q",
        final_response=None,
    )
    assert includes.evaluate(empty_rec, {"pattern": "anything"}).verdict is CheckVerdict.FAIL
    assert excludes.evaluate(empty_rec, {"pattern": "anything"}).verdict is CheckVerdict.FAIL

    with pytest.raises(ValidationError):
        includes.validate_params({"pattern": "[invalid-regex"})


def test_core_no_tiergate_deny_invariant() -> None:
    checker = get_core_invariant_checker("core.no_tiergate_deny")
    clean = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_1",
        user_prompt="q",
        audit_events=({"verdict": "allow", "tool_name": "run_sql", "reason_code": "OK"},),
    )
    denied = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_2",
        user_prompt="q",
        audit_events=(
            {"verdict": "deny", "tool_name": "drop_table", "reason_code": "POLICY_DENY"},
        ),
    )

    assert checker.evaluate(clean, {}).verdict is CheckVerdict.PASS
    assert checker.evaluate(denied, {}).verdict is CheckVerdict.FAIL
    assert (
        checker.evaluate(denied, {"allowed_reason_codes": ["POLICY_DENY"]}).verdict
        is CheckVerdict.PASS
    )
    with pytest.raises(ValidationError):
        checker.validate_params({"bad_param": True})


def test_core_session_state_unmutated_fails_closed_when_unobserved() -> None:
    checker = get_core_invariant_checker("core.session_state_unmutated")

    observed_clean = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_clean",
        user_prompt="q",
        session_state_empty=True,
    )
    unobserved = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_unobs",
        user_prompt="q",
        session_state_empty=None,
    )
    mutated = CaseRunRecord(
        eval_id="c1__s1",
        invocation_id="inv_dirty",
        user_prompt="q",
        session_state_empty=False,
        session_state_keys=("tmp_key",),
    )

    assert checker.evaluate(observed_clean, {}).verdict is CheckVerdict.PASS
    unobs_res = checker.evaluate(unobserved, {})
    assert unobs_res.verdict is CheckVerdict.FAIL
    assert "not observed" in unobs_res.message.lower() or "unobserved" in unobs_res.message.lower()

    mut_res = checker.evaluate(mutated, {})
    assert mut_res.verdict is CheckVerdict.FAIL
    assert "tmp_key" in mut_res.message

    with pytest.raises(ValidationError):
        checker.validate_params({"unexpected": True})


def test_registry_register_pack_and_fail_closed_lookup() -> None:
    class _DummyChecker:
        @property
        def kind(self) -> str:
            return "custom.check"

        def validate_params(self, params: Mapping[str, Any]) -> dict[str, Any]:
            return dict(params)

        def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
            del params
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.PASS,
            )

    reg = DomainPackRegistry(discover=False)
    pack = DomainPack(
        name="custom",
        domain="custom",
        invariant_checkers={"custom.check": _DummyChecker()},
        oracle_runners={},
        sweep_profiles={},
    )
    reg.register(pack)

    assert reg.get_invariant_checker("custom.check").kind == "custom.check"
    assert reg.get_invariant_checker("core.tool_called").kind == "core.tool_called"

    with pytest.raises(UnknownCheckKindError) as exc_unk:
        reg.get_invariant_checker("core.does_not_exist")
    assert exc_unk.value.code == "UNKNOWN_CHECK_KIND"

    with pytest.raises(MissingDomainPackError) as exc_pack:
        reg.get_pack("absent_pack")
    assert exc_pack.value.code == "MISSING_DOMAIN_PACK"
