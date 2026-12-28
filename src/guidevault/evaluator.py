"""Shared CheckEvaluator with --traces JSONL replay and lazy core ADK Runner --app driver."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from pydantic import ValidationError

from guidevault.compiler import (
    atomic_write_text,
    list_compiled_card_ids,
    load_checks_spec,
    serialize_canonical_json,
    verify_checks_spec_freshness,
)
from guidevault.errors import (
    EvalRuntimeError,
    GuidevaultError,
    PathFenceViolationError,
)
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    ChecksSpec,
    CheckVerdict,
    EvalExitCode,
    EvalReport,
    InvocationTrace,
    validate_safe_identifier,
)
from guidevault.registry import DomainPackRegistry
from guidevault.review_note import validate_review_note_relpath_on_disk
from guidevault.vault import ensure_within_vault


def _split_physical_jsonl(raw_text: str) -> list[str]:
    if raw_text == "":
        return []
    if raw_text.endswith("\r\n"):
        trimmed = raw_text[:-2]
    elif raw_text.endswith("\n"):
        trimmed = raw_text[:-1]
    else:
        trimmed = raw_text
    return [line[:-1] if line.endswith("\r") else line for line in trimmed.split("\n")]


def parse_pack_options(raw_options: Sequence[str]) -> dict[str, str]:
    """Parse repeatable CLI --pack-option key=value arguments (fail closed)."""
    options: dict[str, str] = {}
    for item in raw_options:
        if "=" not in item:
            raise EvalRuntimeError(f"Invalid --pack-option {item!r}: expected 'key=value' syntax.")
        key, value = item.split("=", maxsplit=1)
        clean_key = key.strip()
        if not clean_key:
            raise EvalRuntimeError(f"Invalid --pack-option {item!r}: option key must be non-empty.")
        options[clean_key] = value
    return options


def _trace_to_case_run_record(
    trace: InvocationTrace,
    *,
    eval_id: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> CaseRunRecord:
    tool_calls = tuple(call for ev in trace.events for call in ev.tool_calls)
    tool_responses = tuple(resp for ev in trace.events for resp in ev.tool_responses)
    final_response = trace.final_response
    if final_response is None:
        final_texts = [
            "\n".join(ev.text_parts)
            for ev in trace.events
            if ev.is_final_response and ev.text_parts
        ]
        final_response = final_texts[-1] if final_texts else None

    return CaseRunRecord(
        eval_id=eval_id or trace.invocation_id,
        invocation_id=trace.invocation_id,
        params=dict(params or {}),
        user_prompt=trace.user_prompt,
        injected_cards=trace.matched_cards,
        tool_calls=tool_calls,
        tool_responses=tool_responses,
        final_response=final_response,
        audit_events=trace.audit_events,
        session_state_empty=trace.session_state_empty,
        session_state_keys=trace.session_state_keys,
        session_state_mutated=trace.session_state_empty is False,
    )


def load_trace_records_jsonl(traces_path: Path | str) -> dict[str, CaseRunRecord]:
    """Load CaseRunRecord or InvocationTrace JSONL records keyed by eval_id (fail closed)."""
    path = Path(traces_path)
    if not path.is_file():
        raise EvalRuntimeError(f"Traces JSONL file does not exist: {path}")

    raw_text = path.read_text(encoding="utf-8")
    lines = _split_physical_jsonl(raw_text)
    if not lines:
        raise EvalRuntimeError(f"Traces JSONL file is empty: {path}")

    records: dict[str, CaseRunRecord] = {}
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            raise EvalRuntimeError(f"{path}:{lineno}: empty or whitespace-only JSONL line.")
        try:
            payload: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalRuntimeError(f"{path}:{lineno}: malformed JSONL record: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise EvalRuntimeError(f"{path}:{lineno}: trace record must be a JSON object.")

        typed = dict(cast(dict[Any, Any], payload))
        record: CaseRunRecord | None = None
        if "events" in typed or "matched_cards" in typed or "eval_id" not in typed:
            explicit_eval_id = typed.pop("eval_id", None)
            explicit_params = typed.pop("params", None)
            try:
                trace = InvocationTrace.model_validate(typed)
            except ValidationError as exc:
                raise EvalRuntimeError(
                    f"{path}:{lineno}: invalid InvocationTrace record: {exc}"
                ) from exc
            if explicit_eval_id is not None and not isinstance(explicit_eval_id, str):
                raise EvalRuntimeError(f"{path}:{lineno}: eval_id must be a string.")
            if explicit_params is not None and not isinstance(explicit_params, Mapping):
                raise EvalRuntimeError(f"{path}:{lineno}: params must be a mapping.")
            record = _trace_to_case_run_record(
                trace,
                eval_id=explicit_eval_id,
                params=cast(Mapping[str, Any] | None, explicit_params),
            )
        else:
            try:
                record = CaseRunRecord.model_validate(typed)
            except ValidationError as exc:
                raise EvalRuntimeError(
                    f"{path}:{lineno}: invalid CaseRunRecord schema: {exc}"
                ) from exc

        if record.eval_id in records:
            raise EvalRuntimeError(
                f"{path}:{lineno}: duplicate eval_id {record.eval_id!r} in traces JSONL."
            )
        records[record.eval_id] = record

    return records


def run_adk_app_eval(
    app_spec: str,
    checks_list: Sequence[ChecksSpec],
) -> dict[str, CaseRunRecord]:
    """Run all compiled cases against <pkg.mod:app> via core ADK Runner."""
    try:
        from guidevault.adapters.adk import run_adk_app_eval as _adapter_run_adk_app_eval
    except ImportError as exc:
        raise EvalRuntimeError(
            "The --app ADK evaluator driver requires optional extra 'adk' ('google-adk'). "
            "Install it with: pip install 'guidevault[adk]'"
        ) from exc
    return _adapter_run_adk_app_eval(app_spec, checks_list)


class CheckEvaluator:
    """Shared deterministic evaluator for Property Invariants and Dynamic Oracles."""

    def __init__(self, registry: DomainPackRegistry | None = None) -> None:
        self._registry = registry if registry is not None else DomainPackRegistry()

    @property
    def registry(self) -> DomainPackRegistry:
        return self._registry

    def prevalidate_checks(self, checks: ChecksSpec) -> None:
        """Fail closed on unknown kinds, missing packs, or invalid params before execution."""
        for inv in checks.property_invariants:
            checker = self._registry.resolve_invariant_checker(inv.kind, domain=checks.domain)
            try:
                checker.validate_params(inv.params)
            except ValidationError as exc:
                raise EvalRuntimeError(
                    f"Invalid params for invariant {inv.id!r} ({inv.kind}): {exc}"
                ) from exc

        if checks.dynamic_oracle is not None:
            runner = self._registry.resolve_oracle_runner(
                checks.dynamic_oracle.kind,
                domain=checks.domain,
            )
            try:
                runner.validate_spec(checks.dynamic_oracle.spec)
            except ValidationError as exc:
                raise EvalRuntimeError(
                    f"Invalid spec for Dynamic Oracle ({checks.dynamic_oracle.kind}): {exc}"
                ) from exc

    def evaluate_case(
        self,
        checks: ChecksSpec,
        record: CaseRunRecord,
        *,
        pack_options: Mapping[str, Any] | None = None,
    ) -> tuple[CheckResult, ...]:
        """Evaluate all Property Invariants and optional Dynamic Oracle on one CaseRunRecord."""
        results: list[CheckResult] = []
        for inv in checks.property_invariants:
            checker = self._registry.resolve_invariant_checker(inv.kind, domain=checks.domain)
            try:
                raw_res = checker.evaluate(record, inv.params)
                results.append(
                    raw_res.model_copy(
                        update={
                            "card_id": checks.card_id,
                            "eval_id": record.eval_id,
                            "check_id": inv.id,
                            "kind": inv.kind,
                        }
                    )
                )
            except GuidevaultError:
                raise
            except Exception as exc:
                results.append(
                    CheckResult(
                        card_id=checks.card_id,
                        eval_id=record.eval_id,
                        check_id=inv.id,
                        kind=inv.kind,
                        verdict=CheckVerdict.ERROR,
                        message=f"Invariant checker raised unexpected error: {exc}",
                    )
                )

        if checks.dynamic_oracle is not None:
            oracle = checks.dynamic_oracle
            runner = self._registry.resolve_oracle_runner(oracle.kind, domain=checks.domain)
            try:
                raw_oracle = runner.evaluate(
                    record,
                    oracle.spec,
                    comparison=oracle.comparison,
                    tolerance=oracle.tolerance,
                    pack_options=pack_options,
                )
                results.append(
                    raw_oracle.model_copy(
                        update={
                            "card_id": checks.card_id,
                            "eval_id": record.eval_id,
                            "check_id": "dynamic_oracle",
                            "kind": oracle.kind,
                        }
                    )
                )
            except GuidevaultError:
                raise
            except Exception as exc:
                results.append(
                    CheckResult(
                        card_id=checks.card_id,
                        eval_id=record.eval_id,
                        check_id="dynamic_oracle",
                        kind=oracle.kind,
                        verdict=CheckVerdict.ERROR,
                        message=f"Dynamic Oracle runner raised unexpected error: {exc}",
                    )
                )

        return tuple(results)

    def evaluate_cases(
        self,
        checks: ChecksSpec,
        records_by_eval_id: Mapping[str, CaseRunRecord],
        *,
        pack_options: Mapping[str, Any] | None = None,
    ) -> tuple[CheckResult, ...]:
        """Evaluate all compiled slice cases for a ChecksSpec (fail closed)."""
        all_results: list[CheckResult] = []
        for case in checks.cases:
            record = records_by_eval_id.get(case.eval_id)
            if record is None:
                raise EvalRuntimeError(
                    f"Missing execution record for compiled eval_id {case.eval_id!r}."
                )
            if record.params:
                _validate_replay_params_match(
                    eval_id=case.eval_id,
                    expected=case.params,
                    observed=record.params,
                )
            canonical_record = record.model_copy(update={"params": dict(case.params)})
            all_results.extend(
                self.evaluate_case(checks, canonical_record, pack_options=pack_options)
            )
        return tuple(all_results)


def _strict_param_values_equal(expected: Any, observed: Any) -> bool:
    if isinstance(expected, bool) or isinstance(observed, bool):
        return type(expected) is type(observed) and expected is observed
    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        exp_map = cast(Mapping[Any, Any], expected)
        obs_map = cast(Mapping[Any, Any], observed)
        if set(exp_map.keys()) != set(obs_map.keys()):
            return False
        return all(_strict_param_values_equal(exp_map[k], obs_map[k]) for k in exp_map)
    if isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        exp_seq = cast(Sequence[Any], expected)
        obs_seq = cast(Sequence[Any], observed)
        if len(exp_seq) != len(obs_seq):
            return False
        return all(
            _strict_param_values_equal(e_item, o_item)
            for e_item, o_item in zip(exp_seq, obs_seq, strict=True)
        )
    if isinstance(expected, (Mapping, list, tuple)) or isinstance(observed, (Mapping, list, tuple)):
        return False
    return bool(expected == observed)


def _validate_replay_params_match(
    *,
    eval_id: str,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> None:
    expected_keys = set(expected.keys())
    observed_keys = set(observed.keys())
    if observed_keys != expected_keys:
        missing = sorted(expected_keys - observed_keys)
        extra = sorted(observed_keys - expected_keys)
        raise EvalRuntimeError(
            f"Replay params mismatch for eval_id {eval_id!r}: "
            f"missing keys {missing}, unexpected keys {extra}."
        )
    for key in sorted(expected_keys):
        if not _strict_param_values_equal(expected[key], observed[key]):
            raise EvalRuntimeError(
                f"Replay param {key!r} for eval_id {eval_id!r} conflicts with compiled slice: "
                f"expected {expected[key]!r}, got {observed[key]!r}."
            )


_PROTECTED_OUTPUT_TOP_DIRS: frozenset[str] = frozenset(
    {"guidance", "inbox", "retros", "evalsets", "world"}
)
_PROTECTED_STATE_FILES: frozenset[str] = frozenset(
    {"approvals.jsonl", "traces.jsonl", "audit_events.jsonl"}
)


def _check_output_not_protected(rel_posix: str) -> None:
    posix = PurePosixPath(rel_posix)
    parts = posix.parts
    lower_parts = tuple(p.lower() for p in parts)
    if not lower_parts or rel_posix == ".":
        raise PathFenceViolationError(
            "Path fence violation: --output cannot target the vault root directory."
        )
    if lower_parts[0] in _PROTECTED_OUTPUT_TOP_DIRS:
        raise PathFenceViolationError(
            f"Path fence violation: --output {rel_posix!r} overlaps protected vault folder "
            f"{parts[0]!r}."
        )
    if rel_posix.lower() == "vault-rules.md":
        raise PathFenceViolationError(
            "Path fence violation: --output cannot overwrite VAULT-RULES.md."
        )
    if lower_parts[0] == "state":
        if len(lower_parts) == 1:
            raise PathFenceViolationError(
                "Path fence violation: --output cannot target the 'state' directory."
            )
        if len(lower_parts) == 2 and lower_parts[1] in _PROTECTED_STATE_FILES:
            raise PathFenceViolationError(
                f"Path fence violation: --output {rel_posix!r} overlaps protected vault state file."
            )
        if lower_parts[1] == "traces":
            raise PathFenceViolationError(
                f"Path fence violation: --output {rel_posix!r} overlaps protected state/traces/."
            )


def _resolve_fenced_output_path(
    vault_root: Path,
    *,
    output_path: Path | str | None,
    run_id: str | None,
) -> Path | None:
    root_resolved = vault_root.resolve()
    if output_path is not None:
        raw = Path(output_path)
        candidate = raw if raw.is_absolute() else (root_resolved / raw)
        try:
            resolved = ensure_within_vault(root_resolved, candidate)
        except GuidevaultError as exc:
            raise PathFenceViolationError(exc.message) from exc
        rel = resolved.relative_to(root_resolved).as_posix()
        _check_output_not_protected(rel)
        validated = validate_review_note_relpath_on_disk(
            root_resolved,
            rel,
            field_name="output",
            require_traces_html=False,
        )
        if validated.exists() and validated.is_dir():
            raise PathFenceViolationError(
                f"Path fence violation: --output {rel!r} points to an existing directory."
            )
        return validated

    if run_id is not None:
        try:
            safe_run_id = validate_safe_identifier(run_id, "run_id")
        except ValueError as exc:
            raise PathFenceViolationError(f"Path fence violation: {exc}") from exc
        rel = PurePosixPath("state", "reports", f"{safe_run_id}.json").as_posix()
        return validate_review_note_relpath_on_disk(
            root_resolved,
            rel,
            field_name="report",
            require_traces_html=False,
        )
    return None


def compute_exit_code(results: Sequence[CheckResult]) -> EvalExitCode:
    """Compute canonical exit code: 0 (all PASS), 1 (>=1 FAIL & 0 ERROR), 2 (ERROR or empty)."""
    if not results:
        return EvalExitCode.ERROR
    if any(r.verdict is CheckVerdict.ERROR for r in results):
        return EvalExitCode.ERROR
    if any(r.verdict is CheckVerdict.FAIL for r in results):
        return EvalExitCode.FAIL
    return EvalExitCode.PASS


def evaluate_vault_checks(
    vault_root: Path | str,
    *,
    card_ids: Sequence[str] | None = None,
    traces_path: Path | str | None = None,
    app_spec: str | None = None,
    pack_options: Mapping[str, Any] | None = None,
    registry: DomainPackRegistry | None = None,
    output_path: Path | str | None = None,
    run_id: str | None = None,
) -> EvalReport:
    """Evaluate compiled evalsets/ checks via --traces replay or --app core ADK Runner."""
    if (traces_path is None) == (app_spec is None):
        raise EvalRuntimeError("Specify exactly one driver: either --traces or --app.")

    root_resolved = Path(vault_root).resolve()
    if not root_resolved.is_dir():
        raise EvalRuntimeError(f"Vault root directory does not exist: {root_resolved}")

    # Validate output path fence upfront before running any cases
    resolved_report_path = _resolve_fenced_output_path(
        root_resolved,
        output_path=output_path,
        run_id=run_id,
    )

    target_ids = tuple(card_ids) if card_ids else list_compiled_card_ids(root_resolved)
    if not target_ids:
        raise EvalRuntimeError("No compiled evalsets/*.checks.json files found to evaluate.")

    evaluator = CheckEvaluator(registry=registry)
    checks_list: list[ChecksSpec] = []
    for cid in target_ids:
        checks = load_checks_spec(root_resolved, cid)
        # Fail closed on STALE_EVAL_SPEC BEFORE running any driver!
        verify_checks_spec_freshness(root_resolved, checks)
        evaluator.prevalidate_checks(checks)
        checks_list.append(checks)

    driver: Literal["traces", "app"]
    if traces_path is not None:
        driver = "traces"
        records_by_eval_id = load_trace_records_jsonl(traces_path)
    else:
        driver = "app"
        assert app_spec is not None  # noqa: S101
        records_by_eval_id = run_adk_app_eval(app_spec, checks_list)

    all_results: list[CheckResult] = []
    for checks in checks_list:
        all_results.extend(
            evaluator.evaluate_cases(checks, records_by_eval_id, pack_options=pack_options)
        )

    ordered_results = tuple(sorted(all_results, key=lambda r: (r.card_id, r.eval_id, r.check_id)))
    passed = sum(1 for r in ordered_results if r.verdict is CheckVerdict.PASS)
    failed = sum(1 for r in ordered_results if r.verdict is CheckVerdict.FAIL)
    errored = sum(1 for r in ordered_results if r.verdict is CheckVerdict.ERROR)
    exit_code = compute_exit_code(ordered_results)

    effective_run_id = (
        validate_safe_identifier(run_id, "run_id")
        if run_id is not None
        else f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    report = EvalReport(
        schema_version="1.0",
        run_id=effective_run_id,
        card_ids=tuple(c.card_id for c in checks_list),
        driver=driver,
        exit_code=exit_code,
        passed=passed,
        failed=failed,
        errored=errored,
        results=ordered_results,
    )

    if resolved_report_path is not None:
        atomic_write_text(
            resolved_report_path,
            serialize_canonical_json(report.model_dump(mode="json")),
        )

    return report


__all__ = [
    "CheckEvaluator",
    "compute_exit_code",
    "evaluate_vault_checks",
    "load_trace_records_jsonl",
    "parse_pack_options",
    "run_adk_app_eval",
]
