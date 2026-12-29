"""Shared CheckEvaluator with --traces JSONL, --target callable, and lazy ADK --app drivers."""

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import importlib
import inspect
import json
import types
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin

from pydantic import BaseModel, ValidationError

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
    TamperOrUnapprovedError,
)
from guidevault.models import (
    CaseRunRecord,
    CheckResult,
    ChecksSpec,
    CheckVerdict,
    CompiledEvalCaseSpec,
    EvalExitCode,
    EvalReport,
    InvocationTrace,
    validate_safe_identifier,
)
from guidevault.registry import DomainPackRegistry
from guidevault.review_note import validate_review_note_relpath_on_disk
from guidevault.runtime import GuidanceRuntime
from guidevault.trace import sanitize_trace_text
from guidevault.vault import ensure_within_vault, load_verified_active_cards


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


def _format_safe_validation_error(
    exc: ValidationError,
    *,
    extra_denylist: Sequence[str] = (),
) -> str:
    """Format ValidationError using strictly sanitized field paths and safe error categories."""
    parts: list[str] = []
    for err in exc.errors(include_url=False, include_context=False, include_input=False):
        loc_items = [
            sanitize_trace_text(str(seg), extra_denylist=extra_denylist)
            for seg in err.get("loc", ())
        ]
        loc_str = ".".join(loc_items) if loc_items else "<root>"
        err_type = sanitize_trace_text(
            str(err.get("type", "validation_error")),
            extra_denylist=extra_denylist,
        )
        parts.append(f"{loc_str} ({err_type})")
    if not parts:
        return "validation_error"
    return "; ".join(parts)


def _safe_exception_message(
    exc: BaseException,
    *,
    extra_denylist: Sequence[str] = (),
) -> str:
    """Format an exception message safely without leaking ValidationError inputs or crashing."""
    if isinstance(exc, ValidationError):
        return _format_safe_validation_error(exc, extra_denylist=extra_denylist)
    try:
        raw_msg = str(exc)
    except Exception:
        raw_msg = f"{type(exc).__name__}: <unprintable exception>"
    return sanitize_trace_text(raw_msg, extra_denylist=extra_denylist)


_PYDANTIC_INTERNAL_ATTRS: frozenset[str] = frozenset(
    {
        "__pydantic_extra__",
        "__pydantic_fields_set__",
        "__pydantic_private__",
    }
)


def _unwrap_optional_and_annotated(annotation: Any) -> Any:
    """Unwrap Annotated[...] and Optional[...] / T | None wrappers."""
    current = annotation
    while True:
        origin = get_origin(current)
        if origin is Annotated:
            args = get_args(current)
            if args:
                current = args[0]
                continue
        if origin in (Union, types.UnionType):
            non_none = [arg for arg in get_args(current) if arg is not type(None)]
            if len(non_none) == 1:
                current = non_none[0]
                continue
        return current


def _single_model_annotation(annotation: Any) -> type[BaseModel] | None:
    """Return BaseModel subclass when annotation denotes a single (or optional) BaseModel."""
    unwrapped = _unwrap_optional_and_annotated(annotation)
    if isinstance(unwrapped, type) and issubclass(unwrapped, BaseModel):
        return unwrapped
    return None


def _sequence_model_annotation(annotation: Any) -> type[BaseModel] | None:
    """Return BaseModel element subclass for tuple[M, ...], list[M], or Sequence[M] fields."""
    unwrapped = _unwrap_optional_and_annotated(annotation)
    origin = get_origin(unwrapped)
    if origin not in (tuple, list, Sequence):
        return None
    args = get_args(unwrapped)
    if not args:
        return None
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return _single_model_annotation(args[0])
        elem_models = [_single_model_annotation(arg) for arg in args]
        first = elem_models[0]
        if first is not None and all(m is first for m in elem_models):
            return first
        return None
    if len(args) == 1:
        return _single_model_annotation(args[0])
    return None


def _is_sequence_annotation(annotation: Any) -> bool:
    """Return True when annotation denotes a tuple, list, or Sequence field."""
    unwrapped = _unwrap_optional_and_annotated(annotation)
    return unwrapped in (tuple, list, Sequence) or get_origin(unwrapped) in (
        tuple,
        list,
        Sequence,
    )


def _try_iter(val: Any) -> Iterator[Any] | None:
    """Return iter(val) (including legacy __getitem__ sequences) or None if not iterable."""
    try:
        return iter(val)
    except TypeError:
        return None


def _extract_model_raw_mapping(val: BaseModel) -> dict[str, Any]:
    """Extract declared fields, non-internal vars(val) entries, and __pydantic_extra__."""
    raw: dict[str, Any] = {}
    for field_name in type(val).model_fields:
        raw[field_name] = getattr(val, field_name)
    for raw_key, raw_val in vars(val).items():
        if raw_key in _PYDANTIC_INTERNAL_ATTRS:
            continue
        if raw_key not in raw:
            raw[raw_key] = raw_val
    extras = getattr(val, "__pydantic_extra__", None)
    if isinstance(extras, Mapping):
        for extra_k, extra_v in cast(Mapping[Any, Any], extras).items():
            raw[str(extra_k)] = extra_v
    return raw


def _detach_for_model(value: Any, model_cls: type[BaseModel]) -> Any:
    """Detach a BaseModel or Mapping using model_cls annotations so nested models revalidate."""
    raw_items: list[tuple[Any, Any]]
    if isinstance(value, BaseModel):
        raw_items = list(_extract_model_raw_mapping(value).items())
    elif isinstance(value, Mapping):
        raw_items = list(cast(Mapping[Any, Any], value).items())
    else:
        return _detach_value(value)

    model_fields = model_cls.model_fields
    detached: dict[Any, Any] = {}
    for raw_key, field_val in raw_items:
        key = copy.deepcopy(raw_key)
        field_info = model_fields.get(raw_key) if isinstance(raw_key, str) else None
        if field_info is not None and field_info.annotation is not None:
            seq_model = _sequence_model_annotation(field_info.annotation)
            if seq_model is not None and not isinstance(
                field_val,
                (str, bytes, bytearray, memoryview, Mapping, BaseModel),
            ):
                iterator = _try_iter(field_val)
                if iterator is not None:
                    detached[key] = tuple(_detach_for_model(elem, seq_model) for elem in iterator)
                    continue
            if _is_sequence_annotation(field_info.annotation) and not isinstance(
                field_val,
                (str, bytes, bytearray, memoryview, Mapping, BaseModel, set, frozenset),
            ):
                iterator = _try_iter(field_val)
                if iterator is not None:
                    detached[key] = tuple(_detach_value(elem) for elem in iterator)
                    continue
            single_model = _single_model_annotation(field_info.annotation)
            if single_model is not None and field_val is not None:
                detached[key] = _detach_for_model(field_val, single_model)
                continue
        detached[key] = _detach_value(field_val)
    return detached


def _detach_value(val: Any) -> Any:
    """Recursively detach Pydantic models and containers while preserving container types."""
    if isinstance(val, BaseModel):
        return {k: _detach_value(v) for k, v in _extract_model_raw_mapping(val).items()}
    if isinstance(val, Mapping):
        return {copy.deepcopy(k): _detach_value(v) for k, v in cast(Mapping[Any, Any], val).items()}
    if isinstance(val, tuple):
        return tuple(_detach_value(item) for item in cast(tuple[Any, ...], val))
    if isinstance(val, list):
        return [_detach_value(item) for item in cast(list[Any], val)]
    if isinstance(val, set):
        typed_set = cast(set[Any], val)
        try:
            return {_detach_value(item) for item in typed_set}
        except TypeError:
            raise EvalRuntimeError(
                "Target return contains an unordered collection with non-hashable "
                "detached elements."
            ) from None
    if isinstance(val, frozenset):
        typed_fset = cast(frozenset[Any], val)
        try:
            return frozenset(_detach_value(item) for item in typed_fset)
        except TypeError:
            raise EvalRuntimeError(
                "Target return contains an unordered collection with non-hashable "
                "detached elements."
            ) from None
    return copy.deepcopy(val)


def _validate_unique_sweep_eval_ids(checks_list: Sequence[ChecksSpec]) -> None:
    """Fail closed if any two compiled cases across checks_list collide on the same eval_id."""
    seen: dict[str, str] = {}
    for checks in checks_list:
        for case in checks.cases:
            prior_card = seen.get(case.eval_id)
            if prior_card is not None:
                raise EvalRuntimeError(
                    f"Colliding compiled eval_id {case.eval_id!r} shared by cards "
                    f"{prior_card!r} and {checks.card_id!r}; refusing ambiguous evaluation."
                )
            seen[case.eval_id] = checks.card_id


def _load_target_callable(
    target_spec: str,
    *,
    extra_denylist: Sequence[str] = (),
) -> Callable[..., Any]:
    """Resolve '<pkg.mod:attr>' to a Python callable or fail closed with EvalRuntimeError."""
    if ":" not in target_spec:
        raise EvalRuntimeError("Invalid --target specifier: expected '<module.path>:<callable>'.")
    mod_name, attr_path = target_spec.split(":", maxsplit=1)
    mod_name = mod_name.strip()
    attr_path = attr_path.strip()
    if not mod_name or not attr_path:
        raise EvalRuntimeError(
            "Invalid --target specifier: module and attribute must be non-empty."
        )

    attr_parts = attr_path.split(".")
    if any(not part for part in attr_parts):
        raise EvalRuntimeError("Invalid --target specifier: empty attribute segment.")

    redacted_spec = sanitize_trace_text(target_spec, extra_denylist=extra_denylist)
    try:
        obj: Any = importlib.import_module(mod_name)
        for part in attr_parts:
            obj = getattr(obj, part)
    except (TamperOrUnapprovedError, asyncio.CancelledError, KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        safe_exc = _safe_exception_message(exc, extra_denylist=extra_denylist)
        raise EvalRuntimeError(
            f"Unable to load target callable {redacted_spec!r}: {safe_exc}"
        ) from None

    if not callable(obj):
        safe_type_name = sanitize_trace_text(type(obj).__name__, extra_denylist=extra_denylist)
        raise EvalRuntimeError(
            f"--target {redacted_spec!r} resolved to non-callable object of type "
            f"{safe_type_name!r}."
        )
    return cast(Callable[..., Any], obj)


async def _invoke_target_async(
    target_fn: Callable[..., Any],
    case_copy: CompiledEvalCaseSpec,
    runtime: GuidanceRuntime,
) -> Any:
    """Invoke target callable and await result uniformly, rejecting foreign-loop futures."""
    raw: Any = target_fn(case_copy, runtime)
    if isinstance(raw, asyncio.Future):
        fut = cast(asyncio.Future[Any], raw)
        if fut.get_loop() is not asyncio.get_running_loop():
            raise RuntimeError("Target returned a future from another event loop")
        return await fut
    if inspect.isawaitable(raw):
        return await raw
    return raw


def _validate_target_case_result(
    *,
    case: CompiledEvalCaseSpec,
    raw_result: Any,
    extra_denylist: Sequence[str] = (),
) -> CaseRunRecord:
    """Detach, revalidate target return value, and project canonical deep-copied case.params."""
    detached_payload: dict[str, Any]
    if isinstance(raw_result, (CaseRunRecord, Mapping)):
        detached_payload = cast(dict[str, Any], _detach_for_model(raw_result, CaseRunRecord))
    else:
        raise TypeError(
            f"Target returned unsupported type {type(raw_result).__name__!r}; "
            "expected CaseRunRecord or Mapping."
        )

    try:
        record = CaseRunRecord.model_validate(detached_payload)
    except ValidationError as exc:
        safe_details = _format_safe_validation_error(exc, extra_denylist=extra_denylist)
        raise ValueError(f"Target returned invalid CaseRunRecord: {safe_details}") from None

    if record.eval_id != case.eval_id:
        safe_eval_id = sanitize_trace_text(record.eval_id, extra_denylist=extra_denylist)
        raise ValueError(
            f"Target returned mismatched eval_id {safe_eval_id!r}, expected {case.eval_id!r}."
        )

    if record.params:
        _validate_replay_params_match(
            eval_id=case.eval_id,
            expected=case.params,
            observed=record.params,
        )

    return record.model_copy(deep=True, update={"params": copy.deepcopy(case.params)})


def _execute_coro_sync_or_worker(
    coro: Coroutine[Any, Any, Any],
    pool: concurrent.futures.ThreadPoolExecutor | None,
) -> Any:
    if pool is None:
        return asyncio.run(coro)
    return pool.submit(asyncio.run, coro).result()


def run_target_eval(
    vault_root: Path | str,
    target_spec: str,
    checks_list: Sequence[ChecksSpec],
    *,
    runtime: GuidanceRuntime | None = None,
) -> tuple[dict[str, CaseRunRecord], tuple[CheckResult, ...]]:
    """Run all compiled cases against <pkg.mod:fn> with fail-closed pre-import SHA-256 gating."""
    root_resolved = Path(vault_root).resolve()
    if not root_resolved.is_dir():
        raise EvalRuntimeError(f"Vault root directory does not exist: {root_resolved}")

    if runtime is not None and runtime.vault_root.resolve() != root_resolved:
        raise EvalRuntimeError(
            "Provided runtime.vault_root does not match target vault_root "
            f"({runtime.vault_root.resolve()} != {root_resolved})."
        )

    # Mandatory fail-closed SHA-256 verification BEFORE importing or calling target_spec.
    load_verified_active_cards(root_resolved)

    # Reject cross-card eval_id collisions BEFORE importing or calling target_spec.
    _validate_unique_sweep_eval_ids(checks_list)

    active_runtime = runtime if runtime is not None else GuidanceRuntime(vault_root=root_resolved)
    target_fn = _load_target_callable(
        target_spec,
        extra_denylist=active_runtime.extra_denylist,
    )

    records: dict[str, CaseRunRecord] = {}
    error_results: list[CheckResult] = []

    has_running_loop = False
    try:
        asyncio.get_running_loop()
        has_running_loop = True
    except RuntimeError:
        has_running_loop = False

    pool: concurrent.futures.ThreadPoolExecutor | None = (
        concurrent.futures.ThreadPoolExecutor(max_workers=1) if has_running_loop else None
    )
    try:
        for checks in checks_list:
            for case in checks.cases:
                case_copy = case.model_copy(
                    deep=True,
                    update={"params": copy.deepcopy(case.params)},
                )
                try:
                    raw_result = _execute_coro_sync_or_worker(
                        _invoke_target_async(target_fn, case_copy, active_runtime),
                        pool,
                    )
                    canonical_record = _validate_target_case_result(
                        case=case,
                        raw_result=raw_result,
                        extra_denylist=active_runtime.extra_denylist,
                    )
                except (
                    TamperOrUnapprovedError,
                    asyncio.CancelledError,
                    KeyboardInterrupt,
                    SystemExit,
                ):
                    raise
                except Exception as exc:
                    safe_detail = _safe_exception_message(
                        exc,
                        extra_denylist=active_runtime.extra_denylist,
                    )
                    safe_msg = sanitize_trace_text(
                        f"Target execution failed for {case.eval_id!r}: {safe_detail}",
                        extra_denylist=active_runtime.extra_denylist,
                    )
                    error_results.append(
                        CheckResult(
                            card_id=checks.card_id,
                            eval_id=case.eval_id,
                            check_id="target_execution",
                            kind="core.target_execution",
                            verdict=CheckVerdict.ERROR,
                            message=safe_msg,
                        )
                    )
                    continue
                records[case.eval_id] = canonical_record
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return records, tuple(error_results)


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
            canonical_record = record.model_copy(update={"params": copy.deepcopy(case.params)})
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


def _validate_raw_run_id(run_id: str) -> str:
    """Enforce exact raw-input equality for run_id and raise PathFenceViolationError."""
    if not isinstance(run_id, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise PathFenceViolationError("Path fence violation: run_id must be a string.")
    try:
        validated = validate_safe_identifier(run_id, "run_id")
    except ValueError as exc:
        raise PathFenceViolationError(f"Path fence violation: {exc}") from exc
    if run_id != validated:
        raise PathFenceViolationError(
            "Path fence violation: run_id must not contain leading or trailing whitespace."
        )
    return validated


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
    target_spec: str | None = None,
    pack_options: Mapping[str, Any] | None = None,
    registry: DomainPackRegistry | None = None,
    output_path: Path | str | None = None,
    run_id: str | None = None,
) -> EvalReport:
    """Evaluate compiled evalsets/ checks via --traces, --app, or --target."""
    selected_drivers = sum(d is not None for d in (traces_path, app_spec, target_spec))
    if selected_drivers != 1:
        raise EvalRuntimeError("Specify exactly one driver: --traces, --app, or --target.")

    root_resolved = Path(vault_root).resolve()
    if not root_resolved.is_dir():
        raise EvalRuntimeError(f"Vault root directory does not exist: {root_resolved}")

    # Step 1: Validate run_id strictly on --target (even when output_path is set) and fence output
    strict_target_run_id = (
        _validate_raw_run_id(run_id) if (target_spec is not None and run_id is not None) else None
    )
    resolved_report_path = _resolve_fenced_output_path(
        root_resolved,
        output_path=output_path,
        run_id=strict_target_run_id if target_spec is not None else run_id,
    )

    # Step 2 (--target): Mandatory SHA-256 verification BEFORE freshness checks,
    # Domain Pack loading, or user target import.
    if target_spec is not None:
        load_verified_active_cards(root_resolved)
        target_ids = (
            tuple(dict.fromkeys(card_ids)) if card_ids else list_compiled_card_ids(root_resolved)
        )
    else:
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

    if target_spec is not None:
        _validate_unique_sweep_eval_ids(checks_list)

    driver: Literal["traces", "app", "target"]
    all_results: list[CheckResult] = []
    if traces_path is not None:
        driver = "traces"
        records_by_eval_id = load_trace_records_jsonl(traces_path)
        for checks in checks_list:
            all_results.extend(
                evaluator.evaluate_cases(checks, records_by_eval_id, pack_options=pack_options)
            )
    elif app_spec is not None:
        driver = "app"
        records_by_eval_id = run_adk_app_eval(app_spec, checks_list)
        for checks in checks_list:
            all_results.extend(
                evaluator.evaluate_cases(checks, records_by_eval_id, pack_options=pack_options)
            )
    else:
        driver = "target"
        assert target_spec is not None  # noqa: S101
        records_by_eval_id, target_error_results = run_target_eval(
            root_resolved,
            target_spec,
            checks_list,
        )
        errors_by_key: dict[tuple[str, str], list[CheckResult]] = {}
        for err_res in target_error_results:
            errors_by_key.setdefault((err_res.card_id, err_res.eval_id), []).append(err_res)
        for checks in checks_list:
            for case in checks.cases:
                key = (checks.card_id, case.eval_id)
                if key in errors_by_key:
                    all_results.extend(errors_by_key[key])
                    continue
                record = records_by_eval_id.get(case.eval_id)
                if record is None:
                    raise EvalRuntimeError(
                        f"Missing execution record for compiled eval_id {case.eval_id!r}."
                    )
                all_results.extend(
                    evaluator.evaluate_case(checks, record, pack_options=pack_options)
                )

    ordered_results = tuple(sorted(all_results, key=lambda r: (r.card_id, r.eval_id, r.check_id)))
    passed = sum(1 for r in ordered_results if r.verdict is CheckVerdict.PASS)
    failed = sum(1 for r in ordered_results if r.verdict is CheckVerdict.FAIL)
    errored = sum(1 for r in ordered_results if r.verdict is CheckVerdict.ERROR)
    exit_code = compute_exit_code(ordered_results)

    if target_spec is not None:
        effective_run_id = (
            strict_target_run_id
            if strict_target_run_id is not None
            else f"eval_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        )
    else:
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
    "run_target_eval",
]
