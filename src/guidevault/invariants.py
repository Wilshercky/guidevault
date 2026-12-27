"""Built-in 7 domain-agnostic core.* Property Invariants with strict param schemas."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from guidevault.errors import UnknownCheckKindError
from guidevault.models import CaseRunRecord, CheckResult, CheckVerdict

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DENY_VERDICTS: frozenset[str] = frozenset({"deny", "denied", "block", "blocked"})


def _empty_str_dict() -> dict[str, str]:
    return {}


class GuidanceInjectedParams(BaseModel):
    """Strict params for core.guidance_injected."""

    model_config = _STRICT_CONFIG

    card_id: str
    spec_hash: str | None = None

    @field_validator("card_id")
    @classmethod
    def _check_card_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("card_id must be non-empty.")
        return stripped

    @field_validator("spec_hash")
    @classmethod
    def _check_spec_hash(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _SHA256_HEX_RE.match(value):
            raise ValueError(f"spec_hash must be a 64-char lowercase hex SHA-256 digest: {value!r}")
        return value


class ToolCalledParams(BaseModel):
    """Strict params for core.tool_called."""

    model_config = _STRICT_CONFIG

    tool_name: str
    min_calls: int = Field(default=1, ge=1)
    max_calls: int | None = Field(default=None, ge=1)
    arg_patterns: dict[str, str] = Field(default_factory=_empty_str_dict)

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty.")
        return stripped

    @field_validator("arg_patterns")
    @classmethod
    def _check_arg_patterns(cls, value: dict[str, str]) -> dict[str, str]:
        for key, pattern in value.items():
            if not key.strip():
                raise ValueError("arg_patterns keys must be non-empty.")
            try:
                re.compile(pattern)
            except (re.error, OverflowError, ValueError) as exc:
                raise ValueError(f"Invalid regex for arg_patterns[{key!r}]: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _check_bounds(self) -> ToolCalledParams:
        if self.max_calls is not None and self.max_calls < self.min_calls:
            raise ValueError("max_calls must be >= min_calls.")
        return self


class ToolForbiddenParams(BaseModel):
    """Strict params for core.tool_forbidden."""

    model_config = _STRICT_CONFIG

    tool_name: str | None = None
    tool_names: tuple[str, ...] = ()

    @field_validator("tool_name")
    @classmethod
    def _check_tool_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("tool_name must be non-empty when provided.")
        return stripped

    @field_validator("tool_names")
    @classmethod
    def _check_tool_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("tool_names entries must be non-empty.")
            cleaned.append(stripped)
        return tuple(cleaned)

    @model_validator(mode="after")
    def _check_at_least_one(self) -> ToolForbiddenParams:
        if self.tool_name is None and not self.tool_names:
            raise ValueError("Specify tool_name or at least one entry in tool_names.")
        return self

    def forbidden_set(self) -> frozenset[str]:
        names = set(self.tool_names)
        if self.tool_name is not None:
            names.add(self.tool_name)
        return frozenset(names)


class ResponsePatternParams(BaseModel):
    """Strict params for core.response_includes_pattern and core.response_excludes_pattern."""

    model_config = _STRICT_CONFIG

    pattern: str
    case_sensitive: bool = False
    multiline: bool = False

    @field_validator("pattern")
    @classmethod
    def _check_pattern(cls, value: str) -> str:
        if not value:
            raise ValueError("pattern must be a non-empty regular expression.")
        try:
            re.compile(value)
        except (re.error, OverflowError, ValueError) as exc:
            raise ValueError(f"Invalid regular expression {value!r}: {exc}") from exc
        return value

    def compile_regex(self) -> re.Pattern[str]:
        flags = 0 if self.case_sensitive else re.IGNORECASE
        if self.multiline:
            flags |= re.MULTILINE
        return re.compile(self.pattern, flags)


class NoTiergateDenyParams(BaseModel):
    """Strict params for core.no_tiergate_deny."""

    model_config = _STRICT_CONFIG

    allowed_reason_codes: tuple[str, ...] = ()

    @field_validator("allowed_reason_codes")
    @classmethod
    def _check_codes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("allowed_reason_codes entries must be non-empty.")
            cleaned.append(stripped)
        return tuple(cleaned)


class SessionStateUnmutatedParams(BaseModel):
    """Strict empty params for core.session_state_unmutated."""

    model_config = _STRICT_CONFIG


class GuidanceInjectedChecker:
    """Verifies a specific Guidance Card (and optional spec_hash) was injected."""

    @property
    def kind(self) -> str:
        return "core.guidance_injected"

    def validate_params(self, params: Mapping[str, Any]) -> GuidanceInjectedParams:
        return GuidanceInjectedParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        matching_by_id = [ref for ref in record.injected_cards if ref.card_id == validated.card_id]
        if not matching_by_id:
            injected_ids = [ref.card_id for ref in record.injected_cards]
            return CheckResult(
                card_id=validated.card_id,
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"Guidance Card {validated.card_id!r} was not injected "
                    f"(injected: {injected_ids})."
                ),
                details={"expected_card_id": validated.card_id, "injected_cards": injected_ids},
            )

        if validated.spec_hash is not None and not any(
            ref.spec_hash == validated.spec_hash for ref in matching_by_id
        ):
            observed_hashes = [ref.spec_hash for ref in matching_by_id]
            return CheckResult(
                card_id=validated.card_id,
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"Guidance Card {validated.card_id!r} spec_hash mismatch "
                    f"(expected {validated.spec_hash[:12]}..., observed {observed_hashes})."
                ),
                details={
                    "expected_spec_hash": validated.spec_hash,
                    "observed_spec_hashes": observed_hashes,
                },
            )

        return CheckResult(
            card_id=validated.card_id,
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"Guidance Card {validated.card_id!r} verified injected.",
        )


class ToolCalledChecker:
    """Verifies a required tool was invoked within count and optional argument constraints."""

    @property
    def kind(self) -> str:
        return "core.tool_called"

    def validate_params(self, params: Mapping[str, Any]) -> ToolCalledParams:
        return ToolCalledParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        compiled_args = {k: re.compile(v) for k, v in validated.arg_patterns.items()}

        matching_calls = 0
        for call in record.tool_calls:
            if call.get("name") != validated.tool_name:
                continue
            if compiled_args:
                raw_args = call.get("args")
                if not isinstance(raw_args, Mapping):
                    continue
                typed_args = cast(Mapping[str, Any], raw_args)
                if not all(
                    arg_key in typed_args and pattern.search(str(typed_args[arg_key])) is not None
                    for arg_key, pattern in compiled_args.items()
                ):
                    continue
            matching_calls += 1

        too_few = matching_calls < validated.min_calls
        too_many = validated.max_calls is not None and matching_calls > validated.max_calls
        if too_few or too_many:
            called_names = [str(c.get("name", "")) for c in record.tool_calls]
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"Tool {validated.tool_name!r} matched {matching_calls} time(s); "
                    f"expected min={validated.min_calls}, max={validated.max_calls} "
                    f"(called: {called_names})."
                ),
                details={
                    "tool_name": validated.tool_name,
                    "matching_calls": matching_calls,
                    "min_calls": validated.min_calls,
                    "max_calls": validated.max_calls,
                },
            )

        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"Tool {validated.tool_name!r} matched {matching_calls} time(s).",
            details={"tool_name": validated.tool_name, "matching_calls": matching_calls},
        )


class ToolForbiddenChecker:
    """Verifies none of the forbidden tools were called."""

    @property
    def kind(self) -> str:
        return "core.tool_forbidden"

    def validate_params(self, params: Mapping[str, Any]) -> ToolForbiddenParams:
        return ToolForbiddenParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        forbidden = validated.forbidden_set()
        invoked = sorted(
            {
                str(call.get("name", ""))
                for call in record.tool_calls
                if str(call.get("name", "")) in forbidden
            }
        )
        if invoked:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"Forbidden tool(s) invoked: {invoked}.",
                details={"invoked_forbidden_tools": invoked},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="No forbidden tools invoked.",
        )


class ResponseIncludesPatternChecker:
    """Verifies final_response is present and matches the given regex pattern."""

    @property
    def kind(self) -> str:
        return "core.response_includes_pattern"

    def validate_params(self, params: Mapping[str, Any]) -> ResponsePatternParams:
        return ResponsePatternParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        if record.final_response is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="final_response is None; required pattern was not observed.",
            )
        regex = validated.compile_regex()
        if regex.search(record.final_response) is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"final_response did not match required pattern {validated.pattern!r}.",
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"final_response matched required pattern {validated.pattern!r}.",
        )


class ResponseExcludesPatternChecker:
    """Verifies final_response is present and does NOT match the given regex pattern."""

    @property
    def kind(self) -> str:
        return "core.response_excludes_pattern"

    def validate_params(self, params: Mapping[str, Any]) -> ResponsePatternParams:
        return ResponsePatternParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        if record.final_response is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="final_response is None; cannot verify pattern exclusion (fail closed).",
            )
        regex = validated.compile_regex()
        match = regex.search(record.final_response)
        if match is not None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"final_response matched excluded pattern {validated.pattern!r} "
                    f"at span {match.span()}."
                ),
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"final_response excluded pattern {validated.pattern!r}.",
        )


class NoTiergateDenyChecker:
    """Verifies no unexpected tiergate deny verdict occurred during the invocation."""

    @property
    def kind(self) -> str:
        return "core.no_tiergate_deny"

    def validate_params(self, params: Mapping[str, Any]) -> NoTiergateDenyParams:
        return NoTiergateDenyParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        allowed_codes = set(validated.allowed_reason_codes)
        denies: list[dict[str, Any]] = []
        seen_denies: set[tuple[str, str, str]] = set()
        for ev in record.audit_events:
            verdict_str = str(ev.get("verdict", "")).strip().lower()
            is_deny = verdict_str in _DENY_VERDICTS or ev.get("allowed") is False
            if not is_deny:
                continue
            reason_code = str(ev.get("reason_code", ""))
            if reason_code and reason_code in allowed_codes:
                continue
            tool_name = str(ev.get("tool_name", ""))
            key = (tool_name, verdict_str, reason_code)
            if key not in seen_denies:
                seen_denies.add(key)
                denies.append(
                    {
                        "tool_name": tool_name,
                        "verdict": str(ev.get("verdict", "")),
                        "reason_code": reason_code,
                    }
                )
        for resp in record.tool_responses:
            raw_body = resp.get("response")
            if not isinstance(raw_body, Mapping):
                continue
            body = cast(Mapping[str, Any], raw_body)
            status_str = str(body.get("status", "")).strip().lower()
            verdict_str = str(body.get("verdict", "")).strip().lower()
            if status_str != "blocked" or verdict_str not in _DENY_VERDICTS:
                continue
            if "reason_code" not in body:
                continue
            reason_code = str(body.get("reason_code", ""))
            if reason_code and reason_code in allowed_codes:
                continue
            tool_name = str(body.get("tool_name") or resp.get("name", ""))
            key = (tool_name, verdict_str, reason_code)
            if key not in seen_denies:
                seen_denies.add(key)
                denies.append(
                    {
                        "tool_name": tool_name,
                        "verdict": str(body.get("verdict", "")),
                        "reason_code": reason_code,
                    }
                )
        if denies:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"Observed {len(denies)} tiergate deny audit event(s): {denies}.",
                details={"denies": denies},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="No unexpected tiergate deny audit events observed.",
        )


class SessionStateUnmutatedChecker:
    """Verifies session.state was explicitly observed empty (fails closed when unobserved)."""

    @property
    def kind(self) -> str:
        return "core.session_state_unmutated"

    def validate_params(self, params: Mapping[str, Any]) -> SessionStateUnmutatedParams:
        return SessionStateUnmutatedParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        self.validate_params(params)
        if (
            record.session_state_mutated
            or record.session_state_empty is False
            or len(record.session_state_keys) > 0
        ):
            keys = list(record.session_state_keys)
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"session.state was mutated / non-empty during invocation (keys: {keys})."
                ),
                details={"session_state_empty": False, "session_state_keys": keys},
            )
        if record.session_state_empty is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    "session.state was not observed (session_state_empty=None); "
                    "cannot confirm unmutated session state (fail closed)."
                ),
                details={"session_state_empty": None, "observed": False},
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="Observed session.state == {} (unmutated).",
            details={"session_state_empty": True, "observed": True},
        )


CORE_INVARIANT_CHECKERS: Mapping[str, Any] = {
    "core.guidance_injected": GuidanceInjectedChecker(),
    "core.tool_called": ToolCalledChecker(),
    "core.tool_forbidden": ToolForbiddenChecker(),
    "core.response_excludes_pattern": ResponseExcludesPatternChecker(),
    "core.response_includes_pattern": ResponseIncludesPatternChecker(),
    "core.no_tiergate_deny": NoTiergateDenyChecker(),
    "core.session_state_unmutated": SessionStateUnmutatedChecker(),
}


def get_core_invariant_checker(kind: str) -> Any:
    """Return one of the 7 built-in core.* Property Invariant checkers or fail closed."""
    checker = CORE_INVARIANT_CHECKERS.get(kind)
    if checker is None:
        raise UnknownCheckKindError(f"Unknown core Property Invariant kind {kind!r}.")
    return checker


__all__ = [
    "CORE_INVARIANT_CHECKERS",
    "GuidanceInjectedChecker",
    "GuidanceInjectedParams",
    "NoTiergateDenyChecker",
    "NoTiergateDenyParams",
    "ResponseExcludesPatternChecker",
    "ResponseIncludesPatternChecker",
    "ResponsePatternParams",
    "SessionStateUnmutatedChecker",
    "SessionStateUnmutatedParams",
    "ToolCalledChecker",
    "ToolCalledParams",
    "ToolForbiddenChecker",
    "ToolForbiddenParams",
    "get_core_invariant_checker",
]
