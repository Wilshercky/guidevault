"""Zero-key offline quickstart: minimal custom DomainPack on the 2-dependency core.

Registers a domain-agnostic custom `DomainPack` (`InvariantChecker`, `DynamicOracleRunner`,
and `SweepProfile`) into `DomainPackRegistry` without modifying `src/guidevault` core or
installing any optional extras (`adk`, `mcp`, `text2sql`, `tiergate`).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from guidevault import (
    CaseRunRecord,
    CheckEvaluator,
    CheckResult,
    CheckVerdict,
    DomainPack,
    DomainPackRegistry,
    EvalExitCode,
    GuidanceRuntime,
    SweepProfile,
    SweepSlice,
    evaluate_vault_checks,
    init_vault,
    load_checks_spec,
    promote_review_note,
)


class _RequiredKeysParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    required_keys: list[str] = Field(min_length=1)


class _InvoiceOracleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool_name: str = "quote_invoice"


class InvoiceRequiredFieldsChecker:
    """Custom Property Invariant verifying required keys in the final invoice tool payload."""

    @property
    def kind(self) -> str:
        return "invoice_api.required_fields"

    def validate_params(self, params: Mapping[str, Any]) -> _RequiredKeysParams:
        return _RequiredKeysParams.model_validate(dict(params))

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult:
        validated = self.validate_params(params)
        if not record.tool_responses:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="No tool_responses recorded.",
            )
        last_resp = record.tool_responses[-1].get("response")
        if not isinstance(last_resp, Mapping):
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Final tool response is not a mapping.",
            )
        missing = [k for k in validated.required_keys if k not in last_resp]
        if missing:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"Missing required invoice fields: {missing}",
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message="All required invoice fields present.",
        )


def _parse_finite_number(value: Any) -> float | None:
    """Strictly parse a finite number, rejecting bool, None, NaN, +/-inf, and bad strings."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            parsed = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


class InvoiceTaxOracleRunner:
    """Custom Dynamic Oracle computing expected tax and total from slice parameters on the fly."""

    @property
    def kind(self) -> str:
        return "invoice_api.tax_total_oracle"

    def validate_spec(self, spec: Mapping[str, Any]) -> _InvoiceOracleSpec:
        return _InvoiceOracleSpec.model_validate(dict(spec))

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        del comparison, pack_options
        validated = self.validate_spec(spec)
        subtotal = _parse_finite_number(record.params.get("subtotal"))
        tax_rate = _parse_finite_number(record.params.get("tax_rate"))
        if subtotal is None or tax_rate is None:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    "Invoice oracle failed: slice subtotal and tax_rate must be finite numbers."
                ),
            )
        expected_tax = round(subtotal * tax_rate, 2)
        expected_total = round(subtotal + expected_tax, 2)

        matching = [
            r.get("response")
            for r in record.tool_responses
            if r.get("name") == validated.tool_name and isinstance(r.get("response"), Mapping)
        ]
        if not matching:
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=f"No response found for tool {validated.tool_name!r}.",
            )
        candidate = matching[-1]
        if not isinstance(candidate, Mapping):
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message="Invalid candidate response.",
            )
        raw_tax = candidate.get("tax")
        raw_total = candidate.get("total")
        actual_tax = _parse_finite_number(raw_tax)
        actual_total = _parse_finite_number(raw_total)
        if actual_tax is None or actual_total is None:
            invalid_fields: list[str] = []
            if actual_tax is None:
                invalid_fields.append(f"tax ({type(raw_tax).__name__})")
            if actual_total is None:
                invalid_fields.append(f"total ({type(raw_total).__name__})")
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    "Invoice oracle rejected non-finite or non-numeric candidate field(s): "
                    f"{', '.join(invalid_fields)}."
                ),
            )
        if abs(actual_tax - expected_tax) > tolerance or abs(actual_total - expected_total) > (
            tolerance
        ):
            return CheckResult(
                card_id="",
                eval_id=record.eval_id,
                check_id="",
                kind=self.kind,
                verdict=CheckVerdict.FAIL,
                message=(
                    f"Invoice oracle mismatch: expected tax={expected_tax}, "
                    f"total={expected_total}; got tax={actual_tax}, total={actual_total}."
                ),
            )
        return CheckResult(
            card_id="",
            eval_id=record.eval_id,
            check_id="",
            kind=self.kind,
            verdict=CheckVerdict.PASS,
            message=f"Dynamic Oracle matched tax={expected_tax}, total={expected_total}.",
        )


def build_invoice_domain_pack() -> DomainPack:
    """Construct a minimal domain-agnostic custom DomainPack outside src/guidevault."""
    sweep = SweepProfile(
        name="invoice_regions",
        description="Synthetic regional tax slices",
        slices=(
            SweepSlice(
                slice_id="na_slice",
                params={"region": "NA", "currency": "USD", "subtotal": 200.0, "tax_rate": 0.08},
            ),
            SweepSlice(
                slice_id="emea_slice",
                params={"region": "EMEA", "currency": "EUR", "subtotal": 150.0, "tax_rate": 0.20},
            ),
            SweepSlice(
                slice_id="apac_slice",
                params={"region": "APAC", "currency": "JPY", "subtotal": 1000.0, "tax_rate": 0.10},
            ),
        ),
    )
    checker = InvoiceRequiredFieldsChecker()
    oracle = InvoiceTaxOracleRunner()
    return DomainPack(
        name="invoice_api",
        domain="invoice_api",
        invariant_checkers={checker.kind: checker},
        oracle_runners={oracle.kind: oracle},
        sweep_profiles={sweep.name: sweep},
    )


_REVIEW_NOTE_MD = """\
---
note_type: review_note
trace_id: inv_invoice_001
target_card_id: compute_regional_invoice_tax
title: Compute regional invoice tax from slice tax_rate
domain: invoice_api
tags:
  - invoice
  - tax
status: draft
prompt_template: "Quote invoice in {{region}} ({{currency}}) for {{subtotal}} at {{tax_rate}}."
sweep_profile: invoice_regions
---

## 1. What went wrong
A previous run hardcoded a single flat tax rate instead of applying the requested regional tax rate.

## 2. General rule
Always call `quote_invoice` using the requested regional `tax_rate` and `subtotal`, returning
`currency`, `subtotal`, `tax`, and `total` rounded to two decimal places.

## 3. Must-always-be-true checks (Property Invariants)
```yaml invariants
- id: inv_fields
  label: Required invoice JSON fields
  kind: invoice_api.required_fields
  params:
    required_keys:
      - currency
      - subtotal
      - tax
      - total
```

## 4. Optional reference formula (Dynamic Oracle)
```yaml oracle
kind: invoice_api.tax_total_oracle
comparison: exact_ordered
tolerance: 0.001
spec:
  tool_name: quote_invoice
```

## 5. Human sign-off
- Reviewer: `@sme_billing`
- [x] Verified sanitized trace has no sensitive values
- [x] Rule is parametric and filter-invariant
- [x] Ready to promote into active Guidance Vault
"""


def main() -> int:
    os.environ["GEMINI_API_KEY"] = ""

    registry = DomainPackRegistry(discover=False)
    registry.register(build_invoice_domain_pack())

    with tempfile.TemporaryDirectory(prefix="gv-custom-pack-") as tmp_dir:
        work = Path(tmp_dir)
        vault = work / "vault"
        init_vault(vault)

        note_path = vault / "inbox" / "invoice_tax_rule.md"
        note_path.write_text(_REVIEW_NOTE_MD, encoding="utf-8")

        promote_review_note(
            vault,
            note_path,
            approved_by="sme_billing",
            note="Approved custom invoice_api DomainPack card",
            registry=registry,
        )

        checks = load_checks_spec(vault, "compute_regional_invoice_tax")
        runtime = GuidanceRuntime(vault)

        # 1. Generate passing traces across all 3 Sweep Profile slices via GuidanceRuntime
        passing_traces_path = work / "passing_traces.jsonl"
        lines: list[str] = []
        for case in checks.cases:
            subtotal = float(case.params["subtotal"])
            tax_rate = float(case.params["tax_rate"])
            currency = str(case.params["currency"])
            tax = round(subtotal * tax_rate, 2)
            total = round(subtotal + tax, 2)
            with runtime.record(
                f"pass_{case.eval_id}",
                eval_id=case.eval_id,
                params=case.params,
                user_prompt=case.user_prompt,
                domain="invoice_api",
            ) as rec:
                rec.inject_system_prompt("You are a billing assistant.")
                rec.record_tool_call("quote_invoice", {"subtotal": subtotal, "tax_rate": tax_rate})
                rec.record_tool_result(
                    "quote_invoice",
                    {"currency": currency, "subtotal": subtotal, "tax": tax, "total": total},
                )
                rec.record_final_response(f"Quoted total: {total} {currency}.")
            lines.append(rec.to_case_record().model_dump_json())
        passing_traces_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        pass_report = evaluate_vault_checks(
            vault,
            card_ids=["compute_regional_invoice_tax"],
            traces_path=passing_traces_path,
            registry=registry,
        )
        if pass_report.exit_code is not EvalExitCode.PASS:
            raise RuntimeError(f"Expected custom pack PASS, got {pass_report.results}")

        # 2. Prove the custom Dynamic Oracle catches a hardcoded wrong-tax answer
        bad_case = checks.cases[0]
        with runtime.record(
            f"fail_{bad_case.eval_id}",
            eval_id=bad_case.eval_id,
            params=bad_case.params,
            user_prompt=bad_case.user_prompt,
            domain="invoice_api",
        ) as bad_rec:
            bad_rec.inject_system_prompt("You are a billing assistant.")
            bad_rec.record_tool_call("quote_invoice", {"subtotal": 200.0, "tax_rate": 0.08})
            bad_rec.record_tool_result(
                "quote_invoice",
                {"currency": "USD", "subtotal": 200.0, "tax": 0.0, "total": 200.0},
            )
            bad_rec.record_final_response("Quoted total: 200.0 USD.")

        evaluator = CheckEvaluator(registry=registry)
        fail_results = evaluator.evaluate_case(checks, bad_rec.to_case_record())
        oracle_results = [r for r in fail_results if r.kind == "invoice_api.tax_total_oracle"]
        if len(oracle_results) != 1 or oracle_results[0].verdict is not CheckVerdict.FAIL:
            raise RuntimeError(f"Expected custom Dynamic Oracle FAIL, got {oracle_results}")

        # Verify zero extra json dumps or stray files
        summary = json.dumps(
            {
                "pack": "invoice_api",
                "slices": len(checks.cases),
                "passed_checks": pass_report.passed,
                "wrong_tax_caught": oracle_results[0].verdict.value,
            }
        )
        print(f"[custom pack] DomainPackRegistry custom pack PASS: {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
