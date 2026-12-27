"""Domain-agnostic Guidance Vault, ADK adapter, and SME evaluation companion."""

from __future__ import annotations

from guidevault.errors import (
    GuidevaultError,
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
from guidevault.registry import (
    DomainPack,
    DomainPackRegistry,
    DynamicOracleRunner,
    InvariantChecker,
)

__version__ = "0.1.0"

__all__ = [
    "CaseRunRecord",
    "CheckResult",
    "CheckVerdict",
    "DomainPack",
    "DomainPackRegistry",
    "DynamicOracleRunner",
    "EvalExitCode",
    "GuidevaultError",
    "InjectedCardRef",
    "InvariantChecker",
    "MissingDomainPackError",
    "MissingSweepParamError",
    "StaleEvalSpecError",
    "SweepProfile",
    "SweepSlice",
    "TamperOrUnapprovedError",
    "UnknownCheckKindError",
    "__version__",
]
