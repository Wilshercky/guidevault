"""Fail-closed Domain Pack protocols and entry-point registry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, ClassVar, Protocol

from guidevault.errors import GuidevaultError, MissingDomainPackError, UnknownCheckKindError
from guidevault.models import CaseRunRecord, CheckResult, SweepProfile


class InvariantChecker(Protocol):
    """Deterministic checker evaluating a Property Invariant over a CaseRunRecord."""

    @property
    def kind(self) -> str: ...

    def validate_params(self, params: Mapping[str, Any]) -> Any: ...

    def evaluate(self, record: CaseRunRecord, params: Mapping[str, Any]) -> CheckResult: ...


class DynamicOracleRunner(Protocol):
    """Parameterized runner evaluating a Dynamic Oracle over a CaseRunRecord."""

    @property
    def kind(self) -> str: ...

    def validate_spec(self, spec: Mapping[str, Any]) -> Any: ...

    def evaluate(
        self,
        record: CaseRunRecord,
        spec: Mapping[str, Any],
        *,
        comparison: str = "exact_ordered",
        tolerance: float = 1e-6,
        pack_options: Mapping[str, Any] | None = None,
    ) -> CheckResult: ...


@dataclass(frozen=True, slots=True)
class DomainPack:
    """Isolated domain-specific bundle of checkers, oracles, and Sweep Profiles."""

    name: str
    domain: str
    invariant_checkers: Mapping[str, InvariantChecker]
    oracle_runners: Mapping[str, DynamicOracleRunner]
    sweep_profiles: Mapping[str, SweepProfile]


class DomainPackRegistry:
    """Lazy, fail-closed registry discovering Domain Packs via Python entry points."""

    ENTRY_POINT_GROUP: ClassVar[str] = "guidevault.domain_packs"

    def __init__(self, *, discover: bool = True) -> None:
        self._packs: dict[str, DomainPack] = {}
        self._entry_points: dict[str, EntryPoint] = {}
        self._load_errors: dict[str, str] = {}
        if discover:
            self.discover_entry_points()

    def discover_entry_points(self) -> None:
        """Record installed Domain Pack entry points without eagerly importing optional deps."""
        for ep in entry_points(group=self.ENTRY_POINT_GROUP):
            self._entry_points[ep.name] = ep

    def register(self, pack: DomainPack) -> None:
        """Explicitly register a Domain Pack instance (for programmatic use and tests)."""
        self._packs[pack.name] = pack
        self._load_errors.pop(pack.name, None)

    def list_pack_names(self) -> tuple[str, ...]:
        """Return sorted names of registered and discovered Domain Packs."""
        return tuple(sorted(set(self._packs) | set(self._entry_points)))

    def load_errors(self) -> dict[str, str]:
        """Return a copy of recorded optional-dependency load failures."""
        return dict(self._load_errors)

    def get_pack(self, name: str) -> DomainPack:
        """Return a Domain Pack by name, loading lazily or failing closed."""
        if name in self._packs:
            return self._packs[name]

        ep = self._entry_points.get(name)
        if ep is None:
            raise MissingDomainPackError(f"Domain pack {name!r} is not installed or registered.")

        try:
            factory = ep.load()
            pack = factory()
        except ImportError as exc:
            self._load_errors[name] = str(exc)
            raise MissingDomainPackError(
                f"Domain pack {name!r} is unavailable due to missing optional dependency: {exc}"
            ) from exc

        if not isinstance(pack, DomainPack):
            raise MissingDomainPackError(
                f"Entry point {name!r} did not return a DomainPack instance."
            )

        self._packs[name] = pack
        self._load_errors.pop(name, None)
        return pack

    def _load_all_available(self) -> None:
        for name in sorted(self._entry_points):
            if name in self._packs:
                continue
            try:
                self.get_pack(name)
            except MissingDomainPackError:
                continue

    def get_invariant_checker(
        self,
        kind: str,
        *,
        pack_name: str | None = None,
    ) -> InvariantChecker:
        """Resolve an InvariantChecker by kind or fail closed."""
        if pack_name is not None:
            pack = self.get_pack(pack_name)
            checker = pack.invariant_checkers.get(kind)
            if checker is None:
                raise UnknownCheckKindError(
                    f"Unknown Property Invariant kind {kind!r} in domain pack {pack_name!r}."
                )
            return checker

        for pack in self._packs.values():
            checker = pack.invariant_checkers.get(kind)
            if checker is not None:
                return checker

        self._load_all_available()
        for pack in self._packs.values():
            checker = pack.invariant_checkers.get(kind)
            if checker is not None:
                return checker

        raise UnknownCheckKindError(f"Unknown Property Invariant kind {kind!r}.")

    def get_oracle_runner(
        self,
        kind: str,
        *,
        pack_name: str | None = None,
    ) -> DynamicOracleRunner:
        """Resolve a DynamicOracleRunner by kind or fail closed."""
        if pack_name is not None:
            pack = self.get_pack(pack_name)
            runner = pack.oracle_runners.get(kind)
            if runner is None:
                raise UnknownCheckKindError(
                    f"Unknown Dynamic Oracle kind {kind!r} in domain pack {pack_name!r}."
                )
            return runner

        for pack in self._packs.values():
            runner = pack.oracle_runners.get(kind)
            if runner is not None:
                return runner

        self._load_all_available()
        for pack in self._packs.values():
            runner = pack.oracle_runners.get(kind)
            if runner is not None:
                return runner

        raise UnknownCheckKindError(f"Unknown Dynamic Oracle kind {kind!r}.")

    def get_sweep_profile(
        self,
        name: str,
        *,
        pack_name: str | None = None,
    ) -> SweepProfile:
        """Resolve a named Sweep Profile or fail closed."""
        if pack_name is not None:
            pack = self.get_pack(pack_name)
            profile = pack.sweep_profiles.get(name)
            if profile is None:
                raise GuidevaultError(
                    f"Unknown Sweep Profile {name!r} in domain pack {pack_name!r}."
                )
            return profile

        for pack in self._packs.values():
            profile = pack.sweep_profiles.get(name)
            if profile is not None:
                return profile

        self._load_all_available()
        for pack in self._packs.values():
            profile = pack.sweep_profiles.get(name)
            if profile is not None:
                return profile

        raise GuidevaultError(f"Unknown Sweep Profile {name!r}.")


__all__ = [
    "DomainPack",
    "DomainPackRegistry",
    "DynamicOracleRunner",
    "InvariantChecker",
]
