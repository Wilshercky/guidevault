"""Fail-closed Domain Pack protocols and entry-point registry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, ClassVar, Protocol

from guidevault.errors import GuidevaultError, MissingDomainPackError, UnknownCheckKindError
from guidevault.invariants import CORE_INVARIANT_CHECKERS, get_core_invariant_checker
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

    def _find_pack_for_domain(self, domain: str) -> DomainPack | None:
        """Locate an already-registered pack by name or domain, or load matching entry point."""
        if domain in self._packs:
            return self._packs[domain]
        for pack in self._packs.values():
            if pack.domain == domain:
                return pack
        if domain in self._entry_points:
            return self.get_pack(domain)
        return None

    def get_invariant_checker(
        self,
        kind: str,
        *,
        pack_name: str | None = None,
    ) -> InvariantChecker:
        """Resolve an InvariantChecker by kind or fail closed."""
        if pack_name is None and kind.startswith("core."):
            return get_core_invariant_checker(kind)
        if pack_name == "core":
            return get_core_invariant_checker(kind)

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

    def resolve_invariant_checker(
        self,
        kind: str,
        *,
        domain: str | None = None,
    ) -> InvariantChecker:
        """Resolve an invariant checker with domain-aware fail-closed error codes."""
        if kind.startswith("core."):
            return get_core_invariant_checker(kind)

        owning_pack: DomainPack | None = None
        if domain is not None:
            owning_pack = self._find_pack_for_domain(domain)
            if owning_pack is not None:
                checker = owning_pack.invariant_checkers.get(kind)
                if checker is not None:
                    return checker

        kind_prefix = kind.split(".", maxsplit=1)[0] if "." in kind else ""
        prefix_pack: DomainPack | None = None
        if kind_prefix and kind_prefix != domain:
            prefix_pack = self._find_pack_for_domain(kind_prefix)
            if prefix_pack is not None:
                checker = prefix_pack.invariant_checkers.get(kind)
                if checker is not None:
                    return checker

        matched_pack = owning_pack if owning_pack is not None else prefix_pack
        if matched_pack is not None:
            raise UnknownCheckKindError(
                f"Unknown Property Invariant kind {kind!r} in domain pack {matched_pack.name!r}."
            )

        if domain is not None or kind_prefix:
            target_label = kind_prefix or domain
            raise MissingDomainPackError(
                f"No Domain Pack is installed or registered for {target_label!r} "
                f"(required for Property Invariant {kind!r})."
            )

        return self.get_invariant_checker(kind)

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

    def resolve_oracle_runner(
        self,
        kind: str,
        *,
        domain: str | None = None,
    ) -> DynamicOracleRunner:
        """Resolve a Dynamic Oracle runner strictly via the owning Domain Pack."""
        if domain is not None:
            owning_pack = self._find_pack_for_domain(domain)
            if owning_pack is None:
                raise MissingDomainPackError(
                    f"No Domain Pack is installed or registered for domain {domain!r} "
                    f"(required to validate Dynamic Oracle {kind!r})."
                )
            runner = owning_pack.oracle_runners.get(kind)
            if runner is not None:
                return runner
            raise UnknownCheckKindError(
                f"Unknown Dynamic Oracle kind {kind!r} in domain pack {owning_pack.name!r}."
            )

        return self.get_oracle_runner(kind)

    def resolve_sweep_profile(
        self,
        name: str,
        *,
        domain: str | None = None,
    ) -> SweepProfile:
        """Resolve a Sweep Profile strictly by owning domain pack (no registration-order drift)."""
        if domain is not None:
            owning_pack = self._find_pack_for_domain(domain)
            if owning_pack is None:
                raise GuidevaultError(
                    f"No Domain Pack registered for domain {domain!r} providing "
                    f"Sweep Profile {name!r}."
                )
            profile = owning_pack.sweep_profiles.get(name)
            if profile is None:
                raise GuidevaultError(
                    f"Unknown Sweep Profile {name!r} in domain pack {owning_pack.name!r}."
                )
            return profile

        return self.get_sweep_profile(name)

    def get_sweep_profile(
        self,
        name: str,
        *,
        pack_name: str | None = None,
    ) -> SweepProfile:
        """Resolve a named Sweep Profile or fail closed (rejecting cross-pack ambiguity)."""
        if pack_name is not None:
            pack = self.get_pack(pack_name)
            profile = pack.sweep_profiles.get(name)
            if profile is None:
                raise GuidevaultError(
                    f"Unknown Sweep Profile {name!r} in domain pack {pack_name!r}."
                )
            return profile

        self._load_all_available()
        matches: list[tuple[str, SweepProfile]] = [
            (pname, pack.sweep_profiles[name])
            for pname, pack in sorted(self._packs.items())
            if name in pack.sweep_profiles
        ]
        if len(matches) == 1:
            return matches[0][1]
        if len(matches) > 1:
            pack_names = [pname for pname, _ in matches]
            raise GuidevaultError(
                f"Ambiguous Sweep Profile {name!r} defined in multiple Domain Packs: "
                f"{pack_names}; specify owning domain or pack_name."
            )

        raise GuidevaultError(f"Unknown Sweep Profile {name!r}.")

    def list_core_invariant_kinds(self) -> tuple[str, ...]:
        """Return sorted names of all built-in core.* Property Invariants."""
        return tuple(sorted(CORE_INVARIANT_CHECKERS.keys()))


__all__ = [
    "DomainPack",
    "DomainPackRegistry",
    "DynamicOracleRunner",
    "InvariantChecker",
]
