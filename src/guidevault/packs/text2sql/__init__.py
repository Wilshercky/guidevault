"""Isolated Text2SQL Domain Pack entry point (optional extra guidevault[text2sql])."""

from __future__ import annotations

import importlib.util

from guidevault.registry import DomainPack


def get_domain_pack() -> DomainPack:
    """Return the Text2SQL DomainPack if optional dependency sqlglot is installed."""
    if importlib.util.find_spec("sqlglot") is None:
        raise ImportError(
            "The 'text2sql' domain pack requires 'sqlglot'. "
            "Install it with: pip install 'guidevault[text2sql]'"
        )

    from guidevault.packs.text2sql.invariants import TEXT2SQL_INVARIANT_CHECKERS
    from guidevault.packs.text2sql.oracle import TEXT2SQL_ORACLE_RUNNERS
    from guidevault.packs.text2sql.sweeps import TEXT2SQL_SWEEP_PROFILES

    return DomainPack(
        name="text2sql",
        domain="text2sql",
        invariant_checkers=TEXT2SQL_INVARIANT_CHECKERS,
        oracle_runners=TEXT2SQL_ORACLE_RUNNERS,
        sweep_profiles=TEXT2SQL_SWEEP_PROFILES,
    )


__all__ = ["get_domain_pack"]
