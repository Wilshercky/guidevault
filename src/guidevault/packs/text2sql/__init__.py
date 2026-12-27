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
    return DomainPack(
        name="text2sql",
        domain="text2sql",
        invariant_checkers={},
        oracle_runners={},
        sweep_profiles={},
    )


__all__ = ["get_domain_pack"]
