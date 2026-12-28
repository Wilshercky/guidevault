"""Safe Python 3.12 optional-dependency probes for isolated test environments."""

from __future__ import annotations

import importlib.util


def has_google_adk() -> bool:
    """Return True iff google.adk is installed (safe when top-level 'google' is absent)."""
    return (
        importlib.util.find_spec("google") is not None
        and importlib.util.find_spec("google.adk") is not None
    )


def has_tiergate() -> bool:
    """Return True iff tiergate is installed."""
    return importlib.util.find_spec("tiergate") is not None


def has_sqlglot() -> bool:
    """Return True iff sqlglot is installed."""
    return importlib.util.find_spec("sqlglot") is not None


def has_mcp() -> bool:
    """Return True iff mcp is installed."""
    return importlib.util.find_spec("mcp") is not None
