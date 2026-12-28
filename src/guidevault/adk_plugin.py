"""Backward-compatible re-export shim for guidevault.adapters.adk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from guidevault.adapters.adk import (
        DEFAULT_MAX_EVENTS_PER_INVOCATION,
        DEFAULT_MAX_INVOCATIONS,
        GuidevaultAdkPlugin,
    )

_LAZY_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_MAX_EVENTS_PER_INVOCATION",
        "DEFAULT_MAX_INVOCATIONS",
        "GuidevaultAdkPlugin",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily delegate ADK adapter symbols to guidevault.adapters.adk."""
    if name in _LAZY_EXPORTS:
        from guidevault.adapters import adk as _adk_adapter

        return getattr(_adk_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_MAX_EVENTS_PER_INVOCATION",
    "DEFAULT_MAX_INVOCATIONS",
    "GuidevaultAdkPlugin",
]
