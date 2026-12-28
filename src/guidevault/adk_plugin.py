"""Backward-compatible re-export shim for guidevault.adapters.adk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

DEFAULT_MAX_INVOCATIONS = 1000
DEFAULT_MAX_EVENTS_PER_INVOCATION = 500

if TYPE_CHECKING:
    from guidevault.adapters.adk import GuidevaultAdkPlugin


def __getattr__(name: str) -> Any:
    """Lazily delegate ADK adapter symbols to guidevault.adapters.adk."""
    if name == "GuidevaultAdkPlugin":
        from guidevault.adapters.adk import GuidevaultAdkPlugin

        return GuidevaultAdkPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_MAX_EVENTS_PER_INVOCATION",
    "DEFAULT_MAX_INVOCATIONS",
    "GuidevaultAdkPlugin",
]
