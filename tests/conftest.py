"""Shared offline test fixtures enforcing zero network access and clean env."""

from __future__ import annotations

import socket
from typing import Any

import pytest


def _blocked_network(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("Outbound network calls are blocked in offline guidevault tests.")


@pytest.fixture(autouse=True)
def _offline_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block outbound sockets and scrub GEMINI_API_KEY for every test."""
    monkeypatch.setattr(socket.socket, "connect", _blocked_network)
    monkeypatch.setattr(socket, "create_connection", _blocked_network)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
