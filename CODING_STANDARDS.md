# Coding Standards

## Python & Typing

- **Target runtime:** Python 3.12+ (`requires-python = ">=3.12"`). Use modern syntax (`X | Y` unions, `StrEnum`, `IntEnum`, `collections.abc` protocols, `from __future__ import annotations` where helpful).
- **Strict Pyright:** All code in `src/`, `tests/`, and `scripts/` must pass `pyright` under `typeCheckingMode = "strict"` with zero errors and zero untyped public APIs. Ship `src/guidevault/py.typed`.
- **Strict Ruff:** All code must pass `ruff check` (`E`, `F`, `W`, `I`, `UP`, `B`, `SIM`, `RUF`, `PT`, `S`; `line-length = 100`) and `ruff format --check` with zero warnings or diffs.

## Data Modeling & Fail-Closed Semantics

- **Pydantic v2 strict models:** Domain models use `ConfigDict(frozen=True, extra="forbid")` so unknown fields and accidental runtime mutation fail immediately.
- **Fail-closed error codes:** Security, integrity, and contract violations raise typed subclasses of `GuidevaultError` carrying explicit machine-readable `code` strings (`TAMPER_OR_UNAPPROVED`, `STALE_EVAL_SPEC`, `MISSING_SWEEP_PARAM`, `UNKNOWN_CHECK_KIND`, `MISSING_DOMAIN_PACK`) rather than silently skipping invalid inputs.
- **Deterministic outputs:** Sort collections and canonical JSON keys deterministically so repeated CLI runs produce zero spurious Git diffs.

## Package Isolation & Clean-Room Gates

- **AST import isolation:** `scripts/check_imports.py` enforces that core `src/guidevault/` never imports `sqlglot`, `sqlite3`, or `guidevault.packs.*`, and that `pyproject.toml` + `uv.lock` exclude `sqlglot` from core dependencies and exclude all `google-adk[eval]` packages.
- **Clean-room scanning:** `scripts/check_cleanroom.py` enforces zero secrets, zero ADC/Vertex calls, zero absolute developer home paths, zero committed SQLite blobs or `.env` files, and supports `GUIDEVAULT_CLEANROOM_DENYLIST` for optional environment-supplied denylist checks.

## Offline Testing

- **No network in tests:** `tests/conftest.py` blocks outbound `socket.socket.connect` / `socket.create_connection` and scrubs `GEMINI_API_KEY` automatically for every test.
- **Pure-Python synthetic fixtures:** Generate any test databases or traces in memory or `tmp_path`; never commit binary database artifacts.
