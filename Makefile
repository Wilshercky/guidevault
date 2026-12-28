.PHONY: sync lint typecheck check-imports check-cleanroom test check

sync:
	uv sync --frozen --extra adk --extra mcp --extra text2sql --group dev

lint:
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

typecheck:
	uv run --no-sync pyright

check-imports:
	uv run --no-sync python scripts/check_imports.py

check-cleanroom:
	uv run --no-sync python scripts/check_cleanroom.py

test:
	GEMINI_API_KEY="" uv run --no-sync pytest

check: lint typecheck check-imports check-cleanroom test
