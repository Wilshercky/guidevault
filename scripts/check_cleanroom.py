"""Offline clean-room hygiene scanner for guidevault."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)

FORBIDDEN_DB_SUFFIXES: frozenset[str] = frozenset({".sqlite", ".sqlite3", ".db"})
ALLOWED_ENV_FILENAMES: frozenset[str] = frozenset({".env.example"})

# Patterns are assembled via concatenation so this scanner file never self-triggers.
_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google-api-key", re.compile(r"\bAI" + r"za[0-9A-Za-z_-]{35}\b")),
    (
        "github-token",
        re.compile(r"\b(?:gh" + r"p_|gh" + r"o_|github_" + r"pat_)[0-9A-Za-z_]{16,}\b"),
    ),
    ("sk-api-key", re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{20,}\b")),
    ("aws-access-key", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
    (
        "private-key-header",
        re.compile(r"-----BEGIN " + r"[A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "gcp-adc-file",
        re.compile(r"application_" + r"default_credentials\.json", re.IGNORECASE),
    ),
    ("vertex-init", re.compile(r"\bvertex" + r"ai\.init\b")),
    ("aiplatform-init", re.compile(r"\bai" + r"platform\.init\b")),
    ("macos-home-path", re.compile(r"(?<!\w)/" + r"Users/")),
    ("linux-home-path", re.compile(r"(?<!\w)/" + r"home/")),
    ("windows-home-path", re.compile(r"\b[A-Za-z]:\\" + r"Users\\")),
)

_NON_EMPTY_ENV_ASSIGN_RE = re.compile(
    r"\b(GEMINI_"
    + r"API_KEY|GOOGLE_"
    + r"APPLICATION_CREDENTIALS)\s*[:=]\s*(\"[^\"]*\"|'[^']*'|[^\s#]+)"
)


def _load_env_denylist() -> list[str]:
    raw = os.environ.get("GUIDEVAULT_CLEANROOM_DENYLIST", "")
    return [term.strip() for term in raw.split(",") if term.strip()]


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        base = Path(dirpath)
        for filename in sorted(filenames):
            if filename == ".git":
                continue
            files.append(base / filename)
    return files


def scan_directory(root: Path, extra_denylist: Sequence[str] = ()) -> list[str]:
    """Scan a directory tree for secrets, ADC calls, home paths, DB blobs, and denylist terms."""
    violations: list[str] = []
    denylist_terms = [
        *[t.strip() for t in extra_denylist if t.strip()],
        *_load_env_denylist(),
    ]
    denylist_patterns = [
        (term, re.compile(re.escape(term), re.IGNORECASE)) for term in denylist_terms
    ]

    for file_path in _iter_repo_files(root):
        rel = file_path.relative_to(root).as_posix()
        name = file_path.name
        suffix = file_path.suffix.lower()

        if suffix in FORBIDDEN_DB_SUFFIXES:
            violations.append(f"{rel}: committed SQLite/DB artifact is forbidden")
            continue

        if (name == ".env" or name.startswith(".env.")) and name not in ALLOWED_ENV_FILENAMES:
            violations.append(f"{rel}: committed environment secret file is forbidden")
            continue

        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            violations.append(f"{rel}: unable to read file: {exc}")
            continue

        if b"\x00" in raw_bytes:
            continue

        text = raw_bytes.decode("utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in _TEXT_PATTERNS:
                if pattern.search(line):
                    violations.append(f"{rel}:{lineno}: clean-room rule '{rule_name}' matched")

            for env_match in _NON_EMPTY_ENV_ASSIGN_RE.finditer(line):
                assigned = env_match.group(2).strip().strip("\"'")
                if assigned:
                    violations.append(
                        f"{rel}:{lineno}: non-empty secret env assignment '{env_match.group(1)}'"
                    )

            for term, term_pattern in denylist_patterns:
                if term_pattern.search(line):
                    violations.append(f"{rel}:{lineno}: denylist term '{term}' matched")

    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for offline clean-room hygiene scanning."""
    parser = argparse.ArgumentParser(
        description="Scan repository for clean-room, secret, ADC, and binary DB violations."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (default: current working directory).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    root: Path = args.root.resolve()

    violations = scan_directory(root)
    if violations:
        for violation in violations:
            print(f"CLEANROOM_FAIL: {violation}", file=sys.stderr)
        return 1

    print("check_cleanroom: PASS (0 clean-room, secret, or binary DB violations)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
