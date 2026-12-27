"""Tests for the offline clean-room hygiene scanner."""

from __future__ import annotations

from pathlib import Path

from scripts.check_cleanroom import scan_directory

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_live_repo_passes_cleanroom_scan() -> None:
    assert scan_directory(REPO_ROOT) == []


def test_flags_api_key_pattern(tmp_path: Path) -> None:
    fake_key = "AI" + "za" + ("A" * 35)
    (tmp_path / "leak.txt").write_text(f"token = '{fake_key}'\n", encoding="utf-8")
    violations = scan_directory(tmp_path)
    assert any("google-api-key" in v for v in violations)


def test_flags_non_empty_secret_env_assignment(tmp_path: Path) -> None:
    env_line = "GEMINI_" + "API_KEY=synthetic_secret_value\n"
    (tmp_path / "config.sh").write_text(env_line, encoding="utf-8")
    violations = scan_directory(tmp_path)
    assert any("non-empty secret env assignment" in v for v in violations)


def test_allows_empty_gemini_api_key_assignment(tmp_path: Path) -> None:
    env_line = "GEMINI_" + 'API_KEY: ""\n'
    (tmp_path / "ci.yml").write_text(env_line, encoding="utf-8")
    assert scan_directory(tmp_path) == []


def test_flags_absolute_home_path(tmp_path: Path) -> None:
    home_path = "/" + "Users/" + "alice/workspace/project"
    (tmp_path / "notes.md").write_text(f"path: {home_path}\n", encoding="utf-8")
    violations = scan_directory(tmp_path)
    assert any("macos-home-path" in v for v in violations)


def test_flags_committed_sqlite_and_env_files(tmp_path: Path) -> None:
    (tmp_path / "fixture.sqlite").write_bytes(b"SQLite format 3\x00")
    (tmp_path / ".env").write_text("FOO=bar\n", encoding="utf-8")
    violations = scan_directory(tmp_path)
    assert any("fixture.sqlite" in v for v in violations)
    assert any(".env" in v for v in violations)


def test_flags_vertex_adc_calls(tmp_path: Path) -> None:
    snippet = "vertex" + "ai.init(project='demo')\n"
    (tmp_path / "client.py").write_text(snippet, encoding="utf-8")
    violations = scan_directory(tmp_path)
    assert any("vertex-init" in v for v in violations)


def test_flags_extra_denylist_terms(tmp_path: Path) -> None:
    term = "Forbidden" + "VendorName"
    (tmp_path / "doc.md").write_text(f"Mentions {term.lower()} inside docs.\n", encoding="utf-8")
    violations = scan_directory(tmp_path, extra_denylist=(term,))
    assert any("denylist term" in v for v in violations)
