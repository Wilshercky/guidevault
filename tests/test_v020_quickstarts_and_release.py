"""M8 Red-Green TDD tests for v0.2.0 quickstarts, hero SVG, README, and release parity."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import guidevault
from tests._optional_deps import has_google_adk, has_mcp, has_sqlglot, has_tiergate

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
HERO_SVG_PATH = REPO_ROOT / "docs" / "assets" / "guidevault-architecture-hero.svg"
README_PATH = REPO_ROOT / "README.md"
AUDIT_PATH = REPO_ROOT / "docs" / "audit-v0.2.0.md"

_GLOSSARY_TERMS: tuple[str, ...] = (
    "Guidance Vault",
    "Guidance Card",
    "World Fact",
    "Incident Retro",
    "Approval Record",
    "Review Note",
    "Property Invariant",
    "Dynamic Oracle",
    "Domain Pack",
    "Sweep Profile",
    "Guidance Runtime",
)

_QUICKSTART_FILES: tuple[str, ...] = (
    "examples/python_runtime_quickstart.py",
    "examples/mcp_guidance_quickstart.py",
    "examples/adk_tiergate_quickstart.py",
    "examples/custom_pack_quickstart.py",
)

_HOST_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!\w)/" + r"Users/"),
    re.compile(r"(?<!\w)/" + r"home/"),
    re.compile(r"\b[A-Za-z]:\\" + r"Users\\"),
)

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def _offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["UV_OFFLINE"] = "1"
    env["PIP_NO_INDEX"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    return env


def _run_script_direct(script_path: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    assert script_path.is_file(), f"Missing quickstart script: {script_path}"
    return subprocess.run(  # noqa: S603
        [sys.executable, str(script_path)],
        cwd=str(cwd),
        env=_offline_env(),
        check=False,
        capture_output=True,
        text=True,
    )


def _run_script_with_blocked_modules(
    script_path: Path,
    cwd: Path,
    blocked_prefixes: tuple[str, ...],
) -> subprocess.CompletedProcess[str]:
    assert script_path.is_file(), f"Missing quickstart script: {script_path}"
    runner_code = (
        "import runpy, sys\n"
        f"_BLOCKED = {blocked_prefixes!r}\n"
        "class _BlockFinder:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        for prefix in _BLOCKED:\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ModuleNotFoundError(f'Blocked optional module: {fullname}')\n"
        "        return None\n"
        "for mod_name in list(sys.modules):\n"
        "    for prefix in _BLOCKED:\n"
        "        if mod_name == prefix or mod_name.startswith(prefix + '.'):\n"
        "            sys.modules.pop(mod_name, None)\n"
        "sys.meta_path.insert(0, _BlockFinder())\n"
        f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", runner_code],
        cwd=str(cwd),
        env=_offline_env(),
        check=False,
        capture_output=True,
        text=True,
    )


def test_python_runtime_quickstart_standalone_without_tiergate(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "python_runtime_quickstart.py"
    proc = _run_script_with_blocked_modules(
        script,
        cwd=tmp_path,
        blocked_prefixes=("tiergate", "google", "mcp", "sqlglot"),
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "eval --target" in proc.stdout.lower()
    assert "tiergate" in proc.stdout.lower()
    assert "skip" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not has_tiergate(),
    reason="requires optional dev companion tiergate for paired ToolGuard section",
)
def test_python_runtime_quickstart_paired_with_tiergate(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "python_runtime_quickstart.py"
    proc = _run_script_direct(script, cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "eval --target" in proc.stdout.lower()
    assert "toolguard" in proc.stdout.lower()
    assert "paired" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not has_mcp(),
    reason="requires optional extra guidevault[mcp]",
)
def test_mcp_guidance_quickstart_standalone_without_tiergate(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "mcp_guidance_quickstart.py"
    proc = _run_script_with_blocked_modules(
        script,
        cwd=tmp_path,
        blocked_prefixes=("tiergate", "google", "sqlglot"),
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "guidevault://cards" in proc.stdout
    assert "guidevault_guidance" in proc.stdout
    assert "skip" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not (has_mcp() and has_tiergate()),
    reason="requires optional extra guidevault[mcp] and dev companion tiergate",
)
def test_mcp_guidance_quickstart_paired_with_tiergate(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "mcp_guidance_quickstart.py"
    proc = _run_script_direct(script, cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "guidevault://cards" in proc.stdout
    assert "tiergatemcpgate" in proc.stdout.lower()
    assert "paired" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    not (has_google_adk() and has_sqlglot() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] and dev companion tiergate",
)
def test_adk_tiergate_quickstart_offline_perturbed_seed(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "adk_tiergate_quickstart.py"
    proc = _run_script_direct(script, cwd=tmp_path)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "guidevaultadkplugin" in proc.stdout.lower()
    assert "tiergateadkplugin" in proc.stdout.lower()
    assert "perturbed" in proc.stdout.lower()
    assert list(tmp_path.iterdir()) == []


def test_custom_pack_quickstart_core_only(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "custom_pack_quickstart.py"
    proc_blocked = _run_script_with_blocked_modules(
        script,
        cwd=tmp_path,
        blocked_prefixes=("tiergate", "google", "mcp", "sqlglot"),
    )
    assert proc_blocked.returncode == 0, (
        f"stdout:\n{proc_blocked.stdout}\nstderr:\n{proc_blocked.stderr}"
    )
    assert "domainpackregistry" in proc_blocked.stdout.lower()
    assert "pass" in proc_blocked.stdout.lower()
    assert list(tmp_path.iterdir()) == []

    proc_direct = _run_script_direct(script, cwd=tmp_path)
    assert proc_direct.returncode == 0, (
        f"stdout:\n{proc_direct.stdout}\nstderr:\n{proc_direct.stderr}"
    )
    assert list(tmp_path.iterdir()) == []


def test_hero_svg_exists_valid_cleanroom_and_self_contained() -> None:
    assert HERO_SVG_PATH.is_file(), f"Missing hero SVG: {HERO_SVG_PATH}"
    svg_text = HERO_SVG_PATH.read_text(encoding="utf-8")

    lowered = svg_text.lower()
    assert "<!doctype" not in lowered
    assert "<!entity" not in lowered
    root = ET.fromstring(svg_text)  # noqa: S314
    assert root.tag.endswith("svg")
    assert "<script" not in lowered
    assert "@import" not in lowered
    assert "javascript:" not in lowered

    # Strip the standard W3C SVG XML namespace URL and forbid any external URLs.
    stripped_urls = svg_text.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped_urls.lower()
    assert "https://" not in stripped_urls.lower()

    for pattern in _HOST_PATH_PATTERNS:
        assert pattern.search(svg_text) is None, f"Host path matched in SVG: {pattern.pattern}"
    assert "\u2014" not in svg_text, "Em dash forbidden in SVG"
    assert "\u2013" not in svg_text, "En dash forbidden in SVG"

    for required_label in (
        "Guidance Vault",
        "SHA-256",
        "Guidance Runtime",
        "Python",
        "MCP",
        "ADK",
        "Dynamic Oracle",
    ):
        assert required_label in svg_text, f"Missing label {required_label!r} in hero SVG"


def test_readme_banner_links_fences_and_canonical_references() -> None:
    assert README_PATH.is_file()
    readme = README_PATH.read_text(encoding="utf-8")

    # 1. Retain private pre-release banner intact near the top (removed only in Gate 0B).
    top_section = "\n".join(readme.splitlines()[:12])
    assert "Private Pre-Release Notice" in top_section
    assert "private" in top_section.lower()
    assert "v0.2.0" in top_section
    assert "not yet published to PyPI" in top_section

    # 2. Zero em/en dashes and zero host paths.
    assert "\u2014" not in readme, "Em dash forbidden in README.md"
    assert "\u2013" not in readme, "En dash forbidden in README.md"
    for pattern in _HOST_PATH_PATTERNS:
        assert pattern.search(readme) is None, f"Host path matched in README.md: {pattern.pattern}"

    # 3. CommonMark code fences must be balanced and valid.
    open_char: str | None = None
    open_len = 0
    non_code_lines: list[str] = []
    for lineno, line in enumerate(readme.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if match:
            marker = match.group(1)
            rest = match.group(2).strip()
            if open_char is None:
                # Opening backtick fence info string cannot contain backticks.
                if marker[0] == "`":
                    assert "`" not in rest, f"Invalid CommonMark info string at line {lineno}"
                open_char = marker[0]
                open_len = len(marker)
            elif marker[0] == open_char and len(marker) >= open_len and rest == "":
                open_char = None
                open_len = 0
            continue
        if open_char is None:
            non_code_lines.append(line)
    assert open_char is None, "Unclosed CommonMark code fence in README.md"

    # 4. Every relative Markdown link resolves to an existing tracked path.
    prose_body = "\n".join(non_code_lines)
    relative_links = 0
    for match in _LINK_RE.finditer(prose_body):
        raw_target = match.group(1).strip()
        if raw_target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_path = raw_target.split("#", maxsplit=1)[0]
        if not target_path:
            continue
        resolved = (REPO_ROOT / target_path).resolve()
        assert resolved.is_relative_to(REPO_ROOT.resolve()), f"Link escapes repo: {raw_target}"
        assert resolved.exists(), f"Broken relative link in README.md: {raw_target}"
        relative_links += 1
    assert relative_links >= 10, f"Expected >=10 relative links in README.md, got {relative_links}"

    # 5. Required references: hero SVG, all 4 quickstarts, 11 glossary terms, ADRs 0001-0005,
    #    v0.2.0 spec, and v0.2.0 audit.
    assert "docs/assets/guidevault-architecture-hero.svg" in readme
    for qs in _QUICKSTART_FILES:
        assert qs in readme, f"Missing quickstart reference in README.md: {qs}"
    for term in _GLOSSARY_TERMS:
        assert term in readme, f"Missing canonical glossary term in README.md: {term}"
    for adr_num in ("0001", "0002", "0003", "0004", "0005"):
        assert f"ADR-{adr_num}" in readme, f"Missing ADR-{adr_num} reference in README.md"
    assert "docs/specs/v0.2.0-runtime-mcp-public-launch.md" in readme
    assert "docs/audit-v0.2.0.md" in readme


def test_version_020_parity_across_pyproject_init_and_audit() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.0"
    assert guidevault.__version__ == "0.2.0"

    assert AUDIT_PATH.is_file(), f"Missing audit doc: {AUDIT_PATH}"
    audit_text = AUDIT_PATH.read_text(encoding="utf-8")
    assert "0.2.0" in audit_text
    assert "PRIVATE" in audit_text
    assert "Gate 0A" in audit_text
    assert "Gate 0B" in audit_text
    assert "$0.50" in audit_text
    assert "\u2014" not in audit_text, "Em dash forbidden in docs/audit-v0.2.0.md"
    assert "\u2013" not in audit_text, "En dash forbidden in docs/audit-v0.2.0.md"
    for pattern in _HOST_PATH_PATTERNS:
        assert pattern.search(audit_text) is None, (
            f"Host path matched in docs/audit-v0.2.0.md: {pattern.pattern}"
        )
