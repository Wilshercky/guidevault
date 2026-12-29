"""M8 Red-Green TDD tests for v0.2.0 quickstarts, hero SVG, README, and release parity."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import guidevault
from guidevault import (
    CaseRunRecord,
    CheckEvaluator,
    CheckVerdict,
    DomainPackRegistry,
    GuidanceRuntime,
    init_vault,
    load_checks_spec,
    promote_review_note,
)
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


_BLOCKED_NETWORK_AUDIT_EVENTS: tuple[str, ...] = (
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "socket.sendto",
    "socket.sendmsg",
)

_CHILD_NETWORK_GUARD_SNIPPET = (
    "import socket, sys\n"
    f"_BLOCKED_NET_EVENTS = frozenset({_BLOCKED_NETWORK_AUDIT_EVENTS!r})\n"
    "def _blocked_network(*args, **kwargs):\n"
    "    raise RuntimeError('Outbound network calls are blocked in offline quickstart child.')\n"
    "socket.socket.connect = _blocked_network\n"
    "socket.create_connection = _blocked_network\n"
    "def _network_audit_hook(event, args):\n"
    "    if event in _BLOCKED_NET_EVENTS:\n"
    "        raise RuntimeError(f'Blocked network audit event in offline child: {event}')\n"
    "sys.addaudithook(_network_audit_hook)\n"
)


def _offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["UV_OFFLINE"] = "1"
    env["PIP_NO_INDEX"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    return env


def _run_script_direct(script_path: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    assert script_path.is_file(), f"Missing quickstart script: {script_path}"
    runner_code = (
        "import runpy\n"
        + _CHILD_NETWORK_GUARD_SNIPPET
        + f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", runner_code],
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
        + _CHILD_NETWORK_GUARD_SNIPPET
        + f"_BLOCKED = {blocked_prefixes!r}\n"
        + "class _FilteredFinder:\n"
        + "    def __init__(self, inner):\n"
        + "        self._inner = inner\n"
        + "    def find_spec(self, fullname, path=None, target=None):\n"
        + "        for prefix in _BLOCKED:\n"
        + "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        + "                return None\n"
        + "        return self._inner.find_spec(fullname, path, target)\n"
        + "    def __getattr__(self, name):\n"
        + "        return getattr(self._inner, name)\n"
        + "for mod_name in list(sys.modules):\n"
        + "    for prefix in _BLOCKED:\n"
        + "        if mod_name == prefix or mod_name.startswith(prefix + '.'):\n"
        + "            sys.modules.pop(mod_name, None)\n"
        + "sys.meta_path[:] = [_FilteredFinder(f) for f in sys.meta_path]\n"
        + f"runpy.run_path({str(script_path)!r}, run_name='__main__')\n"
    )
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", runner_code],
        cwd=str(cwd),
        env=_offline_env(),
        check=False,
        capture_output=True,
        text=True,
    )


def _load_example_module(module_name: str, script_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_hero_svg_adk_caption_avoids_stateless_and_mentions_session_state() -> None:
    svg_text = HERO_SVG_PATH.read_text(encoding="utf-8")
    assert "stateless" not in svg_text.lower()
    assert "session.state" in svg_text

    root = ET.fromstring(svg_text)  # noqa: S314
    ns = {"svg": "http://www.w3.org/2000/svg"}
    runtime_group = root.find(".//svg:g[@id='stage-runtime']", ns)
    assert runtime_group is not None, "Missing stage-runtime group in hero SVG"
    runtime_texts = ["".join(el.itertext()) for el in runtime_group.findall(".//svg:text", ns)]
    assert all("stateless" not in text.lower() for text in runtime_texts)
    assert any("session.state" in text for text in runtime_texts)


def test_readme_banner_links_fences_and_canonical_references() -> None:
    assert README_PATH.is_file()
    readme = README_PATH.read_text(encoding="utf-8")

    # 1. Gate 0B pre-public README has the private pre-release banner removed.
    assert "Private Pre-Release Notice" not in readme
    assert "not yet published to PyPI" not in readme
    assert "Keep repository visibility private" not in readme
    first_nonempty = [line for line in readme.splitlines() if line.strip()][:2]
    assert first_nonempty[0] == "# guidevault"
    assert "docs/assets/guidevault-architecture-hero.svg" in first_nonempty[1]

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


@pytest.mark.parametrize(
    ("bad_tax", "bad_total"),
    [
        ("NaN", "NaN"),
        (float("nan"), float("nan")),
        ("inf", "inf"),
        ("-inf", "-inf"),
        (True, False),
        (None, None),
        ("not-a-number", "216.0"),
        ("", "216.0"),
        (0.0, 200.0),
    ],
)
def test_custom_pack_oracle_rejects_non_finite_and_invalid_values(
    bad_tax: Any,
    bad_total: Any,
) -> None:
    cpq = _load_example_module("_gv_test_cpq_unit", EXAMPLES_DIR / "custom_pack_quickstart.py")
    runner = cpq.InvoiceTaxOracleRunner()
    record = CaseRunRecord(
        eval_id="compute_regional_invoice_tax__na_slice",
        invocation_id="inv_bad_oracle_val",
        params={"region": "NA", "currency": "USD", "subtotal": 200.0, "tax_rate": 0.08},
        user_prompt="Quote NA invoice.",
        tool_responses=(
            {
                "name": "quote_invoice",
                "response": {
                    "currency": "USD",
                    "subtotal": 200.0,
                    "tax": bad_tax,
                    "total": bad_total,
                },
            },
        ),
    )
    result = runner.evaluate(record, {"tool_name": "quote_invoice"})
    assert result.verdict is CheckVerdict.FAIL, (
        f"Expected FAIL for tax={bad_tax!r}, total={bad_total!r}, got {result}"
    )


def test_custom_pack_oracle_rejects_nan_via_guidance_runtime_and_evaluator(
    tmp_path: Path,
) -> None:
    cpq = _load_example_module("_gv_test_cpq_rt", EXAMPLES_DIR / "custom_pack_quickstart.py")
    registry = DomainPackRegistry(discover=False)
    registry.register(cpq.build_invoice_domain_pack())

    vault = tmp_path / "vault"
    init_vault(vault)
    note_path = vault / "inbox" / "invoice_tax_rule.md"
    note_path.write_text(cpq._REVIEW_NOTE_MD, encoding="utf-8")
    promote_review_note(
        vault,
        note_path,
        approved_by="sme_billing",
        note="Verify NaN rejection",
        registry=registry,
    )

    checks = load_checks_spec(vault, "compute_regional_invoice_tax")
    case = checks.cases[0]
    runtime = GuidanceRuntime(vault)
    with runtime.record(
        "inv_nan_case",
        eval_id=case.eval_id,
        params=case.params,
        user_prompt=case.user_prompt,
        domain="invoice_api",
    ) as rec:
        rec.inject_system_prompt("You are a billing assistant.")
        rec.record_tool_call("quote_invoice", {"subtotal": 200.0, "tax_rate": 0.08})
        rec.record_tool_result(
            "quote_invoice",
            {"currency": "USD", "subtotal": 200.0, "tax": "NaN", "total": "NaN"},
        )
        rec.record_final_response("Quoted invoice.")

    results = CheckEvaluator(registry=registry).evaluate_case(checks, rec.to_case_record())
    oracle_res = [r for r in results if r.kind == "invoice_api.tax_total_oracle"]
    assert len(oracle_res) == 1
    assert oracle_res[0].verdict is CheckVerdict.FAIL


@pytest.mark.parametrize("oversized", [10**400, -(10**400)], ids=["pos_10e400", "neg_10e400"])
def test_custom_pack_parse_and_oracle_reject_oversized_int(oversized: int) -> None:
    cpq = _load_example_module("_gv_test_cpq_n7_unit", EXAMPLES_DIR / "custom_pack_quickstart.py")
    assert cpq._parse_finite_number(oversized) is None

    runner = cpq.InvoiceTaxOracleRunner()
    record = CaseRunRecord(
        eval_id="compute_regional_invoice_tax__na_slice",
        invocation_id="inv_oversized_int",
        params={"region": "NA", "currency": "USD", "subtotal": 200.0, "tax_rate": 0.08},
        user_prompt="Quote NA invoice.",
        tool_responses=(
            {
                "name": "quote_invoice",
                "response": {
                    "currency": "USD",
                    "subtotal": 200.0,
                    "tax": oversized,
                    "total": oversized,
                },
            },
        ),
    )
    result = runner.evaluate(record, {"tool_name": "quote_invoice"})
    assert result.verdict is CheckVerdict.FAIL


@pytest.mark.parametrize("oversized", [10**400, -(10**400)], ids=["pos_10e400", "neg_10e400"])
def test_custom_pack_oracle_rejects_oversized_int_via_guidance_runtime_and_evaluator(
    tmp_path: Path,
    oversized: int,
) -> None:
    cpq = _load_example_module("_gv_test_cpq_n7_rt", EXAMPLES_DIR / "custom_pack_quickstart.py")
    registry = DomainPackRegistry(discover=False)
    registry.register(cpq.build_invoice_domain_pack())

    vault = tmp_path / "vault"
    init_vault(vault)
    note_path = vault / "inbox" / "invoice_tax_rule.md"
    note_path.write_text(cpq._REVIEW_NOTE_MD, encoding="utf-8")
    promote_review_note(
        vault,
        note_path,
        approved_by="sme_billing",
        note="Verify oversized int rejection",
        registry=registry,
    )

    checks = load_checks_spec(vault, "compute_regional_invoice_tax")
    case = checks.cases[0]
    runtime = GuidanceRuntime(vault)
    with runtime.record(
        "inv_oversized_int_case",
        eval_id=case.eval_id,
        params=case.params,
        user_prompt=case.user_prompt,
        domain="invoice_api",
    ) as rec:
        rec.inject_system_prompt("You are a billing assistant.")
        rec.record_tool_call("quote_invoice", {"subtotal": 200.0, "tax_rate": 0.08})
        rec.record_tool_result(
            "quote_invoice",
            {"currency": "USD", "subtotal": 200.0, "tax": oversized, "total": oversized},
        )
        rec.record_final_response("Quoted invoice.")

    results = CheckEvaluator(registry=registry).evaluate_case(checks, rec.to_case_record())
    oracle_res = [r for r in results if r.kind == "invoice_api.tax_total_oracle"]
    assert len(oracle_res) == 1
    assert oracle_res[0].verdict is CheckVerdict.FAIL
    assert oracle_res[0].verdict is not CheckVerdict.ERROR


@pytest.mark.parametrize(
    ("tax_val", "total_val", "expected_field"),
    [
        (10**4300, 216.0, "tax"),
        (16.0, 10**4300, "total"),
        (-(10**4300), 216.0, "tax"),
        (16.0, -(10**4300), "total"),
    ],
    ids=[
        "pos_10e4300_tax",
        "pos_10e4300_total",
        "neg_10e4300_tax",
        "neg_10e4300_total",
    ],
)
def test_custom_pack_oracle_rejects_4301_digit_int_direct(
    tax_val: Any,
    total_val: Any,
    expected_field: str,
) -> None:
    cpq = _load_example_module(
        "_gv_test_cpq_n7_4301_unit",
        EXAMPLES_DIR / "custom_pack_quickstart.py",
    )
    bad_val = tax_val if expected_field == "tax" else total_val
    assert cpq._parse_finite_number(bad_val) is None

    runner = cpq.InvoiceTaxOracleRunner()
    record = CaseRunRecord(
        eval_id="compute_regional_invoice_tax__na_slice",
        invocation_id="inv_4301_digit_int",
        params={"region": "NA", "currency": "USD", "subtotal": 200.0, "tax_rate": 0.08},
        user_prompt="Quote NA invoice.",
        tool_responses=(
            {
                "name": "quote_invoice",
                "response": {
                    "currency": "USD",
                    "subtotal": 200.0,
                    "tax": tax_val,
                    "total": total_val,
                },
            },
        ),
    )
    result = runner.evaluate(record, {"tool_name": "quote_invoice"})
    assert result.verdict is CheckVerdict.FAIL
    assert expected_field in result.message


@pytest.mark.parametrize(
    ("tax_val", "total_val", "expected_field"),
    [
        (10**4300, 216.0, "tax"),
        (16.0, 10**4300, "total"),
        (-(10**4300), 216.0, "tax"),
        (16.0, -(10**4300), "total"),
    ],
    ids=[
        "pos_10e4300_tax",
        "pos_10e4300_total",
        "neg_10e4300_tax",
        "neg_10e4300_total",
    ],
)
def test_custom_pack_oracle_rejects_4301_digit_int_via_guidance_runtime_and_evaluator(
    tmp_path: Path,
    tax_val: Any,
    total_val: Any,
    expected_field: str,
) -> None:
    cpq = _load_example_module(
        "_gv_test_cpq_n7_4301_rt",
        EXAMPLES_DIR / "custom_pack_quickstart.py",
    )
    registry = DomainPackRegistry(discover=False)
    registry.register(cpq.build_invoice_domain_pack())

    vault = tmp_path / "vault"
    init_vault(vault)
    note_path = vault / "inbox" / "invoice_tax_rule.md"
    note_path.write_text(cpq._REVIEW_NOTE_MD, encoding="utf-8")
    promote_review_note(
        vault,
        note_path,
        approved_by="sme_billing",
        note="Verify 4301-digit int formatting-safe rejection",
        registry=registry,
    )

    checks = load_checks_spec(vault, "compute_regional_invoice_tax")
    case = checks.cases[0]
    runtime = GuidanceRuntime(vault)
    with runtime.record(
        "inv_4301_digit_int_case",
        eval_id=case.eval_id,
        params=case.params,
        user_prompt=case.user_prompt,
        domain="invoice_api",
    ) as rec:
        rec.inject_system_prompt("You are a billing assistant.")
        rec.record_tool_call("quote_invoice", {"subtotal": 200.0, "tax_rate": 0.08})
        rec.record_tool_result(
            "quote_invoice",
            {"currency": "USD", "subtotal": 200.0, "tax": tax_val, "total": total_val},
        )
        rec.record_final_response("Quoted invoice.")

    results = CheckEvaluator(registry=registry).evaluate_case(checks, rec.to_case_record())
    oracle_res = [r for r in results if r.kind == "invoice_api.tax_total_oracle"]
    assert len(oracle_res) == 1
    assert oracle_res[0].verdict is CheckVerdict.FAIL
    assert oracle_res[0].verdict is not CheckVerdict.ERROR
    assert expected_field in oracle_res[0].message


@pytest.mark.skipif(
    not has_tiergate(),
    reason="requires installed tiergate to verify broken submodule error propagation",
)
def test_broken_tiergate_submodule_raises_instead_of_skipping(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    init_vault(vault)
    runtime = GuidanceRuntime(vault)

    prq = _load_example_module("_gv_test_prq_n4", EXAMPLES_DIR / "python_runtime_quickstart.py")
    with (
        patch.dict(sys.modules, {"tiergate.guard": None}),
        pytest.raises(ModuleNotFoundError),
    ):
        prq._run_optional_tiergate_pairing(runtime)

    if has_mcp():
        mgq = _load_example_module("_gv_test_mgq_n4", EXAMPLES_DIR / "mcp_guidance_quickstart.py")
        with (
            patch.dict(sys.modules, {"tiergate.adapters.mcp": None}),
            pytest.raises(ModuleNotFoundError),
        ):
            asyncio.run(mgq._run_optional_tiergate_mcp_pairing(runtime))


def test_quickstart_child_subprocesses_enforce_socket_and_audit_network_guards(
    tmp_path: Path,
) -> None:
    probe = tmp_path / "net_probe.py"
    probe.write_text(
        "import socket\n"
        "assert socket.socket.connect.__name__ == '_blocked_network', socket.socket.connect\n"
        "assert socket.create_connection.__name__ == '_blocked_network', socket.create_connection\n"
        "for label, fn in (\n"
        "    ('connect', lambda: socket.socket().connect(('127.0.0.1', 9))),\n"
        "    ('create_connection', lambda: socket.create_connection(('127.0.0.1', 9))),\n"
        "    ('getaddrinfo', lambda: socket.getaddrinfo('example.com', 80)),\n"
        "    ('sendto', lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto("
        "b'x', ('127.0.0.1', 9))),\n"
        "):\n"
        "    try:\n"
        "        fn()\n"
        "    except RuntimeError as exc:\n"
        "        assert 'Blocked' in str(exc) or 'blocked' in str(exc), f'{label}: {exc}'\n"
        "    else:\n"
        "        raise AssertionError(f'{label} was not blocked')\n"
        "print('CHILD_NET_GUARD_OK')\n",
        encoding="utf-8",
    )

    res_direct = _run_script_direct(probe, cwd=tmp_path)
    assert res_direct.returncode == 0, f"stdout:\n{res_direct.stdout}\nstderr:\n{res_direct.stderr}"
    assert "CHILD_NET_GUARD_OK" in res_direct.stdout

    res_blocked = _run_script_with_blocked_modules(
        probe,
        cwd=tmp_path,
        blocked_prefixes=("tiergate",),
    )
    assert res_blocked.returncode == 0, (
        f"stdout:\n{res_blocked.stdout}\nstderr:\n{res_blocked.stderr}"
    )
    assert "CHILD_NET_GUARD_OK" in res_blocked.stdout
