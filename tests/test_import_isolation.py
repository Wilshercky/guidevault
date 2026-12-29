"""Tests for AST import-isolation and dependency lockfile gates."""

from __future__ import annotations

from pathlib import Path

from scripts.check_imports import check_lockfile, check_source_tree

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_core_file(root: Path, rel_path: str, content: str) -> None:
    target = root / "src" / "guidevault" / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_live_repo_passes_import_and_lockfile_checks() -> None:
    assert check_source_tree(REPO_ROOT) == []
    assert check_lockfile(REPO_ROOT / "pyproject.toml", REPO_ROOT / "uv.lock") == []


def test_rejects_static_sqlglot_import(tmp_path: Path) -> None:
    _make_core_file(tmp_path, "bad.py", "import sqlglot\n")
    violations = check_source_tree(tmp_path)
    assert any("sqlglot" in v for v in violations)


def test_rejects_static_sqlite3_import(tmp_path: Path) -> None:
    _make_core_file(tmp_path, "bad.py", "import sqlite3\n")
    violations = check_source_tree(tmp_path)
    assert any("sqlite3" in v for v in violations)


def test_rejects_absolute_packs_import(tmp_path: Path) -> None:
    _make_core_file(tmp_path, "bad.py", "from guidevault.packs.text2sql import get_domain_pack\n")
    violations = check_source_tree(tmp_path)
    assert any("guidevault.packs" in v for v in violations)


def test_rejects_relative_packs_imports(tmp_path: Path) -> None:
    _make_core_file(tmp_path, "bad_a.py", "from .packs import text2sql\n")
    _make_core_file(tmp_path, "bad_b.py", "from . import packs\n")
    violations = check_source_tree(tmp_path)
    assert len(violations) >= 2
    assert all("guidevault.packs" in v for v in violations)


def test_rejects_dynamic_import_module(tmp_path: Path) -> None:
    _make_core_file(
        tmp_path,
        "bad.py",
        "import importlib\nmod = importlib.import_module('sqlglot')\n",
    )
    violations = check_source_tree(tmp_path)
    assert any("sqlglot" in v for v in violations)


def test_allows_imports_inside_packs_directory(tmp_path: Path) -> None:
    _make_core_file(tmp_path, "__init__.py", "__version__ = '0.2.0'\n")
    _make_core_file(tmp_path, "packs/text2sql/__init__.py", "import sqlite3\nimport sqlglot\n")
    assert check_source_tree(tmp_path) == []


def test_rejects_all_forbidden_core_framework_and_pack_imports(tmp_path: Path) -> None:
    for idx, stmt in enumerate(
        (
            "import google.adk\n",
            "from google.adk.apps import App\n",
            "from google.genai import types\n",
            "import tiergate\n",
            "import mcp\n",
            "import importlib\nimportlib.import_module('google.adk.runners')\n",
            "import importlib\nimportlib.import_module('tiergate.policies')\n",
            "__import__('mcp')\n",
        )
    ):
        _make_core_file(tmp_path, f"bad_{idx}.py", stmt)
    violations = check_source_tree(tmp_path)
    assert len(violations) >= 8
    for expected in ("google.adk", "google.genai", "tiergate", "mcp"):
        assert any(expected in v for v in violations), f"Missing violation for {expected}"


def test_adapter_boundary_isolation_rules(tmp_path: Path) -> None:
    # Valid adapter boundaries pass cleanly
    _make_core_file(tmp_path, "__init__.py", "__version__ = '0.2.0'\n")
    _make_core_file(tmp_path, "adapters/__init__.py", "__all__: list[str] = []\n")
    _make_core_file(
        tmp_path,
        "adapters/adk.py",
        "from google.adk.apps import App\nfrom google.genai import types\n",
    )
    _make_core_file(tmp_path, "adapters/mcp.py", "import mcp\n")
    assert check_source_tree(tmp_path) == []

    # adapters/adk.py forbids tiergate, mcp, sqlglot, sqlite3, guidevault.packs
    _make_core_file(
        tmp_path,
        "adapters/adk.py",
        (
            "import tiergate\n"
            "import mcp\n"
            "import sqlglot\n"
            "import sqlite3\n"
            "from ..packs import text2sql\n"
        ),
    )
    adk_violations = check_source_tree(tmp_path)
    for forbidden in ("tiergate", "mcp", "sqlglot", "sqlite3", "guidevault.packs"):
        assert any(forbidden in v for v in adk_violations), (
            f"Expected adapters/adk.py violation for {forbidden}, got {adk_violations}"
        )

    # adapters/mcp.py forbids google.adk, google.genai, tiergate, sqlglot, sqlite3, guidevault.packs
    _make_core_file(tmp_path, "adapters/adk.py", "from google.adk.apps import App\n")
    _make_core_file(
        tmp_path,
        "adapters/mcp.py",
        (
            "import google.adk\n"
            "from google.genai import types\n"
            "import tiergate\n"
            "import sqlglot\n"
            "import sqlite3\n"
            "import guidevault.packs\n"
        ),
    )
    mcp_violations = check_source_tree(tmp_path)
    for forbidden in (
        "google.adk",
        "google.genai",
        "tiergate",
        "sqlglot",
        "sqlite3",
        "guidevault.packs",
    ):
        assert any(forbidden in v for v in mcp_violations), (
            f"Expected adapters/mcp.py violation for {forbidden}, got {mcp_violations}"
        )

    # adapters/__init__.py forbids eager imports of optional deps or concrete adapters
    _make_core_file(tmp_path, "adapters/mcp.py", "import mcp\n")
    _make_core_file(
        tmp_path,
        "adapters/__init__.py",
        "from . import adk\nimport mcp\nimport google.adk\n",
    )
    init_violations = check_source_tree(tmp_path)
    assert len(init_violations) >= 3


def test_rejects_forbidden_core_packages_in_pyproject_dependencies(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    lockfile = tmp_path / "uv.lock"
    pyproject.write_text(
        "[project]\n"
        'name = "guidevault"\n'
        'dependencies = ["pydantic>=2.12,<3", "google-adk>=2.17", "google-genai>=1.0", '
        '"tiergate>=0.5.0", "mcp>=1.25", "sqlglot>=25.0"]\n',
        encoding="utf-8",
    )
    lockfile.write_text('version = 1\n[[package]]\nname = "pydantic"\n', encoding="utf-8")
    violations = check_lockfile(pyproject, lockfile)
    for pkg in ("google-adk", "google-genai", "tiergate", "mcp", "sqlglot"):
        assert any(pkg in v for v in violations), f"Missing core dep violation for {pkg}"


def test_b1_rejects_aliased_fromlist_level_and_constant_dynamic_imports(tmp_path: Path) -> None:
    # 1. Aliased import_module in core
    _make_core_file(
        tmp_path,
        "core_alias_from.py",
        'from importlib import import_module as load\nload("mcp")\n',
    )
    # 2. Aliased importlib module in core
    _make_core_file(
        tmp_path,
        "core_alias_mod.py",
        'import importlib as il\nil.import_module("mcp")\n',
    )
    # 3. Aliased builtins.__import__ and from builtins import __import__ as imp
    _make_core_file(
        tmp_path,
        "core_builtins_mod.py",
        'import builtins as b\nb.__import__("mcp")\n',
    )
    _make_core_file(
        tmp_path,
        "core_builtins_from.py",
        'from builtins import __import__ as imp\nimp("tiergate")\n',
    )
    # 4. __import__ with fromlist targeting google.adk
    _make_core_file(
        tmp_path,
        "core_dunder_fromlist.py",
        '__import__("google", fromlist=["adk"])\n',
    )
    # 5. __import__ with relative level and fromlist targeting guidevault.packs.text2sql
    _make_core_file(
        tmp_path,
        "core_dunder_level.py",
        '__import__("packs", globals(), locals(), ["text2sql"], 1)\n',
    )
    # 6. Local/module string constant bound target
    _make_core_file(
        tmp_path,
        "core_const_target.py",
        'import importlib\ntarget = "mcp"\nimportlib.import_module(target)\n',
    )
    # 7. Aliased import_module in adapters/__init__.py
    _make_core_file(
        tmp_path,
        "adapters/__init__.py",
        'from importlib import import_module as load\nload("google.adk")\n',
    )
    # 8. Cross-sibling adapter imports in adapters/adk.py and adapters/mcp.py
    _make_core_file(tmp_path, "adapters/adk.py", "from . import mcp\n")
    _make_core_file(tmp_path, "adapters/mcp.py", "from . import adk\n")

    violations = check_source_tree(tmp_path)
    expected_files = (
        "core_alias_from.py",
        "core_alias_mod.py",
        "core_builtins_mod.py",
        "core_builtins_from.py",
        "core_dunder_fromlist.py",
        "core_dunder_level.py",
        "core_const_target.py",
        "adapters/__init__.py",
        "adapters/adk.py",
        "adapters/mcp.py",
    )
    for rel_name in expected_files:
        assert any(rel_name in v for v in violations), (
            f"Expected violation for {rel_name}, got: {violations}"
        )


def test_b2_rejects_build_requires_spaced_eval_extra_and_lockfile_edges(tmp_path: Path) -> None:
    # 1. [build-system].requires containing forbidden eval package (pandas)
    pp1 = tmp_path / "pp1.toml"
    lf_ok = tmp_path / "lf_ok.lock"
    pp1.write_text(
        '[build-system]\nrequires = ["hatchling", "pandas>=2.0"]\n'
        '[project]\nname = "guidevault"\ndependencies = ["pydantic>=2.12,<3"]\n',
        encoding="utf-8",
    )
    lf_ok.write_text('version = 1\n[[package]]\nname = "pydantic"\n', encoding="utf-8")
    v1 = check_lockfile(pp1, lf_ok)
    assert any("build-system.requires" in v and "pandas" in v for v in v1), v1

    # 2. Spaced google-adk [eval] in [dependency-groups].dev (and underscore variant)
    pp2 = tmp_path / "pp2.toml"
    pp2.write_text(
        '[project]\nname = "guidevault"\ndependencies = ["pydantic>=2.12,<3"]\n'
        '[dependency-groups]\ndev = ["google-adk [eval]>=2.17", "google_adk [ eval ] >= 2.17"]\n',
        encoding="utf-8",
    )
    v2 = check_lockfile(pp2, lf_ok)
    assert len(v2) >= 2, v2
    assert all("google-adk[eval]" in v for v in v2), v2

    # 3. Synthetic uv.lock dependency edge requesting google-adk extra = ["eval"]
    pp_ok = tmp_path / "pp_ok.toml"
    pp_ok.write_text(
        '[project]\nname = "guidevault"\ndependencies = ["pydantic>=2.12,<3"]\n',
        encoding="utf-8",
    )
    lf_edge = tmp_path / "lf_edge.lock"
    lf_edge.write_text(
        "version = 1\n"
        "[[package]]\n"
        'name = "guidevault"\n'
        "dependencies = [\n"
        '    { name = "google-adk", extra = ["eval"] },\n'
        "]\n"
        "[package.dev-dependencies]\n"
        'dev = [{ name = "google_adk", extras = ["eval"] }]\n',
        encoding="utf-8",
    )
    v3 = check_lockfile(pp_ok, lf_edge)
    assert len(v3) >= 2, v3
    assert all("google-adk[eval]" in v for v in v3), v3


def test_rejects_sqlglot_in_core_dependencies(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    lockfile = tmp_path / "uv.lock"
    pyproject.write_text(
        '[project]\nname = "guidevault"\ndependencies = ["sqlglot>=25.0"]\n',
        encoding="utf-8",
    )
    lockfile.write_text('version = 1\n[[package]]\nname = "pydantic"\n', encoding="utf-8")
    violations = check_lockfile(pyproject, lockfile)
    assert any("sqlglot" in v for v in violations)


def test_rejects_eval_extra_package_in_uv_lock(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    lockfile = tmp_path / "uv.lock"
    pyproject.write_text(
        '[project]\nname = "guidevault"\ndependencies = ["pydantic>=2.12"]\n',
        encoding="utf-8",
    )
    lockfile.write_text(
        'version = 1\n[[package]]\nname = "google-cloud-aiplatform"\n'
        '[[package]]\nname = "pandas"\n',
        encoding="utf-8",
    )
    violations = check_lockfile(pyproject, lockfile)
    assert any("google-cloud-aiplatform" in v for v in violations)
    assert any("pandas" in v for v in violations)


def test_text2sql_pack_fails_closed_without_sqlglot_and_never_eagerly_imports_adk() -> None:
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("sqlglot") is None:
        code = (
            "import sys, guidevault\n"
            "assert 'google.adk' not in sys.modules\n"
            "from guidevault.registry import DomainPackRegistry\n"
            "from guidevault.errors import MissingDomainPackError\n"
            "reg = DomainPackRegistry(discover=True)\n"
            "try:\n"
            "    reg.get_pack('text2sql')\n"
            "    raise AssertionError('Expected MissingDomainPackError')\n"
            "except MissingDomainPackError as exc:\n"
            "    assert exc.code == 'MISSING_DOMAIN_PACK'\n"
        )
    else:
        code = (
            "import sys, guidevault\n"
            "assert 'google.adk' not in sys.modules\n"
            "from guidevault.packs.text2sql import get_domain_pack\n"
            "pack = get_domain_pack()\n"
            "assert pack.name == 'text2sql'\n"
            "assert len(pack.invariant_checkers) == 8\n"
            "assert 'google.adk' not in sys.modules\n"
        )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_n5_dynamic_import_ifexp_ternary_branch_union(tmp_path: Path) -> None:
    # 1. Forbidden ternary arm in then-branch -> rejected
    _make_core_file(
        tmp_path,
        "bad_ifexp_then.py",
        "import importlib\ndef f(use_sdk: bool) -> object:\n"
        '    return importlib.import_module("mcp" if use_sdk else "math")\n',
    )
    # 2. Forbidden ternary arm in else-branch -> rejected
    _make_core_file(
        tmp_path,
        "bad_ifexp_else.py",
        "import importlib\ndef f(use_sdk: bool) -> object:\n"
        '    return importlib.import_module("math" if use_sdk else "google.adk")\n',
    )
    # 3. Assigned ternary expression feeding import_module -> rejected
    _make_core_file(
        tmp_path,
        "bad_ifexp_assign.py",
        "import importlib\ndef f(use_sdk: bool) -> object:\n"
        '    mod_name = "tiergate" if use_sdk else "json"\n'
        "    return importlib.import_module(mod_name)\n",
    )
    # 4. Safe two-arm control -> accepted
    _make_core_file(
        tmp_path,
        "safe_ifexp.py",
        "import importlib\ndef f(use_json: bool) -> object:\n"
        '    return importlib.import_module("json" if use_json else "math")\n',
    )

    violations = check_source_tree(tmp_path)
    assert any("bad_ifexp_then.py" in v and "mcp" in v for v in violations), violations
    assert any("bad_ifexp_else.py" in v and "google.adk" in v for v in violations), violations
    assert any("bad_ifexp_assign.py" in v and "tiergate" in v for v in violations), violations
    assert not any("safe_ifexp.py" in v for v in violations), violations
