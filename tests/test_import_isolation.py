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
    _make_core_file(tmp_path, "__init__.py", "__version__ = '0.1.1'\n")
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
    _make_core_file(tmp_path, "__init__.py", "__version__ = '0.1.1'\n")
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
