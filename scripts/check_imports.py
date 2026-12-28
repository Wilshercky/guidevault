"""AST import-isolation and lockfile dependency gate for guidevault."""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

FORBIDDEN_CORE_MODULES: tuple[str, ...] = (
    "google.adk",
    "google.genai",
    "tiergate",
    "mcp",
    "sqlglot",
    "sqlite3",
    "guidevault.packs",
)

FORBIDDEN_ADAPTER_INIT_MODULES: tuple[str, ...] = (
    *FORBIDDEN_CORE_MODULES,
    "guidevault.adapters.adk",
    "guidevault.adapters.mcp",
)

FORBIDDEN_ADK_ADAPTER_MODULES: tuple[str, ...] = (
    "tiergate",
    "mcp",
    "sqlglot",
    "sqlite3",
    "guidevault.packs",
)

FORBIDDEN_MCP_ADAPTER_MODULES: tuple[str, ...] = (
    "google.adk",
    "google.genai",
    "tiergate",
    "sqlglot",
    "sqlite3",
    "guidevault.packs",
)

FORBIDDEN_CORE_PACKAGES: frozenset[str] = frozenset(
    {
        "google-adk",
        "google-genai",
        "tiergate",
        "mcp",
        "sqlglot",
    }
)

FORBIDDEN_EVAL_PACKAGES: frozenset[str] = frozenset(
    {
        "google-cloud-aiplatform",
        "pandas",
        "nltk",
        "rouge-score",
        "gepa",
        "openpyxl",
        "xlrd",
    }
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[([^\]]*)\])?")


def _normalize_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_forbidden_module(module_name: str, forbidden_modules: tuple[str, ...]) -> bool:
    return any(
        module_name == forbidden or module_name.startswith(f"{forbidden}.")
        for forbidden in forbidden_modules
    )


def _policy_for_file(rel_in_pkg: Path) -> tuple[str, tuple[str, ...]] | None:
    """Return (scope_label, forbidden_modules) for a Python file under src/guidevault/."""
    parts = rel_in_pkg.parts
    if not parts:
        return ("core", FORBIDDEN_CORE_MODULES)
    if parts[0] == "packs":
        return None
    if parts[0] == "adapters":
        if len(parts) == 2 and parts[1] == "__init__.py":
            return ("adapter-init", FORBIDDEN_ADAPTER_INIT_MODULES)
        if len(parts) == 2 and parts[1] == "adk.py":
            return ("adapter-adk", FORBIDDEN_ADK_ADAPTER_MODULES)
        if len(parts) == 2 and parts[1] == "mcp.py":
            return ("adapter-mcp", FORBIDDEN_MCP_ADAPTER_MODULES)
        return ("adapter", FORBIDDEN_CORE_MODULES)
    return ("core", FORBIDDEN_CORE_MODULES)


def _resolve_relative_module(
    py_file: Path,
    src_root: Path,
    level: int,
    module: str | None,
) -> str:
    rel_parts = list(py_file.relative_to(src_root).with_suffix("").parts)
    pkg_parts = rel_parts[:-1]
    ascend = level - 1
    base = pkg_parts[: len(pkg_parts) - ascend] if ascend <= len(pkg_parts) else []
    if module:
        base.extend(module.split("."))
    return ".".join(base)


def _extract_dynamic_import_target(
    node: ast.Call,
    py_file: Path,
    src_root: Path,
) -> str | None:
    func = node.func
    is_import_call = (
        isinstance(func, ast.Name) and func.id in {"__import__", "import_module"}
    ) or (isinstance(func, ast.Attribute) and func.attr in {"import_module", "__import__"})

    if not is_import_call:
        return None

    target_arg: ast.expr | None = node.args[0] if node.args else None
    package_arg: ast.expr | None = node.args[1] if len(node.args) > 1 else None
    for kw in node.keywords:
        if kw.arg == "name":
            target_arg = kw.value
        elif kw.arg == "package":
            package_arg = kw.value

    if not isinstance(target_arg, ast.Constant) or not isinstance(target_arg.value, str):
        return None

    target = target_arg.value
    if not target.startswith("."):
        return target

    level = len(target) - len(target.lstrip("."))
    remainder = target.lstrip(".")
    if isinstance(package_arg, ast.Constant) and isinstance(package_arg.value, str):
        pkg_parts = package_arg.value.split(".")
        ascend = level - 1
        base = pkg_parts[: len(pkg_parts) - ascend] if ascend <= len(pkg_parts) else []
        if remainder:
            base.extend(remainder.split("."))
        return ".".join(base)

    return _resolve_relative_module(py_file, src_root, level, remainder or None)


def check_source_tree(root: Path) -> list[str]:
    """AST-scan core and adapter guidevault modules (excluding packs/) for forbidden imports."""
    src_root = root / "src"
    core_root = src_root / "guidevault"
    if not core_root.is_dir():
        return [f"Missing core package directory: {core_root}"]

    violations: list[str] = []
    for py_file in sorted(core_root.rglob("*.py")):
        rel_in_pkg = py_file.relative_to(core_root)
        policy = _policy_for_file(rel_in_pkg)
        if policy is None:
            continue
        scope_label, forbidden_modules = policy

        rel_display = py_file.relative_to(root).as_posix()
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel_display)
        except SyntaxError as exc:
            violations.append(f"{rel_display}:{exc.lineno}: syntax error: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden_module(alias.name, forbidden_modules):
                        violations.append(
                            f"{rel_display}:{node.lineno}: forbidden {scope_label} import "
                            f"'{alias.name}'"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    resolved = _resolve_relative_module(py_file, src_root, node.level, node.module)
                    if resolved and _is_forbidden_module(resolved, forbidden_modules):
                        violations.append(
                            f"{rel_display}:{node.lineno}: forbidden relative {scope_label} import "
                            f"resolving to '{resolved}'"
                        )
                    for alias in node.names:
                        candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                        if _is_forbidden_module(candidate, forbidden_modules):
                            violations.append(
                                f"{rel_display}:{node.lineno}: forbidden relative {scope_label} "
                                f"import resolving to '{candidate}'"
                            )
                else:
                    if node.module and _is_forbidden_module(node.module, forbidden_modules):
                        violations.append(
                            f"{rel_display}:{node.lineno}: forbidden {scope_label} import from "
                            f"'{node.module}'"
                        )
                    if node.module:
                        for alias in node.names:
                            candidate = f"{node.module}.{alias.name}"
                            if _is_forbidden_module(candidate, forbidden_modules):
                                violations.append(
                                    f"{rel_display}:{node.lineno}: forbidden {scope_label} import "
                                    f"'{candidate}'"
                                )
            elif isinstance(node, ast.Call):
                dynamic_target = _extract_dynamic_import_target(node, py_file, src_root)
                if dynamic_target and _is_forbidden_module(dynamic_target, forbidden_modules):
                    violations.append(
                        f"{rel_display}:{node.lineno}: forbidden dynamic {scope_label} import "
                        f"'{dynamic_target}'"
                    )

    return violations


def _check_requirement_list(
    requirements: list[Any],
    *,
    section: str,
    forbid_core_optionals: bool,
) -> list[str]:
    violations: list[str] = []
    for item in requirements:
        if not isinstance(item, str):
            continue
        match = _REQ_NAME_RE.match(item)
        if match is None:
            continue
        pkg_name = _normalize_pkg(match.group(1))
        extras_raw = match.group(2) or ""
        extras = {_normalize_pkg(e.strip()) for e in extras_raw.split(",") if e.strip()}

        if forbid_core_optionals and pkg_name in FORBIDDEN_CORE_PACKAGES:
            violations.append(
                f"pyproject.toml [{section}]: '{pkg_name}' must not appear in core dependencies"
            )
        if pkg_name == "google-adk" and "eval" in extras:
            violations.append(f"pyproject.toml [{section}]: forbidden extra 'google-adk[eval]'")
        if pkg_name in FORBIDDEN_EVAL_PACKAGES:
            violations.append(
                f"pyproject.toml [{section}]: forbidden google-adk[eval] package '{pkg_name}'"
            )
    return violations


def _as_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return {}


def _as_list(value: object) -> list[Any]:
    if isinstance(value, list):
        return cast(list[Any], value)
    return []


def check_lockfile(pyproject_path: Path, lock_path: Path) -> list[str]:
    """Validate pyproject.toml and uv.lock for core/adapter isolation and zero eval extras."""
    violations: list[str] = []

    if not pyproject_path.is_file():
        return [f"Missing pyproject.toml: {pyproject_path}"]

    pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = _as_dict(pyproject_data.get("project"))
    violations.extend(
        _check_requirement_list(
            _as_list(project.get("dependencies")),
            section="project.dependencies",
            forbid_core_optionals=True,
        )
    )
    optional_deps = _as_dict(project.get("optional-dependencies"))
    for extra_name, extra_reqs in optional_deps.items():
        violations.extend(
            _check_requirement_list(
                _as_list(extra_reqs),
                section=f"project.optional-dependencies.{extra_name}",
                forbid_core_optionals=False,
            )
        )

    dep_groups = _as_dict(pyproject_data.get("dependency-groups"))
    for group_name, group_reqs in dep_groups.items():
        violations.extend(
            _check_requirement_list(
                _as_list(group_reqs),
                section=f"dependency-groups.{group_name}",
                forbid_core_optionals=False,
            )
        )

    if not lock_path.is_file():
        violations.append(f"Missing uv.lock: {lock_path}")
        return violations

    lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    for raw_pkg in _as_list(lock_data.get("package")):
        pkg = _as_dict(raw_pkg)
        raw_name = pkg.get("name")
        if not isinstance(raw_name, str):
            continue
        pkg_name = _normalize_pkg(raw_name)
        if pkg_name in FORBIDDEN_EVAL_PACKAGES:
            violations.append(f"{lock_path.name}: forbidden google-adk[eval] package '{pkg_name}'")

    return violations


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for import isolation and dependency checks."""
    parser = argparse.ArgumentParser(
        description="Verify core/adapter import isolation and lockfile dependency boundaries."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (default: current working directory).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    root: Path = args.root.resolve()

    violations = [
        *check_source_tree(root),
        *check_lockfile(root / "pyproject.toml", root / "uv.lock"),
    ]
    if violations:
        for violation in violations:
            print(f"IMPORT_ISOLATION_FAIL: {violation}", file=sys.stderr)
        return 1

    print("check_imports: PASS (core/adapter isolation & zero google-adk[eval] verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
