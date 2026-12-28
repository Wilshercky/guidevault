"""AST import-isolation and lockfile dependency gate for guidevault."""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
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
    "guidevault.adapters.mcp",
)

FORBIDDEN_MCP_ADAPTER_MODULES: tuple[str, ...] = (
    "google.adk",
    "google.genai",
    "tiergate",
    "sqlglot",
    "sqlite3",
    "guidevault.packs",
    "guidevault.adapters.adk",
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

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\s*\[\s*([^\]]*?)\s*\])?")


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


def _resolve_relative_from_package(package: str, level: int, remainder: str) -> str:
    pkg_parts = package.split(".")
    ascend = level - 1
    base = pkg_parts[: len(pkg_parts) - ascend] if ascend <= len(pkg_parts) else []
    if remainder:
        base.extend(remainder.split("."))
    return ".".join(base)


def _empty_str_dict() -> dict[str, str]:
    return {}


def _empty_str_seq_dict() -> dict[str, tuple[str, ...]]:
    return {}


def _empty_int_dict() -> dict[str, int]:
    return {}


@dataclass
class _ScopeState:
    importlib_modules: set[str] = field(default_factory=lambda: {"importlib"})
    import_module_funcs: set[str] = field(default_factory=lambda: {"import_module"})
    builtins_modules: set[str] = field(default_factory=lambda: {"builtins"})
    dunder_import_funcs: set[str] = field(default_factory=lambda: {"__import__"})
    str_consts: dict[str, str] = field(default_factory=_empty_str_dict)
    str_seq_consts: dict[str, tuple[str, ...]] = field(default_factory=_empty_str_seq_dict)
    int_consts: dict[str, int] = field(default_factory=_empty_int_dict)

    def fork(self) -> _ScopeState:
        return _ScopeState(
            importlib_modules=set(self.importlib_modules),
            import_module_funcs=set(self.import_module_funcs),
            builtins_modules=set(self.builtins_modules),
            dunder_import_funcs=set(self.dunder_import_funcs),
            str_consts=dict(self.str_consts),
            str_seq_consts=dict(self.str_seq_consts),
            int_consts=dict(self.int_consts),
        )

    def clear_binding(self, name: str) -> None:
        self.str_consts.pop(name, None)
        self.str_seq_consts.pop(name, None)
        self.int_consts.pop(name, None)
        if name != "importlib":
            self.importlib_modules.discard(name)
        if name != "import_module":
            self.import_module_funcs.discard(name)
        if name != "builtins":
            self.builtins_modules.discard(name)
        if name != "__import__":
            self.dunder_import_funcs.discard(name)


def _eval_str(expr: ast.expr | None, state: _ScopeState) -> str | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return state.str_consts.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _eval_str(expr.left, state)
        right = _eval_str(expr.right, state)
        if left is not None and right is not None:
            return left + right
    return None


def _eval_str_seq(expr: ast.expr | None, state: _ScopeState) -> tuple[str, ...] | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Name):
        return state.str_seq_consts.get(expr.id)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        items: list[str] = []
        for elt in expr.elts:
            val = _eval_str(elt, state)
            if val is None:
                return None
            items.append(val)
        return tuple(items)
    return None


def _eval_int(expr: ast.expr | None, state: _ScopeState) -> int | None:
    if expr is None:
        return None
    if (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, int)
        and not isinstance(expr.value, bool)
    ):
        return expr.value
    if isinstance(expr, ast.Name):
        return state.int_consts.get(expr.id)
    return None


def _is_import_module_ref(expr: ast.expr, state: _ScopeState) -> bool:
    if isinstance(expr, ast.Name) and expr.id in state.import_module_funcs:
        return True
    if isinstance(expr, ast.Attribute) and expr.attr == "import_module":
        if isinstance(expr.value, ast.Name):
            return expr.value.id in state.importlib_modules
        return True
    return False


def _is_dunder_import_ref(expr: ast.expr, state: _ScopeState) -> bool:
    if isinstance(expr, ast.Name) and expr.id in state.dunder_import_funcs:
        return True
    if isinstance(expr, ast.Attribute) and expr.attr == "__import__":
        if isinstance(expr.value, ast.Name):
            return expr.value.id in state.builtins_modules
        return True
    return False


def _extract_dynamic_import_targets(
    node: ast.Call,
    py_file: Path,
    src_root: Path,
    state: _ScopeState,
) -> list[str]:
    is_import_mod = _is_import_module_ref(node.func, state)
    is_dunder_imp = _is_dunder_import_ref(node.func, state)
    if not is_import_mod and not is_dunder_imp:
        return []

    kw_map: dict[str, ast.expr] = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}

    if is_import_mod:
        name_expr: ast.expr | None = kw_map.get("name", node.args[0] if node.args else None)
        pkg_expr: ast.expr | None = kw_map.get(
            "package", node.args[1] if len(node.args) > 1 else None
        )
        target = _eval_str(name_expr, state)
        if target is None:
            return []
        if not target.startswith("."):
            return [target]
        level = len(target) - len(target.lstrip("."))
        remainder = target.lstrip(".")
        pkg_val = _eval_str(pkg_expr, state)
        if pkg_val is not None:
            return [_resolve_relative_from_package(pkg_val, level, remainder)]
        return [_resolve_relative_module(py_file, src_root, level, remainder or None)]

    # builtins.__import__(name, globals=None, locals=None, fromlist=(), level=0)
    name_expr = kw_map.get("name", node.args[0] if node.args else None)
    fromlist_expr: ast.expr | None = kw_map.get(
        "fromlist", node.args[3] if len(node.args) > 3 else None
    )
    level_expr: ast.expr | None = kw_map.get("level", node.args[4] if len(node.args) > 4 else None)

    target = _eval_str(name_expr, state)
    if target is None:
        return []

    level = _eval_int(level_expr, state)
    if level is None:
        level = 0

    if level > 0:
        base = _resolve_relative_module(py_file, src_root, level, target or None)
    elif target.startswith("."):
        dot_level = len(target) - len(target.lstrip("."))
        remainder = target.lstrip(".")
        base = _resolve_relative_module(py_file, src_root, dot_level, remainder or None)
    else:
        base = target

    candidates: list[str] = []
    if base:
        candidates.append(base)

    fromlist = _eval_str_seq(fromlist_expr, state)
    if fromlist:
        for item in fromlist:
            if item and item != "*":
                candidate = f"{base}.{item}" if base else item
                if candidate not in candidates:
                    candidates.append(candidate)

    return candidates


def _iter_assigned_names(target: ast.expr) -> Iterable[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_assigned_names(elt)
    elif isinstance(target, ast.Starred):
        yield from _iter_assigned_names(target.value)


def _bind_assignment(target: ast.expr, value: ast.expr | None, state: _ScopeState) -> None:
    if not isinstance(target, ast.Name):
        for bound_name in _iter_assigned_names(target):
            state.clear_binding(bound_name)
        return

    name = target.id
    state.clear_binding(name)
    if value is None:
        return

    if _is_import_module_ref(value, state):
        state.import_module_funcs.add(name)
        return
    if _is_dunder_import_ref(value, state):
        state.dunder_import_funcs.add(name)
        return
    if isinstance(value, ast.Name):
        if value.id in state.importlib_modules:
            state.importlib_modules.add(name)
            return
        if value.id in state.builtins_modules:
            state.builtins_modules.add(name)
            return

    str_val = _eval_str(value, state)
    if str_val is not None:
        state.str_consts[name] = str_val
        return
    seq_val = _eval_str_seq(value, state)
    if seq_val is not None:
        state.str_seq_consts[name] = seq_val
        return
    int_val = _eval_int(value, state)
    if int_val is not None:
        state.int_consts[name] = int_val


def _scan_node(
    node: ast.AST,
    *,
    py_file: Path,
    src_root: Path,
    rel_display: str,
    scope_label: str,
    forbidden_modules: tuple[str, ...],
    state: _ScopeState,
    violations: list[str],
) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            if alias.name == "importlib":
                state.importlib_modules.add(bound)
            elif alias.name == "builtins":
                state.builtins_modules.add(bound)
            if _is_forbidden_module(alias.name, forbidden_modules):
                violations.append(
                    f"{rel_display}:{node.lineno}: forbidden {scope_label} import '{alias.name}'"
                )
        return

    if isinstance(node, ast.ImportFrom):
        if node.level == 0 and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    state.import_module_funcs.add(alias.asname or alias.name)
        elif node.level == 0 and node.module == "builtins":
            for alias in node.names:
                if alias.name == "__import__":
                    state.dunder_import_funcs.add(alias.asname or alias.name)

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
        return

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for dec in node.decorator_list:
            _scan_node(
                dec,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=state,
                violations=violations,
            )
        for default_expr in (*node.args.defaults, *node.args.kw_defaults):
            if default_expr is not None:
                _scan_node(
                    default_expr,
                    py_file=py_file,
                    src_root=src_root,
                    rel_display=rel_display,
                    scope_label=scope_label,
                    forbidden_modules=forbidden_modules,
                    state=state,
                    violations=violations,
                )
        child_state = state.fork()
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *([node.args.vararg] if node.args.vararg else []),
            *([node.args.kwarg] if node.args.kwarg else []),
        ):
            child_state.clear_binding(arg.arg)
        for stmt in node.body:
            _scan_node(
                stmt,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=child_state,
                violations=violations,
            )
        return

    if isinstance(node, ast.ClassDef):
        for expr in (*node.decorator_list, *node.bases):
            _scan_node(
                expr,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=state,
                violations=violations,
            )
        for kw in node.keywords:
            _scan_node(
                kw.value,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=state,
                violations=violations,
            )
        child_state = state.fork()
        for stmt in node.body:
            _scan_node(
                stmt,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=child_state,
                violations=violations,
            )
        return

    if isinstance(node, ast.Assign):
        _scan_node(
            node.value,
            py_file=py_file,
            src_root=src_root,
            rel_display=rel_display,
            scope_label=scope_label,
            forbidden_modules=forbidden_modules,
            state=state,
            violations=violations,
        )
        for target in node.targets:
            _bind_assignment(target, node.value, state)
        return

    if isinstance(node, ast.AnnAssign):
        if node.value is not None:
            _scan_node(
                node.value,
                py_file=py_file,
                src_root=src_root,
                rel_display=rel_display,
                scope_label=scope_label,
                forbidden_modules=forbidden_modules,
                state=state,
                violations=violations,
            )
        _bind_assignment(node.target, node.value, state)
        return

    if isinstance(node, ast.Call):
        for dynamic_target in _extract_dynamic_import_targets(node, py_file, src_root, state):
            if _is_forbidden_module(dynamic_target, forbidden_modules):
                violations.append(
                    f"{rel_display}:{node.lineno}: forbidden dynamic {scope_label} import "
                    f"'{dynamic_target}'"
                )

    for child in ast.iter_child_nodes(node):
        _scan_node(
            child,
            py_file=py_file,
            src_root=src_root,
            rel_display=rel_display,
            scope_label=scope_label,
            forbidden_modules=forbidden_modules,
            state=state,
            violations=violations,
        )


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

        _scan_node(
            tree,
            py_file=py_file,
            src_root=src_root,
            rel_display=rel_display,
            scope_label=scope_label,
            forbidden_modules=forbidden_modules,
            state=_ScopeState(),
            violations=violations,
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


def _iter_lock_edges(raw_section: object) -> Iterable[dict[str, Any]]:
    if isinstance(raw_section, list):
        for entry in cast(list[Any], raw_section):
            if isinstance(entry, dict):
                yield cast(dict[str, Any], entry)
    elif isinstance(raw_section, dict):
        for group_entries in cast(dict[Any, Any], raw_section).values():
            if isinstance(group_entries, list):
                for entry in cast(list[Any], group_entries):
                    if isinstance(entry, dict):
                        yield cast(dict[str, Any], entry)


def _extract_edge_extras(edge: dict[str, Any]) -> set[str]:
    extras: set[str] = set()
    for key in ("extra", "extras"):
        raw = edge.get(key)
        if isinstance(raw, str) and raw.strip():
            extras.add(_normalize_pkg(raw.strip()))
        elif isinstance(raw, list):
            for item in cast(list[Any], raw):
                if isinstance(item, str) and item.strip():
                    extras.add(_normalize_pkg(item.strip()))
    return extras


def check_lockfile(pyproject_path: Path, lock_path: Path) -> list[str]:
    """Validate pyproject.toml and uv.lock for core/adapter isolation and zero eval extras."""
    violations: list[str] = []

    if not pyproject_path.is_file():
        return [f"Missing pyproject.toml: {pyproject_path}"]

    pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    build_system = _as_dict(pyproject_data.get("build-system"))
    violations.extend(
        _check_requirement_list(
            _as_list(build_system.get("requires")),
            section="build-system.requires",
            forbid_core_optionals=False,
        )
    )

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
        owner = raw_name if isinstance(raw_name, str) else "<unknown>"
        if isinstance(raw_name, str):
            pkg_name = _normalize_pkg(raw_name)
            if pkg_name in FORBIDDEN_EVAL_PACKAGES:
                violations.append(
                    f"{lock_path.name}: forbidden google-adk[eval] package '{pkg_name}'"
                )

        metadata = _as_dict(pkg.get("metadata"))
        edge_sections: tuple[tuple[str, object], ...] = (
            ("dependencies", pkg.get("dependencies")),
            ("optional-dependencies", pkg.get("optional-dependencies")),
            ("dev-dependencies", pkg.get("dev-dependencies")),
            ("metadata.requires-dist", metadata.get("requires-dist")),
            ("metadata.requires-dev", metadata.get("requires-dev")),
        )
        for sec_name, raw_section in edge_sections:
            for edge in _iter_lock_edges(raw_section):
                edge_raw_name = edge.get("name")
                if not isinstance(edge_raw_name, str):
                    continue
                edge_pkg = _normalize_pkg(edge_raw_name)
                if edge_pkg in FORBIDDEN_EVAL_PACKAGES:
                    violations.append(
                        f"{lock_path.name} [{owner}.{sec_name}]: forbidden google-adk[eval] "
                        f"dependency '{edge_pkg}'"
                    )
                edge_extras = _extract_edge_extras(edge)
                if edge_pkg == "google-adk" and "eval" in edge_extras:
                    violations.append(
                        f"{lock_path.name} [{owner}.{sec_name}]: forbidden extra 'google-adk[eval]'"
                    )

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
