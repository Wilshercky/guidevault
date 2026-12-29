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
_MAX_COMBINATIONS = 64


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


def _empty_str_set_dict() -> dict[str, set[str]]:
    return {}


def _empty_int_set_dict() -> dict[str, set[int]]:
    return {}


@dataclass
class _ScopeState:
    importlib_modules: set[str] = field(default_factory=lambda: {"importlib"})
    import_module_funcs: set[str] = field(default_factory=lambda: {"import_module"})
    builtins_modules: set[str] = field(default_factory=lambda: {"builtins"})
    dunder_import_funcs: set[str] = field(default_factory=lambda: {"__import__"})
    str_consts: dict[str, set[str]] = field(default_factory=_empty_str_set_dict)
    str_seq_consts: dict[str, set[str]] = field(default_factory=_empty_str_set_dict)
    int_consts: dict[str, set[int]] = field(default_factory=_empty_int_set_dict)

    def fork(self) -> _ScopeState:
        return _ScopeState(
            importlib_modules=set(self.importlib_modules),
            import_module_funcs=set(self.import_module_funcs),
            builtins_modules=set(self.builtins_modules),
            dunder_import_funcs=set(self.dunder_import_funcs),
            str_consts={k: set(v) for k, v in self.str_consts.items()},
            str_seq_consts={k: set(v) for k, v in self.str_seq_consts.items()},
            int_consts={k: set(v) for k, v in self.int_consts.items()},
        )

    def merge_from(self, other: _ScopeState) -> None:
        self.importlib_modules.update(other.importlib_modules)
        self.import_module_funcs.update(other.import_module_funcs)
        self.builtins_modules.update(other.builtins_modules)
        self.dunder_import_funcs.update(other.dunder_import_funcs)
        for k, vals in other.str_consts.items():
            self.str_consts.setdefault(k, set()).update(vals)
        for k, vals in other.str_seq_consts.items():
            self.str_seq_consts.setdefault(k, set()).update(vals)
        for k, ivals in other.int_consts.items():
            self.int_consts.setdefault(k, set()).update(ivals)

    def replace_with(self, other: _ScopeState) -> None:
        self.importlib_modules = set(other.importlib_modules)
        self.import_module_funcs = set(other.import_module_funcs)
        self.builtins_modules = set(other.builtins_modules)
        self.dunder_import_funcs = set(other.dunder_import_funcs)
        self.str_consts = {k: set(v) for k, v in other.str_consts.items()}
        self.str_seq_consts = {k: set(v) for k, v in other.str_seq_consts.items()}
        self.int_consts = {k: set(v) for k, v in other.int_consts.items()}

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


def _combine_strings(left: set[str], right: set[str]) -> set[str]:
    out: set[str] = set()
    for lhs in sorted(left):
        for rhs in sorted(right):
            out.add(lhs + rhs)
            if len(out) >= _MAX_COMBINATIONS:
                return out
    return out


def _eval_str_candidates(expr: ast.expr | None, state: _ScopeState) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return {expr.value}
    if isinstance(expr, ast.Name):
        return set(state.str_consts.get(expr.id, ()))
    if isinstance(expr, ast.IfExp):
        candidates = _eval_str_candidates(expr.body, state) | _eval_str_candidates(
            expr.orelse, state
        )
        if len(candidates) > _MAX_COMBINATIONS:
            return set(sorted(candidates)[:_MAX_COMBINATIONS])
        return candidates
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _eval_str_candidates(expr.left, state)
        right = _eval_str_candidates(expr.right, state)
        if left and right:
            return _combine_strings(left, right)
        return set()
    if isinstance(expr, ast.JoinedStr):
        acc: set[str] = {""}
        for part in expr.values:
            part_vals: set[str]
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                part_vals = {part.value}
            elif isinstance(part, ast.FormattedValue):
                part_vals = _eval_str_candidates(part.value, state)
            else:
                part_vals = set()
            if not part_vals:
                return set()
            acc = _combine_strings(acc, part_vals)
        return acc
    return set()


def _eval_fromlist_items(expr: ast.expr | None, state: _ScopeState) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Name):
        return set(state.str_seq_consts.get(expr.id, ()))
    if isinstance(expr, ast.IfExp):
        return _eval_fromlist_items(expr.body, state) | _eval_fromlist_items(expr.orelse, state)
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        items: set[str] = set()
        for elt in expr.elts:
            items.update(_eval_str_candidates(elt, state))
        return items
    return set()


def _eval_int_candidates(expr: ast.expr | None, state: _ScopeState) -> set[int]:
    if expr is None:
        return set()
    if (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, int)
        and not isinstance(expr.value, bool)
    ):
        return {expr.value}
    if isinstance(expr, ast.Name):
        return set(state.int_consts.get(expr.id, ()))
    if isinstance(expr, ast.IfExp):
        return _eval_int_candidates(expr.body, state) | _eval_int_candidates(expr.orelse, state)
    return set()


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
            return (
                expr.value.id in state.builtins_modules or expr.value.id in state.importlib_modules
            )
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
    candidates: list[str] = []

    def _add_candidate(mod: str) -> None:
        if mod and mod not in candidates:
            candidates.append(mod)

    if is_import_mod:
        name_expr: ast.expr | None = kw_map.get("name", node.args[0] if node.args else None)
        pkg_expr: ast.expr | None = kw_map.get(
            "package", node.args[1] if len(node.args) > 1 else None
        )
        targets = sorted(_eval_str_candidates(name_expr, state))
        if not targets:
            return []
        pkg_vals = sorted(_eval_str_candidates(pkg_expr, state))
        for target in targets:
            if not target.startswith("."):
                _add_candidate(target)
                continue
            level = len(target) - len(target.lstrip("."))
            remainder = target.lstrip(".")
            if pkg_vals:
                for pkg_val in pkg_vals:
                    _add_candidate(_resolve_relative_from_package(pkg_val, level, remainder))
            else:
                _add_candidate(
                    _resolve_relative_module(py_file, src_root, level, remainder or None)
                )
        return candidates

    # builtins.__import__ / importlib.__import__(name, globals, locals, fromlist, level)
    name_expr = kw_map.get("name", node.args[0] if node.args else None)
    fromlist_expr: ast.expr | None = kw_map.get(
        "fromlist", node.args[3] if len(node.args) > 3 else None
    )
    level_expr: ast.expr | None = kw_map.get("level", node.args[4] if len(node.args) > 4 else None)

    targets = sorted(_eval_str_candidates(name_expr, state))
    if not targets:
        return []

    levels = sorted(_eval_int_candidates(level_expr, state)) or [0]
    fromlist = sorted(_eval_fromlist_items(fromlist_expr, state))

    for target in targets:
        for level in levels:
            if level > 0:
                base = _resolve_relative_module(py_file, src_root, level, target or None)
            elif target.startswith("."):
                dot_level = len(target) - len(target.lstrip("."))
                remainder = target.lstrip(".")
                base = _resolve_relative_module(py_file, src_root, dot_level, remainder or None)
            else:
                base = target

            _add_candidate(base)
            for item in fromlist:
                if item and item != "*":
                    _add_candidate(f"{base}.{item}" if base else item)

    return candidates


def _iter_assigned_names(target: ast.expr) -> Iterable[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _iter_assigned_names(elt)
    elif isinstance(target, ast.Starred):
        yield from _iter_assigned_names(target.value)


def _iter_pattern_names(pattern: ast.pattern) -> Iterable[str]:
    if isinstance(pattern, ast.MatchAs):
        if pattern.name:
            yield pattern.name
        if pattern.pattern is not None:
            yield from _iter_pattern_names(pattern.pattern)
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name:
            yield pattern.name
    elif isinstance(pattern, ast.MatchSequence):
        for pat in pattern.patterns:
            yield from _iter_pattern_names(pat)
    elif isinstance(pattern, ast.MatchMapping):
        if pattern.rest:
            yield pattern.rest
        for pat in pattern.patterns:
            yield from _iter_pattern_names(pat)
    elif isinstance(pattern, ast.MatchClass):
        for pat in (*pattern.patterns, *pattern.kwd_patterns):
            yield from _iter_pattern_names(pat)
    elif isinstance(pattern, ast.MatchOr):
        for pat in pattern.patterns:
            yield from _iter_pattern_names(pat)


def _bind_assignment(
    target: ast.expr,
    value: ast.expr | None,
    state: _ScopeState,
    *,
    eval_state: _ScopeState | None = None,
) -> None:
    if not isinstance(target, ast.Name):
        for bound_name in _iter_assigned_names(target):
            state.clear_binding(bound_name)
        return

    src_state = eval_state if eval_state is not None else state
    name = target.id

    if value is None:
        state.clear_binding(name)
        return

    # Evaluate RHS against pre-assignment state BEFORE updating target binding.
    is_imp_mod = _is_import_module_ref(value, src_state)
    is_dunder = _is_dunder_import_ref(value, src_state)
    is_importlib_alias = isinstance(value, ast.Name) and value.id in src_state.importlib_modules
    is_builtins_alias = isinstance(value, ast.Name) and value.id in src_state.builtins_modules
    str_vals = _eval_str_candidates(value, src_state)
    seq_vals = _eval_fromlist_items(value, src_state)
    int_vals = _eval_int_candidates(value, src_state)

    state.clear_binding(name)
    if is_imp_mod:
        state.import_module_funcs.add(name)
    elif is_dunder:
        state.dunder_import_funcs.add(name)
    elif is_importlib_alias:
        state.importlib_modules.add(name)
    elif is_builtins_alias:
        state.builtins_modules.add(name)
    elif str_vals:
        state.str_consts[name] = str_vals
    elif seq_vals:
        state.str_seq_consts[name] = seq_vals
    elif int_vals:
        state.int_consts[name] = int_vals


def _all_function_args(args: ast.arguments) -> list[ast.arg]:
    collected: list[ast.arg] = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        collected.append(args.vararg)
    if args.kwarg is not None:
        collected.append(args.kwarg)
    return collected


class _FileImportScanner:
    """Scope-aware AST scanner for static and dynamic forbidden imports."""

    def __init__(
        self,
        *,
        py_file: Path,
        src_root: Path,
        rel_display: str,
        scope_label: str,
        forbidden_modules: tuple[str, ...],
    ) -> None:
        self._py_file = py_file
        self._src_root = src_root
        self._rel_display = rel_display
        self._scope_label = scope_label
        self._forbidden_modules = forbidden_modules
        self.violations: list[str] = []

    def scan_module(self, tree: ast.Module) -> None:
        state = _ScopeState()
        deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]] = []
        self._scan_block(tree.body, state, deferred)
        self._flush_deferred(deferred, state)

    def _flush_deferred(
        self,
        deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]],
        end_state: _ScopeState,
    ) -> None:
        for fn_node, def_state in deferred:
            fn_state = def_state.fork()
            fn_state.merge_from(end_state)
            for arg in _all_function_args(fn_node.args):
                fn_state.clear_binding(arg.arg)
            nested_deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]] = []
            self._scan_block(fn_node.body, fn_state, nested_deferred)
            self._flush_deferred(nested_deferred, fn_state)

    def _scan_block(
        self,
        stmts: Sequence[ast.stmt],
        state: _ScopeState,
        deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]],
    ) -> None:
        for stmt in stmts:
            self._scan_node(stmt, state, deferred)

    def _scan_node(
        self,
        node: ast.AST,
        state: _ScopeState,
        deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]],
    ) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "importlib":
                    state.importlib_modules.add(bound)
                elif alias.name == "builtins":
                    state.builtins_modules.add(bound)
                if _is_forbidden_module(alias.name, self._forbidden_modules):
                    self.violations.append(
                        f"{self._rel_display}:{node.lineno}: forbidden {self._scope_label} import "
                        f"'{alias.name}'"
                    )
            return

        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        state.import_module_funcs.add(alias.asname or alias.name)
                    elif alias.name == "__import__":
                        state.dunder_import_funcs.add(alias.asname or alias.name)
            elif node.level == 0 and node.module == "builtins":
                for alias in node.names:
                    if alias.name == "__import__":
                        state.dunder_import_funcs.add(alias.asname or alias.name)

            if node.level > 0:
                resolved = _resolve_relative_module(
                    self._py_file, self._src_root, node.level, node.module
                )
                if resolved and _is_forbidden_module(resolved, self._forbidden_modules):
                    self.violations.append(
                        f"{self._rel_display}:{node.lineno}: forbidden relative "
                        f"{self._scope_label} import resolving to '{resolved}'"
                    )
                for alias in node.names:
                    candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                    if _is_forbidden_module(candidate, self._forbidden_modules):
                        self.violations.append(
                            f"{self._rel_display}:{node.lineno}: forbidden relative "
                            f"{self._scope_label} import resolving to '{candidate}'"
                        )
            else:
                if node.module and _is_forbidden_module(node.module, self._forbidden_modules):
                    self.violations.append(
                        f"{self._rel_display}:{node.lineno}: forbidden {self._scope_label} import "
                        f"from '{node.module}'"
                    )
                if node.module:
                    for alias in node.names:
                        candidate = f"{node.module}.{alias.name}"
                        if _is_forbidden_module(candidate, self._forbidden_modules):
                            self.violations.append(
                                f"{self._rel_display}:{node.lineno}: forbidden "
                                f"{self._scope_label} import '{candidate}'"
                            )
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                self._scan_node(dec, state, deferred)
            for tp in cast(Sequence[ast.AST], getattr(node, "type_params", ())):
                self._scan_node(tp, state, deferred)
            for arg in _all_function_args(node.args):
                if arg.annotation is not None:
                    self._scan_node(arg.annotation, state, deferred)
            for default_expr in (*node.args.defaults, *node.args.kw_defaults):
                if default_expr is not None:
                    self._scan_node(default_expr, state, deferred)
            if node.returns is not None:
                self._scan_node(node.returns, state, deferred)
            deferred.append((node, state.fork()))
            return

        if isinstance(node, ast.ClassDef):
            for expr in (*node.decorator_list, *node.bases):
                self._scan_node(expr, state, deferred)
            for tp in cast(Sequence[ast.AST], getattr(node, "type_params", ())):
                self._scan_node(tp, state, deferred)
            for kw in node.keywords:
                self._scan_node(kw.value, state, deferred)
            class_state = state.fork()
            class_deferred: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, _ScopeState]] = []
            self._scan_block(node.body, class_state, class_deferred)
            # Methods see module-level globals (via outer deferred) and class-body bindings.
            for fn_node, def_state in class_deferred:
                merged_def = def_state.fork()
                merged_def.merge_from(class_state)
                deferred.append((fn_node, merged_def))
            return

        if isinstance(node, ast.Lambda):
            for default_expr in (*node.args.defaults, *node.args.kw_defaults):
                if default_expr is not None:
                    self._scan_node(default_expr, state, deferred)
            lam_state = state.fork()
            for arg in _all_function_args(node.args):
                lam_state.clear_binding(arg.arg)
            self._scan_node(node.body, lam_state, deferred)
            return

        if isinstance(node, ast.Assign):
            for target in node.targets:
                self._scan_node(target, state, deferred)
            self._scan_node(node.value, state, deferred)
            pre_state = state.fork()
            for target in node.targets:
                _bind_assignment(target, node.value, state, eval_state=pre_state)
            return

        if isinstance(node, ast.AnnAssign):
            self._scan_node(node.target, state, deferred)
            self._scan_node(node.annotation, state, deferred)
            if node.value is not None:
                self._scan_node(node.value, state, deferred)
                pre_state = state.fork()
                _bind_assignment(node.target, node.value, state, eval_state=pre_state)
            return

        if isinstance(node, ast.AugAssign):
            self._scan_node(node.target, state, deferred)
            self._scan_node(node.value, state, deferred)
            if isinstance(node.target, ast.Name):
                name = node.target.id
                if isinstance(node.op, ast.Add):
                    lhs = _eval_str_candidates(node.target, state)
                    rhs = _eval_str_candidates(node.value, state)
                    if lhs and rhs:
                        combined = _combine_strings(lhs, rhs)
                        state.clear_binding(name)
                        state.str_consts[name] = combined
                        return
                state.clear_binding(name)
            return

        if isinstance(node, ast.NamedExpr):
            self._scan_node(node.value, state, deferred)
            self._scan_node(node.target, state, deferred)
            pre_state = state.fork()
            _bind_assignment(node.target, node.value, state, eval_state=pre_state)
            return

        if isinstance(node, ast.Delete):
            for target in node.targets:
                self._scan_node(target, state, deferred)
                if isinstance(target, ast.Name):
                    state.clear_binding(target.id)
            return

        if isinstance(node, ast.If):
            self._scan_node(node.test, state, deferred)
            pre = state.fork()
            then_state = pre.fork()
            self._scan_block(node.body, then_state, deferred)
            else_state = pre.fork()
            self._scan_block(node.orelse, else_state, deferred)
            merged = then_state.fork()
            merged.merge_from(else_state)
            state.replace_with(merged)
            return

        if isinstance(node, (ast.Try, ast.TryStar)):
            pre = state.fork()
            try_state = pre.fork()
            self._scan_block(node.body, try_state, deferred)
            else_state = try_state.fork()
            self._scan_block(node.orelse, else_state, deferred)
            merged = pre.fork()
            merged.merge_from(try_state)
            merged.merge_from(else_state)
            for handler in node.handlers:
                h_state = pre.fork()
                h_state.merge_from(try_state)
                if handler.type is not None:
                    self._scan_node(handler.type, h_state, deferred)
                if handler.name:
                    h_state.clear_binding(handler.name)
                self._scan_block(handler.body, h_state, deferred)
                merged.merge_from(h_state)
            state.replace_with(merged)
            self._scan_block(node.finalbody, state, deferred)
            return

        if isinstance(node, ast.Match):
            self._scan_node(node.subject, state, deferred)
            pre = state.fork()
            merged = pre.fork()
            for case in node.cases:
                c_state = pre.fork()
                self._scan_node(case.pattern, c_state, deferred)
                for pat_name in _iter_pattern_names(case.pattern):
                    c_state.clear_binding(pat_name)
                if case.guard is not None:
                    self._scan_node(case.guard, c_state, deferred)
                self._scan_block(case.body, c_state, deferred)
                merged.merge_from(c_state)
            state.replace_with(merged)
            return

        if isinstance(node, (ast.For, ast.AsyncFor)):
            self._scan_node(node.iter, state, deferred)
            pre = state.fork()
            loop_state = pre.fork()
            self._scan_node(node.target, loop_state, deferred)
            for bound_name in _iter_assigned_names(node.target):
                loop_state.clear_binding(bound_name)
            self._scan_block(node.body, loop_state, deferred)
            else_state = loop_state.fork()
            else_state.merge_from(pre)
            self._scan_block(node.orelse, else_state, deferred)
            merged = pre.fork()
            merged.merge_from(loop_state)
            merged.merge_from(else_state)
            state.replace_with(merged)
            return

        if isinstance(node, ast.While):
            self._scan_node(node.test, state, deferred)
            pre = state.fork()
            loop_state = pre.fork()
            self._scan_block(node.body, loop_state, deferred)
            else_state = loop_state.fork()
            else_state.merge_from(pre)
            self._scan_block(node.orelse, else_state, deferred)
            merged = pre.fork()
            merged.merge_from(loop_state)
            merged.merge_from(else_state)
            state.replace_with(merged)
            return

        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self._scan_node(item.context_expr, state, deferred)
                if item.optional_vars is not None:
                    self._scan_node(item.optional_vars, state, deferred)
                    for bound_name in _iter_assigned_names(item.optional_vars):
                        state.clear_binding(bound_name)
            self._scan_block(node.body, state, deferred)
            return

        if isinstance(node, ast.Call):
            for dynamic_target in _extract_dynamic_import_targets(
                node, self._py_file, self._src_root, state
            ):
                if _is_forbidden_module(dynamic_target, self._forbidden_modules):
                    self.violations.append(
                        f"{self._rel_display}:{node.lineno}: forbidden dynamic "
                        f"{self._scope_label} import '{dynamic_target}'"
                    )

        for child in ast.iter_child_nodes(node):
            self._scan_node(child, state, deferred)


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

        scanner = _FileImportScanner(
            py_file=py_file,
            src_root=src_root,
            rel_display=rel_display,
            scope_label=scope_label,
            forbidden_modules=forbidden_modules,
        )
        scanner.scan_module(tree)
        violations.extend(scanner.violations)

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


def _check_tool_uv_section(uv_cfg: dict[str, Any]) -> list[str]:
    violations: list[str] = []
    if not uv_cfg:
        return violations

    for key in (
        "override-dependencies",
        "constraint-dependencies",
        "dev-dependencies",
        "build-constraint-dependencies",
    ):
        violations.extend(
            _check_requirement_list(
                _as_list(uv_cfg.get(key)),
                section=f"tool.uv.{key}",
                forbid_core_optionals=False,
            )
        )

    uv_pip = _as_dict(uv_cfg.get("pip"))
    for key in (
        "override-dependencies",
        "constraint-dependencies",
        "build-constraint-dependencies",
    ):
        violations.extend(
            _check_requirement_list(
                _as_list(uv_pip.get(key)),
                section=f"tool.uv.pip.{key}",
                forbid_core_optionals=False,
            )
        )

    extra_build = _as_dict(uv_cfg.get("extra-build-dependencies"))
    for target_pkg, raw_entries in extra_build.items():
        reqs: list[Any] = []
        for entry in _as_list(raw_entries):
            if isinstance(entry, str):
                reqs.append(entry)
            elif isinstance(entry, dict):
                entry_dict = cast(dict[str, Any], entry)
                req_val = entry_dict.get("requirement")
                if isinstance(req_val, str):
                    reqs.append(req_val)
        violations.extend(
            _check_requirement_list(
                reqs,
                section=f"tool.uv.extra-build-dependencies.{target_pkg}",
                forbid_core_optionals=False,
            )
        )

    for idx, raw_meta in enumerate(_as_list(uv_cfg.get("dependency-metadata"))):
        meta_entry = _as_dict(raw_meta)
        meta_name = meta_entry.get("name")
        if isinstance(meta_name, str):
            norm_meta = _normalize_pkg(meta_name)
            if norm_meta in FORBIDDEN_EVAL_PACKAGES:
                violations.append(
                    f"pyproject.toml [tool.uv.dependency-metadata[{idx}]]: "
                    f"forbidden google-adk[eval] package '{norm_meta}'"
                )
        violations.extend(
            _check_requirement_list(
                _as_list(meta_entry.get("requires-dist")),
                section=f"tool.uv.dependency-metadata[{idx}].requires-dist",
                forbid_core_optionals=False,
            )
        )

    uv_sources = _as_dict(uv_cfg.get("sources"))
    for src_key in uv_sources:
        norm_key = _normalize_pkg(str(src_key))
        if norm_key in FORBIDDEN_EVAL_PACKAGES:
            violations.append(
                f"pyproject.toml [tool.uv.sources]: forbidden google-adk[eval] package '{norm_key}'"
            )

    return violations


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

    tool = _as_dict(pyproject_data.get("tool"))
    violations.extend(_check_tool_uv_section(_as_dict(tool.get("uv"))))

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
