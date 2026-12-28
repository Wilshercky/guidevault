"""M5 Red-Green TDD tests for 2-dep core decoupling, ADK lazy compat, and demo_app diagnostics."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.models import EvalExitCode
from guidevault.promote import promote_review_note
from guidevault.vault import init_vault
from tests._optional_deps import has_google_adk, has_sqlglot, has_tiergate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )


def _blocker_snippet(blocked_prefixes: tuple[str, ...]) -> str:
    prefixes_literal = repr(blocked_prefixes)
    return (
        "import importlib.abc, sys\n"
        f"_BLOCKED = {prefixes_literal}\n"
        "for _k in list(sys.modules):\n"
        "    if any(_k == p or _k.startswith(p + '.') for p in _BLOCKED):\n"
        "        sys.modules.pop(_k, None)\n"
        "class _BlockOptional(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in _BLOCKED:\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                raise ModuleNotFoundError(\n"
        "                    f'No module named {fullname!r}', name=fullname\n"
        "                )\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockOptional())\n"
    )


def _none_spec_blocker_snippet(blocked_prefixes: tuple[str, ...]) -> str:
    """Block optional packages by making find_spec return None (emulates real uninstalled env)."""
    prefixes_literal = repr(blocked_prefixes)
    return (
        "import importlib.abc, sys\n"
        f"_BLOCKED = {prefixes_literal}\n"
        "for _k in list(sys.modules):\n"
        "    if any(_k == p or _k.startswith(p + '.') for p in _BLOCKED):\n"
        "        sys.modules.pop(_k, None)\n"
        "class _HideOptional(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in _BLOCKED:\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                return None\n"
        "        return None\n"
        "_orig_meta = list(sys.meta_path)\n"
        "class _FilteredMeta(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix in _BLOCKED:\n"
        "            if fullname == prefix or fullname.startswith(prefix + '.'):\n"
        "                return None\n"
        "        for finder in _orig_meta:\n"
        "            if hasattr(finder, 'find_spec'):\n"
        "                spec = finder.find_spec(fullname, path, target)\n"
        "                if spec is not None:\n"
        "                    return spec\n"
        "        return None\n"
        "sys.meta_path[:] = [_FilteredMeta()]\n"
    )


def test_pyproject_declares_2_dep_core_atomic_extras_and_dev_only_tiergate() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["version"] == "0.1.1"
    assert project["dependencies"] == ["pydantic>=2.12,<3", "pyyaml>=6.0.2,<7"]

    extras = project["optional-dependencies"]
    assert extras["adk"] == ["google-adk>=2.17,<3"]
    assert extras["mcp"] == ["mcp>=1.25,<3"]
    assert extras["text2sql"] == ["sqlglot>=25.0"]
    assert set(extras.keys()) == {"adk", "mcp", "text2sql"}

    groups = data["dependency-groups"]
    test_group = groups["test"]
    assert "pytest>=8.0" in test_group
    assert "pytest-asyncio>=0.24" in test_group
    assert not any(isinstance(item, str) and "tiergate" in item.lower() for item in test_group)

    dev_group = groups["dev"]
    assert any(isinstance(item, str) and item == "tiergate>=0.5.0,<0.6" for item in dev_group)


def test_safe_python312_absence_check_handles_missing_google_parent() -> None:
    code = (
        _none_spec_blocker_snippet(("google", "sqlglot", "tiergate", "mcp"))
        + "import importlib.util\n"
        + "try:\n"
        + "    importlib.util.find_spec('google.adk')\n"
        + "except ModuleNotFoundError:\n"
        + "    pass\n"
        + "else:\n"
        + "    raise AssertionError('Expected bare find_spec to raise when google is absent')\n"
        + "assert (\n"
        + "    importlib.util.find_spec('google') is None\n"
        + "    or importlib.util.find_spec('google.adk') is None\n"
        + ")\n"
        + "assert importlib.util.find_spec('sqlglot') is None\n"
        + "assert importlib.util.find_spec('tiergate') is None\n"
        + "assert importlib.util.find_spec('mcp') is None\n"
        + "import guidevault\n"
        + "import guidevault.adapters\n"
        + "assert guidevault.__version__ == '0.1.1'\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr


def test_lazy_guidevault_adk_plugin_missing_extra_raises_actionable_import_error() -> None:
    code = (
        _blocker_snippet(("google", "google.adk", "google.genai"))
        + "import sys, guidevault\n"
        + "assert 'google.adk' not in sys.modules\n"
        + "for label, fn in (\n"
        + "    ('top-level', lambda: getattr(guidevault, 'GuidevaultAdkPlugin')),\n"
        + "    (\n"
        + "        'shim',\n"
        + "        lambda: __import__(\n"
        + "            'guidevault.adk_plugin', fromlist=['GuidevaultAdkPlugin']\n"
        + "        ).GuidevaultAdkPlugin,\n"
        + "    ),\n"
        + "    (\n"
        + "        'adapter',\n"
        + "        lambda: __import__(\n"
        + "            'guidevault.adapters.adk', fromlist=['GuidevaultAdkPlugin']\n"
        + "        ).GuidevaultAdkPlugin,\n"
        + "    ),\n"
        + "):\n"
        + "    try:\n"
        + "        fn()\n"
        + "    except ImportError as exc:\n"
        + "        assert \"pip install 'guidevault[adk]'\" in str(exc), f'{label}: {exc}'\n"
        + "    else:\n"
        + "        raise AssertionError(f'{label}: expected ImportError without google-adk')\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
def test_adk_plugin_relocation_preserves_exact_class_identity_and_lazy_namespace() -> None:
    import guidevault
    import guidevault.adapters
    import guidevault.adapters.adk
    import guidevault.adk_plugin

    assert (
        guidevault.GuidevaultAdkPlugin
        is guidevault.adk_plugin.GuidevaultAdkPlugin
        is guidevault.adapters.adk.GuidevaultAdkPlugin
    )
    assert (
        guidevault.adk_plugin.DEFAULT_MAX_INVOCATIONS
        == guidevault.adapters.adk.DEFAULT_MAX_INVOCATIONS
        == 1000
    )
    assert (
        guidevault.adk_plugin.DEFAULT_MAX_EVENTS_PER_INVOCATION
        == guidevault.adapters.adk.DEFAULT_MAX_EVENTS_PER_INVOCATION
        == 500
    )
    assert callable(guidevault.adapters.adk.run_adk_app_eval)

    # Importing guidevault.adapters namespace alone must never eagerly pull in google.adk or mcp.
    code = (
        "import sys, guidevault.adapters\n"
        "assert 'google.adk' not in sys.modules\n"
        "assert 'mcp' not in sys.modules\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr


def test_run_adk_app_eval_missing_extra_raises_eval_runtime_error_and_cli_exit_2(
    tmp_path: Path,
) -> None:
    # Seed a valid promoted vault so CLI reaches run_adk_app_eval (not an earlier validation error).
    vault = init_vault(tmp_path / "vault")
    sweeps_dir = vault / "world" / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)
    (sweeps_dir / "reg.yaml").write_text(
        "name: reg\nslices:\n  - slice_id: emea\n    params:\n      region: EMEA\n",
        encoding="utf-8",
    )
    note_path = vault / "inbox" / "rev_adk_missing.md"
    note_path.write_text(
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_m5_01\n"
        "target_card_id: card_m5_eval\n"
        "title: Exclude refunds\n"
        "domain: commerce\n"
        "tags: [revenue]\n"
        "status: draft\n"
        'prompt_template: "Compute revenue for {{region}}."\n'
        "sweep_profile: reg\n"
        "---\n\n"
        "## 1. What went wrong\nRefunds were included.\n\n"
        "## 2. General rule\nAlways exclude refunded orders.\n\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        "```yaml invariants\n"
        "- id: inv_resp\n"
        "  label: Mentions revenue\n"
        "  kind: core.response_includes_pattern\n"
        "  params:\n"
        '    pattern: "revenue"\n'
        "```\n\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n<!-- Optional -->\n\n"
        "## 5. Human sign-off\n- Reviewer: `@alice`\n- [x] Approved\n",
        encoding="utf-8",
    )
    promote_review_note(vault, note_path, approved_by="alice", note="approved")

    code = (
        _blocker_snippet(("google", "google.adk", "google.genai"))
        + "from guidevault.cli import main as cli_main\n"
        + "from guidevault.errors import EvalRuntimeError\n"
        + "from guidevault.evaluator import run_adk_app_eval\n"
        + "try:\n"
        + "    run_adk_app_eval('dummy.mod:app', [])\n"
        + "except EvalRuntimeError as exc:\n"
        + "    assert exc.code == 'EVAL_RUNTIME_ERROR'\n"
        + "    assert \"pip install 'guidevault[adk]'\" in str(exc), str(exc)\n"
        + "else:\n"
        + "    raise AssertionError('Expected EvalRuntimeError')\n"
        + "rc = cli_main([\n"
        + f"    'eval', '--vault', {str(vault)!r}, '--card', 'card_m5_eval',\n"
        + "    '--app', 'dummy.mod:app',\n"
        + "])\n"
        + f"assert rc == {int(EvalExitCode.ERROR)}, rc\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr
    assert "EVAL_RUNTIME_ERROR" in proc.stderr
    assert "pip install 'guidevault[adk]'" in proc.stderr

    # Sanity check direct CLI help works in current process too.
    assert cli_main(["--version"]) == 0


def test_demo_app_missing_sqlglot_raises_actionable_import_error() -> None:
    code = (
        _blocker_snippet(("sqlglot",))
        + "try:\n"
        + "    import guidevault.packs.text2sql.demo_app\n"
        + "except ImportError as exc:\n"
        + "    msg = str(exc)\n"
        + "    assert 'sqlglot' in msg, msg\n"
        + "    assert \"pip install 'guidevault[adk,text2sql]'\" in msg, msg\n"
        + "    assert 'tiergate[adk]>=0.5.0,<0.6' in msg, msg\n"
        + "else:\n"
        + "    raise AssertionError('Expected ImportError when sqlglot is absent')\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(not has_sqlglot(), reason="requires optional extra guidevault[text2sql]")
def test_demo_app_missing_tiergate_and_google_adk_raise_actionable_import_errors(
    tmp_path: Path,
) -> None:
    # 1. Missing tiergate -> actionable ImportError (no ungated fallback)
    code_no_tg = (
        _blocker_snippet(("tiergate",))
        + "from guidevault.packs.text2sql.demo_app import (\n"
        + "    build_demo_app,\n"
        + "    build_text2sql_tool_policy,\n"
        + ")\n"
        + "try:\n"
        + "    build_text2sql_tool_policy()\n"
        + "except ImportError as exc:\n"
        + "    msg = str(exc)\n"
        + "    assert 'tiergate' in msg, msg\n"
        + "    assert 'tiergate[adk]>=0.5.0,<0.6' in msg, msg\n"
        + "else:\n"
        + "    raise AssertionError('Expected ImportError for tool policy without tiergate')\n"
        + "try:\n"
        + f"    build_demo_app({str(tmp_path / 'v')!r}, {str(tmp_path / 'd.sqlite')!r})\n"
        + "except ImportError as exc:\n"
        + "    msg = str(exc)\n"
        + "    assert 'tiergate' in msg or 'google-adk' in msg, msg\n"
        + "    assert 'tiergate[adk]>=0.5.0,<0.6' in msg, msg\n"
        + "else:\n"
        + "    raise AssertionError('Expected ImportError for build_demo_app without tiergate')\n"
    )
    proc_tg = _run_python(code_no_tg)
    assert proc_tg.returncode == 0, proc_tg.stderr

    # 2. Missing google-adk -> actionable ImportError on ScriptedText2SqlLlm & build_demo_app
    code_no_adk = (
        _blocker_snippet(("google", "google.adk", "google.genai"))
        + "from guidevault.packs.text2sql.demo_app import ScriptedText2SqlLlm, build_demo_app\n"
        + "try:\n"
        + "    ScriptedText2SqlLlm()\n"
        + "except ImportError as exc:\n"
        + "    msg = str(exc)\n"
        + "    assert 'google-adk' in msg, msg\n"
        + "    assert \"pip install 'guidevault[adk,text2sql]'\" in msg, msg\n"
        + "else:\n"
        + "    raise AssertionError('Expected ImportError for ScriptedText2SqlLlm')\n"
        + "try:\n"
        + f"    build_demo_app({str(tmp_path / 'v')!r}, {str(tmp_path / 'd.sqlite')!r})\n"
        + "except ImportError as exc:\n"
        + "    msg = str(exc)\n"
        + "    assert 'google-adk' in msg, msg\n"
        + "    assert \"pip install 'guidevault[adk,text2sql]'\" in msg, msg\n"
        + "else:\n"
        + "    raise AssertionError('Expected ImportError for build_demo_app without google-adk')\n"
    )
    proc_adk = _run_python(code_no_adk)
    assert proc_adk.returncode == 0, proc_adk.stderr


@pytest.mark.skipif(
    not (has_sqlglot() and has_google_adk() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] + tiergate[adk]",
)
async def test_demo_app_positive_path_with_adk_text2sql_and_tiergate(tmp_path: Path) -> None:
    from guidevault.packs.text2sql.demo_app import build_demo_app, run_demo_prompt_offline
    from guidevault.packs.text2sql.fixture import build_acme_commerce_db
    from guidevault.packs.text2sql.scenarios import seed_acme_vault

    db_path = build_acme_commerce_db(tmp_path / "acme.sqlite", seed=42)
    vault = seed_acme_vault(tmp_path / "vault", promote_all=True, approved_by="sme_alice")
    bundle = build_demo_app(vault, db_path)
    res = await run_demo_prompt_offline(
        bundle,
        prompt=(
            "List the top 3 customers by net revenue in EMEA for 2026-Q1 "
            "(2026-01-01 to 2026-04-01)."
        ),
    )
    assert res.session_state == {}
    assert any(c.get("name") == "run_sql" for c in res.record.tool_calls)
    assert any(ref.card_id == "net_revenue_top_customers" for ref in res.record.injected_cards)
