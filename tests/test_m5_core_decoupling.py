"""M5 Red-Green TDD tests for 2-dep core decoupling, ADK lazy compat, and demo_app diagnostics."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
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
    assert project["version"] == "0.2.0"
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
        + "assert guidevault.__version__ == '0.2.0'\n"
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
def test_n1_adk_plugin_shim_delegates_buffer_constants_dynamically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import guidevault.adapters.adk as adk_adapter
    import guidevault.adk_plugin as adk_shim

    monkeypatch.setattr(adk_adapter, "DEFAULT_MAX_INVOCATIONS", 7)
    monkeypatch.setattr(adk_adapter, "DEFAULT_MAX_EVENTS_PER_INVOCATION", 8)

    assert adk_shim.DEFAULT_MAX_INVOCATIONS == 7
    assert adk_shim.DEFAULT_MAX_EVENTS_PER_INVOCATION == 8


def test_n1_adk_plugin_shim_constants_raise_actionable_import_error_without_adk() -> None:
    code = (
        _blocker_snippet(("google", "google.adk", "google.genai"))
        + "import guidevault.adk_plugin as shim\n"
        + "for attr in ('DEFAULT_MAX_INVOCATIONS', 'DEFAULT_MAX_EVENTS_PER_INVOCATION'):\n"
        + "    try:\n"
        + "        getattr(shim, attr)\n"
        + "    except ImportError as exc:\n"
        + "        assert \"pip install 'guidevault[adk]'\" in str(exc), f'{attr}: {exc}'\n"
        + "    else:\n"
        + "        raise AssertionError(f'{attr}: expected ImportError without google-adk')\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(
    not (has_sqlglot() and has_google_adk() and has_tiergate()),
    reason="requires guidevault[adk,text2sql] + tiergate[adk]",
)
def test_b3_demo_app_installed_wheel_positive_path(tmp_path: Path) -> None:
    uv_bin = shutil.which("uv")
    assert uv_bin is not None, "uv executable is required for installed-wheel test"

    lock_data = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    tiergate_ver = next(
        pkg["version"] for pkg in lock_data["package"] if pkg.get("name") == "tiergate"
    )

    dist_dir = REPO_ROOT / "dist"
    dist_existed_before = dist_dir.exists()
    dist_entries_before = (
        sorted(p.name for p in dist_dir.iterdir())
        if dist_existed_before and dist_dir.is_dir()
        else []
    )

    offline_env = {
        **os.environ,
        "GEMINI_API_KEY": "",
        "UV_OFFLINE": "1",
        "PIP_NO_INDEX": "1",
    }
    wheel_dir = tmp_path / "wheel_dist"
    wheel_dir.mkdir()
    build_proc = subprocess.run(  # noqa: S603
        [uv_bin, "build", "--wheel", "--offline", "--out-dir", str(wheel_dir)],
        cwd=REPO_ROOT,
        env=offline_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert build_proc.returncode == 0, build_proc.stderr
    wheels = sorted(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    wheel_path = wheels[0]

    venv_dir = tmp_path / "paired_venv"
    venv_proc = subprocess.run(  # noqa: S603
        [uv_bin, "venv", "--offline", "--python", "3.12", str(venv_dir)],
        env=offline_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert venv_proc.returncode == 0, venv_proc.stderr

    sync_env = {
        **offline_env,
        "UV_PROJECT_ENVIRONMENT": str(venv_dir),
    }
    sync_env.pop("VIRTUAL_ENV", None)
    sync_env.pop("UV_NO_DEV", None)
    sync_proc = subprocess.run(  # noqa: S603
        [
            uv_bin,
            "sync",
            "--frozen",
            "--offline",
            "--no-install-project",
            "--extra",
            "adk",
            "--extra",
            "text2sql",
            "--group",
            "dev",
            "--python",
            "3.12",
        ],
        cwd=REPO_ROOT,
        env=sync_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert sync_proc.returncode == 0, sync_proc.stderr

    venv_python = venv_dir / "bin" / "python"
    install_proc = subprocess.run(  # noqa: S603
        [
            uv_bin,
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--python",
            str(venv_python),
            str(wheel_path),
        ],
        env=offline_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert install_proc.returncode == 0, install_proc.stderr

    check_proc = subprocess.run(  # noqa: S603
        [
            uv_bin,
            "pip",
            "check",
            "--python",
            str(venv_python),
        ],
        env=offline_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert check_proc.returncode == 0, check_proc.stderr

    smoke_code = (
        "import asyncio, importlib.metadata, socket, tempfile\n"
        "from pathlib import Path\n"
        "def _block(*args, **kwargs):\n"
        "    raise RuntimeError('Outbound sockets blocked in wheel smoke')\n"
        "socket.socket.connect = _block\n"
        "socket.create_connection = _block\n"
        "import guidevault\n"
        "gv_file = Path(guidevault.__file__).resolve()\n"
        "assert 'site-packages' in gv_file.parts, str(gv_file)\n"
        f"assert gv_file.is_relative_to(Path({str(venv_dir)!r}).resolve()), gv_file\n"
        f"assert not gv_file.is_relative_to(Path({str(REPO_ROOT / 'src')!r}).resolve()), gv_file\n"
        f"assert importlib.metadata.version('tiergate') == {tiergate_ver!r}\n"
        "from guidevault.packs.text2sql.demo_app import build_demo_app, run_demo_prompt_offline\n"
        "from guidevault.packs.text2sql.fixture import build_acme_commerce_db\n"
        "from guidevault.packs.text2sql.scenarios import seed_acme_vault\n"
        "async def _main():\n"
        "    with tempfile.TemporaryDirectory() as td:\n"
        "        root = Path(td)\n"
        "        db_path = build_acme_commerce_db(root / 'acme.sqlite', seed=42)\n"
        "        vault = seed_acme_vault(\n"
        "            root / 'vault', promote_all=True, approved_by='sme_alice'\n"
        "        )\n"
        "        bundle = build_demo_app(vault, db_path)\n"
        "        res = await run_demo_prompt_offline(\n"
        "            bundle,\n"
        "            prompt=(\n"
        "                'List the top 3 customers by net revenue in EMEA for 2026-Q1 '\n"
        "                '(2026-01-01 to 2026-04-01).'\n"
        "            ),\n"
        "        )\n"
        "        assert res.session_state == {}, res.session_state\n"
        "        tool_names = [c.get('name') for c in res.record.tool_calls]\n"
        "        assert tool_names == ['run_sql'], tool_names\n"
        "        cards = sorted(ref.card_id for ref in res.record.injected_cards)\n"
        "        expected_cards = [\n"
        "            'net_revenue_top_customers',\n"
        "            'no_join_fanout_order_metrics',\n"
        "            'recognized_date_weighted_margin',\n"
        "        ]\n"
        "        assert cards == expected_cards, cards\n"
        "asyncio.run(_main())\n"
    )
    smoke_proc = subprocess.run(  # noqa: S603
        [str(venv_python), "-I", "-c", smoke_code],
        env=offline_env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert smoke_proc.returncode == 0, smoke_proc.stderr
    assert dist_dir.exists() == dist_existed_before
    if dist_existed_before and dist_dir.is_dir():
        assert sorted(p.name for p in dist_dir.iterdir()) == dist_entries_before


def _extract_publish_metadata_script() -> str:
    wf_text = (REPO_ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    match = re.search(
        r"Inspect built wheel and sdist metadata and contents\s*\n"
        r"\s*run:\s*\|\s*\n"
        r"\s*uv run --no-project python - <<'PY'\s*\n"
        r"(.*?)\n\s*PY\b",
        wf_text,
        re.DOTALL,
    )
    assert match is not None, "Unable to locate metadata check snippet in publish.yml"
    lines = match.group(1).splitlines()
    return "\n".join(line[10:] if line.startswith(" " * 10) else line for line in lines) + "\n"


def _make_synthetic_dists(work_dir: Path, metadata_text: str) -> None:
    dist_dir = work_dir / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / "pyproject.toml", work_dir / "pyproject.toml")

    whl_path = dist_dir / "guidevault-0.2.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_path, "w") as zf:
        zf.writestr("guidevault/__init__.py", '__version__ = "0.2.0"\n')
        zf.writestr("guidevault/py.typed", "")
        zf.writestr("guidevault-0.2.0.dist-info/METADATA", metadata_text)
        zf.writestr("guidevault-0.2.0.dist-info/licenses/LICENSE", "Apache-2.0\n")
        zf.writestr(
            "guidevault-0.2.0.dist-info/entry_points.txt",
            "[console_scripts]\n"
            "guidevault = guidevault.cli:main\n\n"
            "[guidevault.domain_packs]\n"
            "text2sql = guidevault.packs.text2sql:get_domain_pack\n",
        )

    sdist_path = dist_dir / "guidevault-0.2.0.tar.gz"
    with tarfile.open(sdist_path, "w:gz") as tf:
        for member_name in ("PKG-INFO", "LICENSE", "README.md", "pyproject.toml"):
            src_file = work_dir / f"_tmp_{member_name}"
            src_file.write_text("ok\n", encoding="utf-8")
            tf.add(src_file, arcname=f"guidevault-0.2.0/{member_name}")
            src_file.unlink()


def test_n2_publish_metadata_gate_rejects_extra_marker_and_unbounded_requirement(
    tmp_path: Path,
) -> None:
    script = _extract_publish_metadata_script()
    valid_meta = (
        "Metadata-Version: 2.4\n"
        "Name: guidevault\n"
        "Version: 0.2.0\n"
        "Requires-Dist: pydantic<3,>=2.12\n"
        "Requires-Dist: pyyaml<7,>=6.0.2\n"
        "Provides-Extra: adk\n"
        "Requires-Dist: google-adk<3,>=2.17; extra == 'adk'\n"
        "Provides-Extra: mcp\n"
        "Requires-Dist: mcp<3,>=1.25; extra == 'mcp'\n"
        "Provides-Extra: text2sql\n"
        "Requires-Dist: sqlglot>=25.0; extra == 'text2sql'\n"
    )

    # 1. Valid exact metadata passes
    ok_dir = tmp_path / "ok"
    _make_synthetic_dists(ok_dir, valid_meta)
    proc_ok = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=ok_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr

    # 2. Tampered extra marker ("fourth") must FAIL
    fourth_meta = valid_meta.replace(
        "Provides-Extra: adk\n",
        "Provides-Extra: fourth\n"
        "Requires-Dist: google-adk; extra == 'fourth'\n"
        "Provides-Extra: adk\n",
    )
    fourth_dir = tmp_path / "fourth"
    _make_synthetic_dists(fourth_dir, fourth_meta)
    proc_fourth = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=fourth_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_fourth.returncode != 0, "Expected metadata gate to reject unexpected extra 'fourth'"

    # 3. Unbounded requirement ("google-adk;") must FAIL
    unbounded_meta = valid_meta.replace(
        "Requires-Dist: google-adk<3,>=2.17; extra == 'adk'\n",
        "Requires-Dist: google-adk; extra == 'adk'\n",
    )
    unbounded_dir = tmp_path / "unbounded"
    _make_synthetic_dists(unbounded_dir, unbounded_meta)
    proc_unbounded = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        cwd=unbounded_dir,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_unbounded.returncode != 0, (
        "Expected metadata gate to reject unbounded 'google-adk;' requirement"
    )


def test_r2_b1_importlib_dunder_annotations_targets_branches_and_forward_globals(
    tmp_path: Path,
) -> None:
    from scripts.check_imports import check_source_tree

    def _check_single(rel_path: str, code: str) -> list[str]:
        case_dir = tmp_path / rel_path.replace("/", "_").replace(".", "_")
        target = case_dir / "src" / "guidevault" / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code, encoding="utf-8")
        return check_source_tree(case_dir)

    forbidden_cases: tuple[tuple[str, str], ...] = (
        (
            "importlib_dunder_fn.py",
            "import importlib\n"
            "def load_module() -> object:\n"
            '    return importlib.__import__("mcp")\n',
        ),
        (
            "from_importlib_dunder.py",
            'from importlib import __import__ as imp\nimp("mcp")\n',
        ),
        (
            "importlib_alias_dunder.py",
            'import importlib as il\nil.__import__("mcp")\n',
        ),
        (
            "assigned_importlib_dunder.py",
            'import importlib\nimp = importlib.__import__\nimp("mcp")\n',
        ),
        (
            "param_annotation.py",
            'def f(x: __import__("mcp").ClientSession) -> None:\n    pass\n',
        ),
        (
            "return_annotation.py",
            'def f() -> __import__("mcp").ClientSession:\n    pass\n',
        ),
        (
            "ann_assign.py",
            'x: __import__("mcp").ClientSession\n',
        ),
        (
            "assign_target.py",
            '__import__("mcp").flag = True\n',
        ),
        (
            "branch_type_checking.py",
            "import importlib\n"
            "from typing import TYPE_CHECKING\n"
            'target = "mcp"\n'
            "if TYPE_CHECKING:\n"
            '    target = "math"\n'
            "def load_module() -> object:\n"
            "    return importlib.import_module(target)\n",
        ),
        (
            "self_reassign_concat.py",
            'import importlib\ntarget = "m"\ntarget = target + "cp"\n'
            "importlib.import_module(target)\n",
        ),
        (
            "mixed_fromlist.py",
            'def f(dyn: str) -> object:\n    return __import__("google", fromlist=["adk", dyn])\n',
        ),
        (
            "constant_fstring.py",
            'import importlib\np = "m"\nimportlib.import_module(f"{p}cp")\n',
        ),
        (
            "forward_global.py",
            "import importlib\n"
            "def f() -> object:\n"
            "    return importlib.import_module(G)\n"
            'G = "mcp"\n',
        ),
    )

    for filename, snippet in forbidden_cases:
        violations = _check_single(filename, snippet)
        assert violations, f"Expected violation for {filename}, got []"

    # Positive control: safe straight-line reassignment passes cleanly
    safe_violations = _check_single(
        "safe_reassign.py",
        'import importlib\ntarget = "mcp"\ntarget = "math"\nimportlib.import_module(target)\n',
    )
    assert safe_violations == [], f"Unexpected violation for safe reassignment: {safe_violations}"


def test_r2_b2_rejects_tool_uv_eval_and_forbidden_declarations(tmp_path: Path) -> None:
    from scripts.check_imports import check_lockfile

    lockfile = tmp_path / "uv.lock"
    lockfile.write_text('version = 1\n[[package]]\nname = "pydantic"\n', encoding="utf-8")

    uv_cases: tuple[tuple[str, str, str], ...] = (
        (
            "override_eval",
            '[tool.uv]\noverride-dependencies = ["google-adk[eval]>=2.17"]\n',
            "google-adk[eval]",
        ),
        (
            "dev_deps_pandas",
            '[tool.uv]\ndev-dependencies = ["pandas>=2.0"]\n',
            "pandas",
        ),
        (
            "extra_build_list",
            '[tool.uv.extra-build-dependencies]\nguidevault = ["pandas"]\n',
            "pandas",
        ),
        (
            "extra_build_table",
            '[tool.uv.extra-build-dependencies]\nguidevault = [{ requirement = "pandas" }]\n',
            "pandas",
        ),
        (
            "constraint_deps",
            '[tool.uv]\nconstraint-dependencies = ["nltk>=3.8"]\n',
            "nltk",
        ),
        (
            "build_constraint_deps",
            '[tool.uv]\nbuild-constraint-dependencies = ["openpyxl>=3.1"]\n',
            "openpyxl",
        ),
        (
            "dep_metadata",
            '[[tool.uv.dependency-metadata]]\nname = "demo"\nrequires-dist = ["gepa>=0.1"]\n',
            "gepa",
        ),
        (
            "pip_override",
            '[tool.uv.pip]\noverride-dependencies = ["rouge-score>=0.1"]\n',
            "rouge-score",
        ),
        (
            "sources_eval_pkg",
            '[tool.uv.sources]\npandas = { index = "internal" }\n',
            "pandas",
        ),
    )

    for label, uv_toml, expected_token in uv_cases:
        pp = tmp_path / f"pp_{label}.toml"
        pp.write_text(
            '[project]\nname = "guidevault"\ndependencies = ["pydantic>=2.12,<3"]\n\n' + uv_toml,
            encoding="utf-8",
        )
        violations = check_lockfile(pp, lockfile)
        assert any(expected_token in v for v in violations), (
            f"Expected {expected_token!r} violation for {label}, got {violations}"
        )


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
