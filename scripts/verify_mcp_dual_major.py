"""Reproducible offline dual-major MCP SDK verification script (mcp 1.x and mcp 2.x).

Stdlib-only helper that builds two disposable offline virtual environments inside a temporary
directory (cleaned up unconditionally in a ``finally:`` block), installs ``.[mcp]`` paired with
``tiergate[mcp]==0.5.0`` under both ``mcp>=1.25,<2`` and ``mcp>=2,<3``, reports resolved versions,
and runs ``python -I -m pytest -q -rs tests/test_mcp_adapter.py`` requiring zero skipped tests.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SKIPPED_COUNT_RE = re.compile(r"\b(\d+)\s+skipped\b")
_PASSED_COUNT_RE = re.compile(r"\b(\d+)\s+passed\b")


@dataclass(frozen=True)
class _McpMatrixTarget:
    label: str
    mcp_spec: str
    tiergate_spec: str = "tiergate[mcp]==0.5.0"


_TARGETS: tuple[_McpMatrixTarget, ...] = (
    _McpMatrixTarget(label="mcp-1x", mcp_spec="mcp>=1.25,<2"),
    _McpMatrixTarget(label="mcp-2x", mcp_spec="mcp>=2,<3"),
)


def _offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GEMINI_API_KEY"] = ""
    env["UV_OFFLINE"] = "1"
    env["PIP_NO_INDEX"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    return env


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _run_checked(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(  # noqa: S603
        cmd,
        cwd=str(cwd),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n")
        if proc.stdout:
            sys.stderr.write(f"--- stdout ---\n{proc.stdout}\n")
        if proc.stderr:
            sys.stderr.write(f"--- stderr ---\n{proc.stderr}\n")
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {cmd[0]}")
    return proc


def _verify_target(
    *,
    uv_bin: str,
    base_tmp: Path,
    repo_root: Path,
    env: dict[str, str],
    target: _McpMatrixTarget,
) -> tuple[str, str, int]:
    venv_dir = base_tmp / target.label
    _run_checked(
        [uv_bin, "venv", str(venv_dir), "--python", "3.12"],
        cwd=repo_root,
        env=env,
    )
    py_bin = _venv_python(venv_dir)
    _run_checked(
        [
            uv_bin,
            "pip",
            "install",
            "--offline",
            "--python",
            str(py_bin),
            "-e",
            ".[mcp]",
            target.mcp_spec,
            target.tiergate_spec,
            "pytest>=8.0",
            "pytest-asyncio>=0.24",
        ],
        cwd=repo_root,
        env=env,
    )

    ver_proc = _run_checked(
        [
            str(py_bin),
            "-I",
            "-c",
            (
                "import importlib.metadata as md; "
                "print(md.version('mcp')); "
                "print(md.version('tiergate'))"
            ),
        ],
        cwd=repo_root,
        env=env,
    )
    ver_lines = [line.strip() for line in ver_proc.stdout.splitlines() if line.strip()]
    if len(ver_lines) < 2:
        raise RuntimeError(f"Unable to read resolved mcp/tiergate versions: {ver_proc.stdout!r}")
    mcp_ver, tiergate_ver = ver_lines[0], ver_lines[1]

    pytest_proc = _run_checked(
        [str(py_bin), "-I", "-m", "pytest", "-q", "-rs", "tests/test_mcp_adapter.py"],
        cwd=repo_root,
        env=env,
    )
    combined_out = f"{pytest_proc.stdout}\n{pytest_proc.stderr}"
    skipped_match = _SKIPPED_COUNT_RE.search(combined_out)
    skipped_count = int(skipped_match.group(1)) if skipped_match is not None else 0
    if skipped_count > 0 or "SKIPPED [" in combined_out:
        sys.stderr.write(combined_out)
        raise RuntimeError(
            f"{target.label} ({mcp_ver}) had {skipped_count} skipped test(s); "
            "0 skipped is required."
        )

    passed_match = _PASSED_COUNT_RE.search(combined_out)
    passed_count = int(passed_match.group(1)) if passed_match is not None else 0
    if passed_count < 1:
        sys.stderr.write(combined_out)
        raise RuntimeError(f"{target.label} ({mcp_ver}) reported 0 passed tests.")

    print(
        f"[{target.label}] mcp=={mcp_ver} tiergate=={tiergate_ver}: "
        f"{passed_count} passed, 0 skipped"
    )
    return mcp_ver, tiergate_ver, passed_count


def main() -> int:
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        sys.stderr.write("ERROR: 'uv' executable not found on PATH.\n")
        return 2

    env = _offline_env()
    base_tmp = Path(tempfile.mkdtemp(prefix="gv-m7-dual-mcp-"))
    try:
        for target in _TARGETS:
            _verify_target(
                uv_bin=uv_bin,
                base_tmp=base_tmp,
                repo_root=_REPO_ROOT,
                env=env,
                target=target,
            )
    finally:
        shutil.rmtree(base_tmp, ignore_errors=False)

    print("verify_mcp_dual_major: PASS (both mcp 1.x and mcp 2.x verified offline, 0 skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
