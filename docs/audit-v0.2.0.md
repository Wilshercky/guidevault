# guidevault v0.2.0 Pre-Release Clean-Room and Offline Verification Audit

Status: Pre-public (`PRIVATE` repository; M8 PR verification recorded below; Gate 0A still pending PR #21 merge with green `offline-gate` on `main`, opt-in `$0.50`-capped live Gemini E2E smoke on the built `0.2.0` wheel, and explicit owner Gate 0B sign-off)
Target Release: `guidevault 0.2.0`
Specification: [docs/specs/v0.2.0-runtime-mcp-public-launch.md](specs/v0.2.0-runtime-mcp-public-launch.md)
Staged Promotion Plan: [docs/promotion-plan-v0.2.0.md](promotion-plan-v0.2.0.md)

---

## 1. Release Posture and Gate 0A / Gate 0B Status

| Gate / Control | Current State | Requirement Before Public Launch |
| :--- | :--- | :--- |
| Repository visibility | `PRIVATE` | Remains `PRIVATE` through Gate 0A; flipped to `PUBLIC` only by operator in Gate 0B |
| `README.md` pre-release banner | Retained intact (`v0.2.0` pre-release notice) | Removed in a single operator-approved commit/PR immediately before tagging `v0.2.0` (Gate 0B) |
| Git tag `v0.2.0` and PyPI publish | Not tagged, not published | Executed only by operator in Gate 0B after Gate 0A sign-off |
| Companion repository (`Wilshercky/tiergate`) | Unmodified (`tiergate==0.5.0` frozen dev companion) | Remains strictly untouched |
| Live LLM / network usage in CI | `0` live calls (`GEMINI_API_KEY=""`, socket-blocked `pytest`) | Opt-in `$0.50`-capped live Gemini E2E smoke on built `0.2.0` wheel runs outside CI in Gate 0A |

---

## 2. Clean-Room and Secret Hygiene Evidence

1. **Automated clean-room scanner (`scripts/check_cleanroom.py`):**
   - Result: `PASS (0 clean-room, secret, or binary DB violations)` across all tracked source, example, documentation, SVG, script, and test files.
   - Verified zero API keys, zero private key headers, zero GCP ADC references, zero committed `.sqlite`/`.sqlite3`/`.db` files, zero `.env` secret files, zero host home paths, and zero proprietary/employer identifiers.
2. **Hero visual (`docs/assets/guidevault-architecture-hero.svg`):**
   - Valid well-formed XML SVG (`1120x430` high-contrast light card frame readable on GitHub light and dark themes).
   - Zero `<script>` elements, zero external URLs (only standard W3C SVG namespace), zero external fonts or `@import`, zero host paths, and zero em/en dashes.
   - Rendered geometry verified in Playwright WebKit at native `1120x430` across all 36 `<text>` elements: minimum inner horizontal margin `12.00px` (`>= 10px` on every card, badge, and feedback pill) and zero overlap with borders or dashed paths.
3. **Documentation hygiene (`README.md`, `docs/audit-v0.2.0.md`):**
   - Private pre-release banner retained intact at the top of `README.md`.
   - All relative Markdown links verified against repository files and all CommonMark code fences verified balanced.
   - All 11 canonical [GLOSSARY.md](../GLOSSARY.md) terms and `ADR-0001` through `ADR-0005` referenced consistently.

---

## 3. Dependency Boundary and AST Import Isolation

1. **Core 2-dependency contract (`pyproject.toml` + `uv.lock`):**
   - `[project].version == "0.2.0"` matching `guidevault.__version__ == "0.2.0"`.
   - `[project].dependencies`: strictly `pydantic>=2.12,<3` and `pyyaml>=6.0.2,<7`.
   - `[project.optional-dependencies]`: atomic extras `adk` (`google-adk>=2.17,<3`), `mcp` (`mcp>=1.25,<3`), and `text2sql` (`sqlglot>=25.0`).
   - `[dependency-groups].test`: `pytest>=8.0`, `pytest-asyncio>=0.24` (zero `tiergate`, zero optional extras).
   - `[dependency-groups].dev`: includes `test` plus `tiergate>=0.5.0,<0.6`, `ruff`, `pyright`, and `pre-commit`.
   - Zero `google-adk[eval]` or forbidden transitive packages (`google-cloud-aiplatform`, `pandas`, `nltk`, `rouge-score`, `gepa`, `openpyxl`, `xlrd`) in `pyproject.toml` or `uv.lock`.
2. **AST and standalone isolation checks:**
   - `uv run --no-sync python scripts/check_imports.py`: `PASS (0 violations)`.
   - Standalone `.venv/bin/python -I -S scripts/check_imports.py`: `PASS (0 violations)`.
   - Core modules outside `src/guidevault/adapters/` and `src/guidevault/packs/` verified free of static and dynamic imports of `google.adk`, `google.genai`, `tiergate`, `mcp`, `sqlglot`, `sqlite3`, and `guidevault.packs`.

---

## 4. Built `0.2.0` Distribution and Disposable Offline Wheel Smoke Matrix

Built offline (`UV_OFFLINE=1 PIP_NO_INDEX=1 UV_PYTHON_DOWNLOADS=never GEMINI_API_KEY="" uv build --offline`):

- Wheel: `guidevault-0.2.0-py3-none-any.whl`
- Source distribution: `guidevault-0.2.0.tar.gz`
- `.github/workflows/publish.yml` metadata inspection replay: `PASS`
  - Confirmed `Version: 0.2.0`, `guidevault/py.typed`, `LICENSE`, `console_scripts` (`guidevault = guidevault.cli:main`), and `guidevault.domain_packs` (`text2sql = guidevault.packs.text2sql:get_domain_pack`).
  - Confirmed exact core `Requires-Dist` (`pydantic`, `pyyaml`), exact atomic `Provides-Extra` (`adk`, `mcp`, `text2sql`), zero occurrences in `Requires-Dist` for both `tiergate` and `google-adk[eval]` (note: the embedded `README.md` body payload in `METADATA` documents side-by-side `tiergate` pairing and zero-`google-adk[eval]` policy while `Requires-Dist` headers have zero hits), and zero `.db`/`.sqlite` blobs in both wheel and sdist.
  - `twine check --strict dist/*`: `PASS`.

All disposable wheel installs ran from outside the repository checkout under `UV_OFFLINE=1 PIP_NO_INDEX=1 GEMINI_API_KEY=""` and cleaned up on exit:

| Wheel Install Target | Resolved Optional Versions | Isolation / Smoke Result | Unmodified Quickstart(s) Executed |
| :--- | :--- | :--- | :--- |
| Core 2-dep wheel (`guidevault-0.2.0-py3-none-any.whl`) | `pydantic==2.14.4`, `pyyaml==6.0.5` (`google.adk`, `mcp`, `sqlglot`, `tiergate` absent) | `PASS` (`guidevault --version` == `0.2.0`, lazy `GuidevaultAdkPlugin` `ImportError`, `MISSING_DOMAIN_PACK`) | `examples/python_runtime_quickstart.py` (standalone, `tiergate` skipped cleanly) and `examples/custom_pack_quickstart.py` (`PASS`) |
| `[mcp]` wheel (`mcp 1.x` standalone) | `mcp==1.30.0` (`FastMCP`; `tiergate`, `google.adk`, `sqlglot` absent) | `PASS` | `examples/mcp_guidance_quickstart.py` (standalone, `tiergate` skipped cleanly) |
| `[mcp]` wheel (`mcp 1.x` paired) | `mcp==1.30.0` (`FastMCP`) + `tiergate==0.5.0` | `PASS` | `examples/mcp_guidance_quickstart.py` (paired `wrap_mcp_client` outside `TiergateMcpGate`: allow=`PASS`, deny=`FAIL`, tool error=`PASS`) |
| `[mcp]` wheel (`mcp 2.x` standalone) | `mcp==2.4.1` (`MCPServer`; `tiergate`, `google.adk`, `sqlglot` absent) | `PASS` | `examples/mcp_guidance_quickstart.py` (standalone, `tiergate` skipped cleanly) |
| `[mcp]` wheel (`mcp 2.x` paired) | `mcp==2.4.1` (`MCPServer`) + `tiergate==0.5.0` | `PASS` | `examples/mcp_guidance_quickstart.py` (paired `wrap_mcp_client` outside `TiergateMcpGate`: allow=`PASS`, deny=`FAIL`, tool error=`PASS`) |
| `[adk]` wheel only | `google-adk==2.17.1` (`sqlglot`, `tiergate`, `mcp` absent) | `PASS` (`GuidevaultAdkPlugin` identity across top-level, shim, and adapter) | Adapter isolation smoke (`PASS`) |
| `[text2sql]` wheel only | `sqlglot==30.41.0` (`google.adk`, `tiergate`, `mcp` absent) | `PASS` (`DomainPackRegistry().get_pack("text2sql")`) | Pack isolation smoke (`PASS`) |
| `[adk,text2sql]` + `tiergate[adk]==0.5.0` | `google-adk==2.17.1`, `sqlglot==30.41.0`, `tiergate==0.5.0` | `PASS` (`session_state={}`, adversarial write blocked, DB bytes unchanged) | `examples/adk_tiergate_quickstart.py` (perturbed-seed `sql.sqlite_query` passed: `seed42=195`, `seed1337=195`) |

---

## 5. Dual-Major MCP SDK Verification (`scripts/verify_mcp_dual_major.py`)

Executed completely offline (`UV_OFFLINE=1 PIP_NO_INDEX=1 GEMINI_API_KEY=""`):

- `[mcp-1x]`: `mcp==1.30.0`, `tiergate==0.5.0` -> `84 passed, 0 skipped`
- `[mcp-2x]`: `mcp==2.4.1`, `tiergate==0.5.0` -> `84 passed, 0 skipped`
- Temp environments removed unconditionally on exit.

---

## 6. Offline Test Suite and Static Gate Evidence

| Verification Gate | Result |
| :--- | :--- |
| Isolated 2-dep core test group (`uv sync --frozen --no-dev --group test --no-extra adk --no-extra mcp --no-extra text2sql` + `.venv/bin/pytest -rs` + post-test absence check) | `PASS`: `1061 passed, 40 skipped` (`0` collection errors; `google`/`google.adk`, `sqlglot`, `tiergate`, `mcp` absent post-test) |
| Full dev + all extras `make check` (`ruff check`, `ruff format --check`, strict `pyright`, `check_imports.py`, `check_cleanroom.py`, socket-blocked `pytest`) | `PASS`: `ruff` clean (`77 files already formatted`), strict `pyright` `0/0/0`, `check_imports` `PASS`, `check_cleanroom` `PASS`, `1135 passed, 0 skipped` |
| Standalone `.venv/bin/python -I -S scripts/check_imports.py` | `PASS` (core/adapter isolation and zero `google-adk[eval]` verified) |
| `uv run --no-sync pre-commit run --all-files` | `PASS` (all 5 hooks passed) |

---

## 7. Remaining Gate 0A / Gate 0B Actions

1. **Gate 0A (Private Pre-Release Prerequisites):**
   - Merge Draft PR `#21` into `main` and confirm required `offline-gate` CI passes on `main`.
   - Complete the opt-in `$0.50`-capped live Gemini E2E smoke test on the built `guidevault-0.2.0` wheel outside offline CI.
   - Obtain explicit owner sign-off on the M8 audit and live E2E evidence before entering Gate 0B.
2. **Gate 0B (Operator-Only Release Execution):**
   - Remove the `README.md` private pre-release banner in a single operator-approved commit/PR immediately before tagging `v0.2.0`.
   - Flip `Wilshercky/guidevault` visibility from `PRIVATE` to `PUBLIC`.
   - Configure PyPI Trusted Publishing, tag and publish GitHub Release `v0.2.0`, and verify clean public installs from PyPI across core plus all three extras (`guidevault==0.2.0`, `guidevault[adk]==0.2.0`, `guidevault[mcp]==0.2.0`, and `guidevault[text2sql]==0.2.0`).
3. **Promotional Waves Hold:**
   - Do not begin promotional Waves 1 through 3 until both Gate 0B post-publish verification is complete and companion `tiergate v0.5.0` Wave 2 has settled.
