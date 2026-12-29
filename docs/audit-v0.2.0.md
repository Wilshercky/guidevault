# guidevault v0.2.0 Pre-Release Clean-Room and Offline Verification Audit

Status: Pre-public (`PRIVATE` repository; Gate 0A COMPLETE with owner approval for this Gate 0B pre-public PR removing the `README.md` banner and closing `N6` and `N7`; operator-only Gate 0B release execution steps remain PENDING)
Target Release: `guidevault 0.2.0`
Specification: [docs/specs/v0.2.0-runtime-mcp-public-launch.md](specs/v0.2.0-runtime-mcp-public-launch.md)
Staged Promotion Plan: [docs/promotion-plan-v0.2.0.md](promotion-plan-v0.2.0.md)

---

## 1. Release Posture and Gate 0A / Gate 0B Status

| Gate / Control | Current State | Requirement Before Public Launch |
| :--- | :--- | :--- |
| Gate 0A (M8 merge + `$0.50`-capped live Gemini E2E + owner sign-off) | **COMPLETE** | M8 PR `#21` merged at `1aa66f7a79f8ed800f1384915d33d71bb1facf48` (`Offline CI` run `52487788963` `completed`/`success`), `$0.50`-capped live Gemini E2E smoke passed (`$0.252363` conservative upper bound), and owner approved this Gate 0B pre-public PR |
| `README.md` pre-release banner + Astra R2 `N6`/`N7` | **COMPLETE (this PR)** | Private pre-release banner removed from `README.md`; hero SVG ADK caption updated (`N6`); `_parse_finite_number` catches `OverflowError` (`N7`) |
| Repository visibility | `PRIVATE` (**PENDING**) | Flipped from `PRIVATE` to `PUBLIC` by operator only after this pre-public PR merges with green `offline-gate` on `main` |
| PyPI Trusted Publisher (OIDC), tag `v0.2.0`, GitHub Release `v0.2.0` | **PENDING** | Operator-only Gate 0B steps matching `.github/workflows/publish.yml` |
| Companion repository (`Wilshercky/tiergate`) | Unmodified (`tiergate==0.5.0` frozen dev companion) | Remains strictly untouched |
| Live LLM / network usage in CI | `0` live calls (`GEMINI_API_KEY=""`, socket-blocked `pytest`) | Offline CI remains strictly offline; Gate 0A opt-in live Gemini E2E ran outside CI |

---

## 2. Gate 0A Completion Evidence

1. **M8 PR `#21` merge and `main` CI gate:**
   - Merged at `1aa66f7a79f8ed800f1384915d33d71bb1facf48` (Issue `#16` closed).
   - GitHub Actions `Offline CI` run `52487788963` finished `completed`/`success` on `main`.
2. **Opt-in `$0.50`-capped live Gemini E2E smoke on built `0.2.0` wheel from `1aa66f7a` (`gemini-4-neon`, `temperature=0.0`, personal AI Studio only):**
   - **Core-only 2-dep venv:** `PASS` (`pydantic 2.14.4`, `PyYAML 6.0.5`, optional deps absent, zero eager forbidden imports, `MISSING_DOMAIN_PACK`, `guidevault[adk]` `ImportError`).
   - **Scenario A (L2 Text2SQL perturbed-seed oracle):** `70/70` on `seed=42` and `70/70` on perturbed `seed=1337` (`net_revenue_top_customers` `22/22`, `no_join_fanout_order_metrics` `24/24`, `recognized_date_weighted_margin` `24/24`, `1` `run_sql` per slice).
   - **Scenario B (L3-lite ADK + `tiergate` pairing):** `GuidevaultAdkPlugin` executed ahead of `TiergateAdkPlugin` on `20/20` callbacks, with deterministic `DELETE` `policy_denied`, `0` SQLite executions, and unchanged DB SHA-256 hashes.
   - **Scenario C (plain-Python runtime + generic target eval):** `GuidanceRuntime` + `guidevault eval --target` `6/6` `PASS` with zero `google.adk` modules loaded.
   - **Budget and secret hygiene:** `20` total LLM calls (`49,245` tokens) at `$0.252363` conservative upper bound (well under the `$0.50` cap); `0` key matches across `63` scanned files.
3. **Owner Gate 0B pre-public approval:**
   - Owner explicitly approved opening this Gate 0B pre-public PR to remove the `README.md` private pre-release banner and close Astra R2 findings `N6` and `N7`.

---

## 3. Clean-Room and Secret Hygiene Evidence

1. **Automated clean-room scanner (`scripts/check_cleanroom.py`):**
   - Result: `PASS (0 clean-room, secret, or binary DB violations)` across all tracked source, example, documentation, SVG, script, and test files.
   - Verified zero API keys, zero private key headers, zero GCP ADC references, zero committed `.sqlite`/`.sqlite3`/`.db` files, zero `.env` secret files, zero host home paths, and zero proprietary/employer identifiers.
2. **Hero visual (`docs/assets/guidevault-architecture-hero.svg`, Astra R2 `N6` closed):**
   - Valid well-formed XML SVG (`1120x430` opaque white high-contrast card frame readable on GitHub light and dark themes).
   - Replaced inaccurate `"stateless"` ADK caption wording with `No session.state writes` matching `src/guidevault/adapters/adk.py`.
   - Zero `<script>` elements, zero external URLs (only standard W3C SVG namespace), zero external fonts or `@import`, zero host paths, and zero em/en dashes.
   - Rendered geometry verified in local Playwright WebKit at native `1120x430` across all 36 `<text>` nodes:
     - ADK caption (`No session.state writes`): `x=578.00`, `y=268.33`, `w=142.19`, `h=11.78`, `right=720.19` (`12.00px` left margin, `81.81px` right margin inside the `x=566..802` card; `12.00px` left / `85.97px` right under generic `sans-serif`/`monospace` system font fallbacks).
     - Global minimum inner horizontal margins across all 36 `<text>` nodes: `12.00px` left, `12.80px` right (`12.00px` left, `15.08px` right under generic system fallbacks), with `0` border intersections, `0` dashed-path intersections, and `0` pairwise text overlaps.
3. **Custom Domain Pack hardening (`examples/custom_pack_quickstart.py`, Astra R2 `N7` closed):**
   - `_parse_finite_number` catches `(OverflowError, TypeError, ValueError)` so oversized integers (`10**400`, `-10**400`) return `None`, and `InvoiceTaxOracleRunner.evaluate` reports only invalid field names and type names (never formatting raw candidate values with `!r`/`!s`/`str()`/`repr()`) so 4,301-digit integers (`10**4300`, `-10**4300`) also return `CheckVerdict.FAIL` without hitting CPython's 4,300-digit integer-to-string conversion limit (`CheckVerdict.ERROR` under `CheckEvaluator`).
4. **Documentation hygiene (`README.md`, `docs/audit-v0.2.0.md`):**
   - Private pre-release banner removed from the top of `README.md` for Gate 0B pre-public readiness.
   - All 19 tracked relative Markdown links resolve to repository files and all 15 CommonMark shell code fences close cleanly.
   - All 11 canonical [GLOSSARY.md](../GLOSSARY.md) terms and `ADR-0001` through `ADR-0005` referenced consistently.

---

## 4. Dependency Boundary and AST Import Isolation

1. **Core 2-dependency contract (`pyproject.toml` + `uv.lock`, untouched since `1aa66f7a`):**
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

## 5. Built `0.2.0` Distribution and Disposable Offline Wheel Smoke Matrix

Built offline (`UV_OFFLINE=1 PIP_NO_INDEX=1 UV_PYTHON_DOWNLOADS=never GEMINI_API_KEY="" uv build --offline`):

- Wheel: `guidevault-0.2.0-py3-none-any.whl`
- Source distribution: `guidevault-0.2.0.tar.gz`
- `.github/workflows/publish.yml` metadata and release tag (`GITHUB_REF_NAME=v0.2.0`) inspection replay: `PASS`
  - Confirmed `Version: 0.2.0`, `guidevault/py.typed`, `LICENSE`, `console_scripts` (`guidevault = guidevault.cli:main`), and `guidevault.domain_packs` (`text2sql = guidevault.packs.text2sql:get_domain_pack`).
  - Confirmed exact core `Requires-Dist` (`pydantic`, `pyyaml`), exact atomic `Provides-Extra` (`adk`, `mcp`, `text2sql`), zero occurrences in `Requires-Dist` for both `tiergate` and `google-adk[eval]`, and zero `.db`/`.sqlite` blobs in both wheel and sdist.
  - `uvx --offline twine check --strict dist/*`: `PASS`.
- Disposable core wheel smoke (`python -I` outside checkout executing `examples/custom_pack_quickstart.py` and `examples/python_runtime_quickstart.py` with `pydantic==2.14.4`, `pyyaml==6.0.5`, optional extras and `tiergate` absent): `PASS` (`dist/` and temp dirs deleted cleanly).
- Full extras wheel matrix from `1aa66f7a` (core code, `pyproject.toml`, and `uv.lock` remain byte-identical on this PR):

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

## 6. Dual-Major MCP SDK Verification (`scripts/verify_mcp_dual_major.py`)

Executed completely offline (`UV_OFFLINE=1 PIP_NO_INDEX=1 GEMINI_API_KEY=""`):

- `[mcp-1x]`: `mcp==1.30.0`, `tiergate==0.5.0` -> `84 passed, 0 skipped`
- `[mcp-2x]`: `mcp==2.4.1`, `tiergate==0.5.0` -> `84 passed, 0 skipped`
- Temp environments removed unconditionally on exit.

---

## 7. Offline Test Suite and Static Gate Evidence

| Verification Gate | Result |
| :--- | :--- |
| Isolated 2-dep core test group (`uv sync --frozen --no-dev --group test --no-extra adk --no-extra mcp --no-extra text2sql` + `.venv/bin/pytest -rs` + post-test absence check) | `PASS`: `1074 passed, 40 skipped` (`0` collection errors; `google`/`google.adk`, `sqlglot`, `tiergate`, `mcp` absent post-test) |
| Release and quickstart suite (`tests/test_v020_quickstarts_and_release.py`) | `PASS`: `34 passed, 0 skipped` (includes banner absence, `N6` SVG caption, and `N7` `10**400` plus `10**4300` formatting-safe `CheckVerdict.FAIL` coverage) |
| Full dev + all extras `make check` (`ruff check`, `ruff format --check`, strict `pyright`, `check_imports.py`, `check_cleanroom.py`, socket-blocked `pytest`) | `PASS`: `ruff` clean (`77 files already formatted`), strict `pyright` `0/0/0`, `check_imports` `PASS`, `check_cleanroom` `PASS`, `1148 passed, 0 skipped` |
| Standalone `.venv/bin/python -I -S scripts/check_imports.py` | `PASS` (core/adapter isolation and zero `google-adk[eval]` verified) |
| `uv run --no-sync pre-commit run --all-files` | `PASS` (all 5 hooks passed) |

---

## 8. Remaining Operator-Only Gate 0B Actions (PENDING)

All Gate 0A prerequisites are complete. The following operator-only Gate 0B release steps remain **PENDING**:

1. **Merge pre-public PR and verify `main`:** Merge this Gate 0B pre-public PR into `main` and confirm `Offline CI` (`offline-gate`) finishes `completed`/`success` on `main`.
2. **Flip repository visibility:** Change `Wilshercky/guidevault` from `PRIVATE` to `PUBLIC`.
3. **Configure PyPI Trusted Publisher (OIDC):** Register a Trusted Publisher matching `.github/workflows/publish.yml` (`environment: pypi`).
4. **Tag and release `v0.2.0`:** Push annotated tag `v0.2.0` and publish GitHub Release `v0.2.0` to trigger `.github/workflows/publish.yml`.
5. **Verify fresh public installs:** Install and smoke-test `guidevault==0.2.0` plus `[adk]`, `[mcp]`, and `[text2sql]` from public PyPI in clean environments.
6. **Hold promotional Waves 1 to 3:** Keep promotional Waves 1 through 3 on hold until both post-publish verification is complete and companion `tiergate v0.5.0` Wave 2 has settled.
