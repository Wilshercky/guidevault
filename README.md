# guidevault

> **Private Pre-Release Notice:** `Wilshercky/guidevault` is currently private and pre-release (`v0.1.1`; not yet published to PyPI). Keep repository visibility private, use feature-branch pull requests targeting `main`, and never merge directly to `main`.

`guidevault` is a domain-agnostic **Guidance Vault**, runtime ADK adapter, and domain-expert evaluation companion for Google ADK agents (`google-adk==2.17.1`), keeping human-approved operating rules separate from tool-policy enforcement (`tiergate[adk]==0.5.0`).

See [GLOSSARY.md](GLOSSARY.md) for the canonical 11-term domain language and [docs/adr/](docs/adr/) for locked architectural decisions (`ADR-0001` through `ADR-0005`).

## Installation

`guidevault` ships a 2-dependency domain-agnostic core package (`pydantic`, `pyyaml`) plus atomic optional extras (`[adk]`, `[mcp]`, `[text2sql]`). Core `guidevault` never imports `google.adk`, `google.genai`, `tiergate`, `mcp`, `sqlglot`, or `sqlite3`.

Minimal 2-dependency core local environment (zero optional extras, zero `tiergate`):

```sh
uv sync --frozen --no-dev --no-group test --no-extra adk --no-extra mcp --no-extra text2sql
```

Full local development environment (all optional extras + dev tooling):

```sh
make sync
```

## Shipped Architecture & Capabilities (M1–M4)

1. **M1 — Guidance Vault, Approval Ledger & Sibling ADK Adapter (`ADR-0001`, `ADR-0002`)**
   - Split-mutability 6-folder **Guidance Vault** (`world/`, `guidance/`, `retros/`, `inbox/`, CLI-owned `evalsets/`, and append-only `state/approvals.jsonl`) with `VAULT-RULES.md`.
   - Canonical SHA-256 `spec_hash` verification over semantic frontmatter + normalized Markdown body; active **Guidance Card**s fail closed with `TAMPER_OR_UNAPPROVED` if unapproved, revoked, or edited on disk.
   - Five fail-closed vault lint guards covering schema/IDs, approval freshness, parametric rules, clean-room hygiene, and path/symlink fences.
   - Sibling `GuidevaultAdkPlugin` (`BasePlugin`) registered ahead of frozen `tiergate[adk]==0.5.0` via `App(plugins=[guidevault_plugin, tiergate_plugin])`, injecting hash-verified **Guidance Card**s in `before_model_callback` without mutating `session.state`.

2. **M2 — Sanitized Trace Capture, Static HTML Viewer & Review Note Seeder**
   - `invocation_id`-keyed sanitized trace capture: `on_event_callback` buffers sanitized events in memory during an invocation; explicit `save_trace(...)` / `save_invocation_trace(...)` persists `state/traces/<invocation_id>.json`, and the trace loader reads `state/traces.jsonl` as a fallback when the per-invocation JSON file is absent.
   - CSP-hardened, self-contained static HTML trace viewer (`state/traces/<invocation_id>.html`) and deterministic 5-section Obsidian **Review Note** seeder (`inbox/<slug>.md`) enforcing minimum-check and promotion-readiness rules.

3. **M3 — Deterministic Trace-to-Eval Compiler & Shared Eval Runner (`ADR-0003`)**
   - Deterministic compiler transforming structured fenced YAML (`yaml invariants`, `yaml oracle`, and `Sweep Profile`s from `world/sweeps/`, Domain Packs, or inline blocks) into paired `evalsets/<card_id>.evalset.json` (native ADK `EvalSet` compatibility with zero `google-adk[eval]`) and `evalsets/<card_id>.checks.json`.
   - Human-gated `promote` transition writing `guidance/`, `retros/`, `state/approvals.jsonl`, and `evalsets/` atomically and archiving the processed **Review Note** to `inbox/processed/`.
   - Seven built-in domain-agnostic `core.*` **Property Invariant**s (`core.guidance_injected`, `core.tool_called`, `core.tool_forbidden`, `core.response_includes_pattern`, `core.response_excludes_pattern`, `core.no_tiergate_deny`, `core.session_state_unmutated`).
   - Shared `guidevault eval` runner supporting offline JSONL trace replay (`--traces`) and core ADK `Runner` execution (`--app <pkg.mod:app>`) with strict exit codes (`0` PASS, `1` FAIL, `2` ERROR).

4. **M4 — Isolated `guidevault[text2sql]` Domain Pack (`ADR-0004`)**
   - Optional extra discovered lazily via the `guidevault.domain_packs` entry-point group (`text2sql`), AST-isolated from core `guidevault`.
   - Deterministic pure-Python synthetic `acme_commerce` SQLite builder (`guidevault.packs.text2sql.fixture.build_acme_commerce_db`), clean-room **World Fact**s, starter **Sweep Profile**s (`commerce_standard`, `commerce_edge_cases`), and 4 seed scenarios (`seed_acme_vault`, `build_scenario_traces`).
   - Eight strict `sql.*` **Property Invariant**s (6 `sqlglot` AST checks + 2 oracle-free result checks) and a 4-layer read-only `sql.sqlite_query` **Dynamic Oracle** (`--pack-option db_path=...`).
   - Reference offline scripted ADK Text2SQL demo app (`guidevault.packs.text2sql.demo_app`) verified under zero-key perturbed-seed CI.

## End-to-End CLI Workflow

Every subcommand and flag below is provided by `guidevault` (`guidevault --help`). Either activate the synced `.venv` (for example, `source .venv/bin/activate`) or prefix each `guidevault` command with `uv run --no-sync`:

1. **Initialize a Guidance Vault** (or seed the synthetic Text2SQL demo vault when `[text2sql]` is installed):

   ```sh
   guidevault init ./my-vault
   ```

   Optional synthetic `acme_commerce` demo seeding (requires `--extra text2sql`):

   ```sh
   uv run --no-sync python -c "
   from guidevault.packs.text2sql.fixture import build_acme_commerce_db
   from guidevault.packs.text2sql.scenarios import build_scenario_traces, seed_acme_vault
   vault = seed_acme_vault('./tmp-acme-vault')
   db = build_acme_commerce_db('./tmp-acme-db/acme_commerce.sqlite', seed=42)
   build_scenario_traces(vault, db, mode='passing', output_path='./tmp-acme-traces.jsonl')
   "
   ```

2. **Approve or revoke a Guidance Card** (human-gated append-only `state/approvals.jsonl`):

   ```sh
   guidevault approve <card_id_or_path> --vault ./my-vault --by @sme_reviewer --note "Approved rule"
   guidevault revoke <card_id_or_path> --vault ./my-vault --by @sme_reviewer --note "Superseded"
   ```

3. **Lint the Guidance Vault** (all 5 fail-closed guards):

   ```sh
   guidevault lint ./my-vault
   ```

4. **Render a persisted trace and seed an Obsidian Review Note draft**:

   ```sh
   guidevault trace review <invocation_id> --vault ./my-vault --slug <slug> \
     --target-card-id <card_id> --title "<title>" --domain <domain> \
     --tag <tag> --prompt-template "<prompt with {{param}}>" --sweep-profile <profile>
   ```

5. **Author the drafted Review Note in `inbox/<slug>.md`**:

   Before compiling or promoting the seeded draft, edit `inbox/<slug>.md` to fill in:
   - **Section 2 (`General rule`)**: the parametric, filter- and time-invariant operating rule.
   - **Structured checks**: at least one fenced `yaml invariants` block in Section 3 and/or a fenced `yaml oracle` block in Section 4.
   - **Sweep Profile**: a resolvable **Sweep Profile** in `world/sweeps/<name>.yaml`, an installed **Domain Pack**, or an inline fenced YAML block binding every `{{param}}` / `:param` placeholder.
   - **Section 5 (`Human sign-off`)**: Identify the reviewer and complete all three checklist items (`- [x]`) in the seeded draft.

6. **Dry-run compile the authored Review Note, then promote it** (human-gated transition to `guidance/`, `retros/`, `state/approvals.jsonl`, and `evalsets/`):

   ```sh
   guidevault compile inbox/<slug>.md --vault ./my-vault --dry-run
   guidevault promote inbox/<slug>.md --vault ./my-vault --by @sme_reviewer --note "Verified checks"
   ```

   Recompile existing `evalsets/` (or synchronize `card_spec_hash` after a re-approval) without modifying `guidance/` or `state/approvals.jsonl`:

   ```sh
   guidevault compile --card <card_id> --vault ./my-vault [--sync-hash] [--dry-run]
   guidevault compile --all --vault ./my-vault [--sync-hash] [--dry-run]
   ```

7. **Evaluate compiled evalsets** via offline JSONL replay (`--traces`) or an ADK `App` (`--app`):

   ```sh
   # Offline JSONL trace replay (zero network, zero API key)
   GEMINI_API_KEY="" guidevault eval --vault ./tmp-acme-vault --all \
     --traces ./tmp-acme-traces.jsonl \
     --pack-option db_path=./tmp-acme-db/acme_commerce.sqlite \
     --run-id offline_replay

   # Single card evaluation with explicit report output path
   GEMINI_API_KEY="" guidevault eval --vault ./tmp-acme-vault \
     --card net_revenue_top_customers \
     --traces ./tmp-acme-traces.jsonl \
     --pack-option db_path=./tmp-acme-db/acme_commerce.sqlite \
     --output state/reports/net_revenue.json

   # Opt-in core ADK Runner execution against a Python <pkg.mod:app> target
   guidevault eval --vault ./my-vault --all --app my_agent.app:app
   ```

## Offline vs. Opt-In Live Model Provenance

- **100% Offline Verification:** All repository checks, unit/integration tests, and perturbed-seed Text2SQL evaluations run completely offline with `GEMINI_API_KEY=""`, socket-blocked pytest, and zero live LLM calls. No live Gemini runs have been executed in CI.
- **Opt-In Live Execution:** Running `guidevault eval --app <pkg.mod:app>` against a live Gemini-backed ADK `App` is strictly opt-in for external users supplying their own application module and runtime credentials outside this repository's offline CI. Never commit `.env` files, API keys, or binary `.sqlite`/`.db` files.

## Local Offline Verification

Run the full offline verification suite (`ruff check`, `ruff format --check`, strict `pyright`, `check_imports`, `check_cleanroom`, and socket-blocked `pytest` with `GEMINI_API_KEY=""`):

```sh
make sync
make check
```

Verify minimal 2-dependency core isolation (zero `google-adk`, `sqlglot`, `tiergate`, or `mcp`):

```sh
uv sync --frozen --no-dev --no-group test --no-extra adk --no-extra mcp --no-extra text2sql
uv run --no-sync python -c "import importlib.util, guidevault; assert importlib.util.find_spec('google') is None or importlib.util.find_spec('google.adk') is None; assert importlib.util.find_spec('sqlglot') is None; assert importlib.util.find_spec('tiergate') is None; assert importlib.util.find_spec('mcp') is None"
```

Run all local pre-commit hooks:

```sh
uv run --no-sync pre-commit run --all-files
```
