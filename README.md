# guidevault

> **Private Pre-Release Notice:** `Wilshercky/guidevault` is currently private and pre-release (`v0.2.0`; not yet published to PyPI). Keep repository visibility private, use feature-branch pull requests targeting `main`, and never merge directly to `main`.

![guidevault architecture: Guidance Vault to SHA-256 Approval to Guidance Runtime and Dynamic Oracle Eval](docs/assets/guidevault-architecture-hero.svg)

`guidevault` is an open-source, domain-agnostic **Guidance Vault**, **Guidance Runtime**, and domain-expert evaluation companion for Python, MCP, and Google ADK agents. It keeps human-approved operating rules separate from tool-policy enforcement (`tiergate`), runs on a strict 2-dependency core (`pydantic`, `pyyaml`), and turns failed agent traces into deterministic **Property Invariant**s and perturbed-seed **Dynamic Oracle**s.

See [GLOSSARY.md](GLOSSARY.md) for the canonical 11-term domain language, [docs/adr/](docs/adr/) for locked architectural decisions (`ADR-0001` through `ADR-0005`), [docs/specs/v0.2.0-runtime-mcp-public-launch.md](docs/specs/v0.2.0-runtime-mcp-public-launch.md) for the `v0.2.0` engineering specification, and [docs/audit-v0.2.0.md](docs/audit-v0.2.0.md) for the offline pre-release audit.

## Why guidevault?

- **Human-approved operating rules, not prompt spaghetti:** Domain experts author plain Markdown **Guidance Card**s, **World Fact**s, **Incident Retro**s, and 5-section **Review Note**s inside a split-mutability **Guidance Vault**. Every `status: active` **Guidance Card** is bound to an append-only SHA-256 **Approval Record** in `state/approvals.jsonl` and fails closed (`TAMPER_OR_UNAPPROVED`) before execution if any hash-covered field changes without re-approval.
- **2-dependency core across Python, MCP, and Google ADK:** Base `pip install guidevault` installs only `pydantic>=2.12,<3` and `pyyaml>=6.0.2,<7`. Framework and domain integrations ship as atomic optional extras (`[mcp]`, `[adk]`, `[text2sql]`) with zero mandatory coupling to `google-adk`, `mcp`, `sqlglot`, or `tiergate`, and zero `google-adk[eval]` transitive bloat.
- **Framework-agnostic Guidance Runtime + generic `--target` evals:** Use `GuidanceRuntime` and sync/async `InvocationRecorder` directly in plain Python, evaluate any Python callable with `guidevault eval --target <pkg.mod:fn>`, serve strictly read-only MCP Resources/Prompts with `register_guidevault_mcp` + `wrap_mcp_client` across `mcp 1.x` and `mcp 2.x`, or attach `GuidevaultAdkPlugin` as a sibling Google ADK plugin with zero `session.state` mutation.
- **Dynamic Oracles instead of brittle golden strings:** Compile a single parametric **Review Note** across a **Sweep Profile** into native ADK-compatible `evalsets/<card_id>.evalset.json` and `evalsets/<card_id>.checks.json`. Extend evaluation to any domain by registering a custom **Domain Pack** via `DomainPackRegistry` without modifying core `guidevault`.

## Installation Matrix

Once published (after Gate 0B release execution; see [docs/promotion-plan-v0.2.0.md](docs/promotion-plan-v0.2.0.md)), install only the layers you need:

| Target | Install Recipe | Dependencies Added |
| :--- | :--- | :--- |
| **Core (Plain Python)** | `pip install guidevault` | `pydantic>=2.12,<3`, `pyyaml>=6.0.2,<7` |
| **MCP Adapter** | `pip install 'guidevault[mcp]'` | Core + `mcp>=1.25,<3` (verified on `mcp 1.x` and `mcp 2.x`) |
| **Google ADK Adapter** | `pip install 'guidevault[adk]'` | Core + `google-adk>=2.17,<3` (zero `google-adk[eval]`) |
| **Text2SQL Domain Pack** | `pip install 'guidevault[text2sql]'` | Core + `sqlglot>=25.0` |
| **Reference Text2SQL `demo_app`** | `pip install 'guidevault[adk,text2sql]' 'tiergate[adk]>=0.5.0,<0.6'` | ADK + Text2SQL + side-by-side `tiergate[adk]` (frozen reference: `tiergate[adk]==0.5.0`) |

### Local Repository Environments (`uv`)

Minimal 2-dependency core environment (zero optional extras, zero `tiergate`):

```sh
uv sync --frozen --no-dev --no-group test --no-extra adk --no-extra mcp --no-extra text2sql
```

Isolated core-only unit test environment (`[dependency-groups].test`, zero optional extras, zero `tiergate`):

```sh
uv sync --frozen --no-dev --group test --no-extra adk --no-extra mcp --no-extra text2sql
```

Full local development environment (all optional extras + dev tooling):

```sh
make sync
```

## Side-by-Side Pairing with `tiergate`

`guidevault` governs human-approved operating rules and evaluation, while companion library `tiergate` enforces tool-level runtime policies (`ADR-0002`, `ADR-0005`). Neither core `guidevault` nor `guidevault.adapters.*` imports `tiergate`. All pairing recipes live strictly on the `guidevault` side:

| Runtime Surface | Side-by-Side Composition | Install Recipe |
| :--- | :--- | :--- |
| **Plain Python** | `GuidanceRuntime` + `InvocationRecorder` alongside `tiergate.guard.ToolGuard` | `pip install guidevault 'tiergate>=0.5.0,<0.6'` |
| **MCP** | `wrap_mcp_client` wrapped **outside** `TiergateMcpGate` (`wrap_mcp_client(gate.wrap_client_session(client), recorder)`) | `pip install 'guidevault[mcp]' 'tiergate[mcp]>=0.5.0,<0.6'` |
| **Google ADK** | `GuidevaultAdkPlugin` registered **ahead** of `TiergateAdkPlugin` via `App(plugins=[guidevault_plugin, tiergate_plugin])` | `pip install 'guidevault[adk]' 'tiergate[adk]>=0.5.0,<0.6'` |

## Zero-Key Offline Quickstarts

Every script under `examples/` is self-contained, uses `TemporaryDirectory`, cleans up after itself, and runs 100% offline with `GEMINI_API_KEY=""`:

| Script | Required Extras | What It Demonstrates |
| :--- | :--- | :--- |
| [examples/python_runtime_quickstart.py](examples/python_runtime_quickstart.py) | Core only (optional `tiergate`) | 2-dep `GuidanceRuntime`, `InvocationRecorder`, `guidevault eval --target`, and opt-in standalone-safe `ToolGuard` pairing |
| [examples/mcp_guidance_quickstart.py](examples/mcp_guidance_quickstart.py) | `[mcp]` (optional `tiergate[mcp]`) | Read-only `register_guidevault_mcp` (`FastMCP` on `mcp 1.x` / `MCPServer` on `mcp 2.x`), `wrap_mcp_client`, and opt-in `TiergateMcpGate` pairing |
| [examples/adk_tiergate_quickstart.py](examples/adk_tiergate_quickstart.py) | `[adk,text2sql]` + `tiergate[adk]` | `GuidevaultAdkPlugin` ahead of `TiergateAdkPlugin`, zero `session.state` mutation, adversarial write blocking, and perturbed-seed `sql.sqlite_query` evaluation |
| [examples/custom_pack_quickstart.py](examples/custom_pack_quickstart.py) | Core only | Minimal domain-agnostic custom **Domain Pack** (`InvariantChecker`, `DynamicOracleRunner`, `SweepProfile`) registered via `DomainPackRegistry` without touching core `guidevault` |

Run all four quickstarts offline from a synced environment:

```sh
GEMINI_API_KEY="" uv run --no-sync python examples/python_runtime_quickstart.py
GEMINI_API_KEY="" uv run --no-sync python examples/mcp_guidance_quickstart.py
GEMINI_API_KEY="" uv run --no-sync python examples/adk_tiergate_quickstart.py
GEMINI_API_KEY="" uv run --no-sync python examples/custom_pack_quickstart.py
```

## Canonical Concepts and Architecture

`guidevault` uses 11 canonical terms defined in [GLOSSARY.md](GLOSSARY.md):

1. **Knowledge & Approval:** **Guidance Vault**, **Guidance Card**, **World Fact**, **Incident Retro**, and **Approval Record**.
2. **Evaluation & Extensibility:** **Review Note**, **Property Invariant**, **Dynamic Oracle**, **Domain Pack**, and **Sweep Profile**.
3. **Runtime:** **Guidance Runtime**.

Locked architectural decisions:

- [ADR-0001](docs/adr/0001-split-mutability-vault-and-hash-gated-approvals.md): Split-mutability **Guidance Vault** and SHA-256 hash-gated **Approval Record**s.
- [ADR-0002](docs/adr/0002-sibling-adk-plugin-ahead-of-frozen-tiergate.md): Sibling `GuidevaultAdkPlugin` registered ahead of frozen `tiergate` with zero `session.state` mutation.
- [ADR-0003](docs/adr/0003-paired-adk-evalset-and-checks-via-core-runner.md): Paired native ADK `EvalSet` + `checks.json` evaluated via core runners with zero `google-adk[eval]`.
- [ADR-0004](docs/adr/0004-isolated-text2sql-pack-and-reexecuted-sqlite-oracle.md): AST-isolated `guidevault[text2sql]` **Domain Pack** and 4-layer read-only `sql.sqlite_query` **Dynamic Oracle**.
- [ADR-0005](docs/adr/0005-decoupled-core-python-runtime-and-mcp-adapter.md): 2-dependency core decoupling, framework-agnostic **Guidance Runtime**, `eval --target`, and read-only MCP adapter.

Additional release documentation:

- Engineering specification: [docs/specs/v0.2.0-runtime-mcp-public-launch.md](docs/specs/v0.2.0-runtime-mcp-public-launch.md)
- Pre-release offline audit: [docs/audit-v0.2.0.md](docs/audit-v0.2.0.md)
- Staged Gate 0A/0B promotion plan: [docs/promotion-plan-v0.2.0.md](docs/promotion-plan-v0.2.0.md)

## End-to-End CLI Workflow

Every subcommand below is exposed by `guidevault` (`guidevault --help`). Prefix with `uv run --no-sync` or activate `.venv`:

1. **Initialize a Guidance Vault**:

   `guidevault init` creates the split-mutability directory skeleton along with `VAULT-RULES.md` and an empty append-only `state/approvals.jsonl` ledger (even when `guidevault[text2sql]` is installed):

   ```sh
   guidevault init ./my-vault
   ```

   To populate a synthetic Text2SQL demo vault instead (requires `guidevault[text2sql]`), call `guidevault.packs.text2sql.scenarios.seed_acme_vault`:

   ```sh
   uv run --no-sync python -c "
   from guidevault.packs.text2sql.scenarios import seed_acme_vault
   seed_acme_vault('./tmp-acme-vault', promote_all=True, approved_by='sme_alice')
   "
   ```

2. **Approve or revoke a Guidance Card** (append-only `state/approvals.jsonl`):

   ```sh
   guidevault approve <card_id_or_path> --vault ./my-vault --by @sme_reviewer --note "Approved rule"
   guidevault revoke <card_id_or_path> --vault ./my-vault --by @sme_reviewer --note "Superseded"
   ```

3. **Lint the Guidance Vault** (all 5 fail-closed guards):

   ```sh
   guidevault lint ./my-vault
   ```

4. **Render a sanitized HTML trace and seed a 5-section Review Note draft**:

   ```sh
   guidevault trace review <invocation_id> --vault ./my-vault --slug <slug> \
     --target-card-id <card_id> --title "<title>" --domain <domain> \
     --tag <tag> --prompt-template "<prompt with {{param}}>" --sweep-profile <profile>
   ```

5. **Author the seeded Review Note in `inbox/<slug>.md`**:

   Compiling or promoting the bare seeded skeleton fails closed with exit code `2` until you author the required sections in `inbox/<slug>.md`:
   - **Section 2 (`General rule`)**: write the non-empty, parametric, filter- and time-invariant operating rule.
   - **Structured checks**: add at least one fenced `yaml invariants` block in Section 3 and/or a fenced `yaml oracle` block in Section 4.
   - **Sweep Profile**: ensure the named **Sweep Profile** resolves in `world/sweeps/<profile>.yaml`, an installed **Domain Pack**, or an inline fenced YAML block binding every `{{param}}` / `:param` placeholder.
   - **Section 5 (`Human sign-off`)**: identify the reviewer and check all three readiness boxes (`- [x]`).

6. **Dry-run compile and human-gated promote**:

   ```sh
   guidevault compile inbox/<slug>.md --vault ./my-vault --dry-run
   guidevault promote inbox/<slug>.md --vault ./my-vault --by @sme_reviewer --note "Verified checks"
   ```

7. **Evaluate compiled evalsets** across offline trace replay (`--traces`), plain Python callables (`--target`), or Google ADK apps (`--app`):

   ```sh
   # Offline JSONL trace replay (zero network, zero API key)
   GEMINI_API_KEY="" guidevault eval --vault ./my-vault --all \
     --traces ./traces.jsonl --run-id offline_replay

   # Plain Python callable runner (2-dep core, zero ADK)
   GEMINI_API_KEY="" guidevault eval --vault ./my-vault --all \
     --target my_pkg.runner:evaluate_case --run-id target_eval

   # Core Google ADK Runner (requires guidevault[adk])
   guidevault eval --vault ./my-vault --all --app my_agent.app:app
   ```

## Offline vs. Opt-In Live Model Provenance

- **100% Offline Verification:** All CI checks, unit/integration suites, dual-major MCP SDK checks (`mcp 1.x` and `mcp 2.x`), quickstarts, and perturbed-seed Text2SQL evaluations run completely offline with `GEMINI_API_KEY=""`, socket-blocked pytest, and zero live LLM calls.
- **Opt-In Live Execution:** Running `guidevault eval --app <pkg.mod:app>` or `--target <pkg.mod:fn>` against a live model is strictly opt-in outside offline CI. Never commit `.env` files, API keys, or binary `.sqlite`/`.db` files.

## Local Offline Verification

Run the full offline gate (`ruff check`, `ruff format --check`, strict `pyright`, `scripts/check_imports.py`, `scripts/check_cleanroom.py`, and socket-blocked `pytest`):

```sh
make sync
make check
```

Verify isolated 2-dependency core unit tests (zero `google-adk`, `sqlglot`, `tiergate`, or `mcp`):

```sh
uv sync --frozen --no-dev --group test --no-extra adk --no-extra mcp --no-extra text2sql
GEMINI_API_KEY="" uv run --no-sync pytest
```

Verify dual-major offline MCP SDK compatibility (`mcp 1.x` and `mcp 2.x` + `tiergate[mcp]`):

```sh
uv run --no-sync python scripts/verify_mcp_dual_major.py
```

Run all local pre-commit hooks:

```sh
uv run --no-sync pre-commit run --all-files
```
