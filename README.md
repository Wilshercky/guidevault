# guidevault

> **Private Bootstrap Notice:** `Wilshercky/guidevault` is currently in private clean-room bootstrap (`v0.1.0` skeleton). Do not flip repository visibility to public or merge directly to `main`.

`guidevault` is a domain-agnostic **Guidance Vault**, runtime ADK adapter, and domain-expert evaluation companion for Google ADK agents (`google-adk==2.17.1`), keeping human-approved operating rules separate from tool-policy enforcement (`tiergate[adk]==0.4.0`).

See [GLOSSARY.md](GLOSSARY.md) for the canonical 10-term domain language and [docs/adr/](docs/adr/) for locked architectural decisions (`ADR-0001` through `ADR-0004`).

## Architecture Ladder

1. **Guidance Vault (`ADR-0001`)** — Split-mutability on-disk vault (`world/`, `guidance/`, `retros/`, `inbox/`, CLI-owned `evalsets/`, and append-only `state/approvals.jsonl`) with canonical SHA-256 hash-gated approvals (`TAMPER_OR_UNAPPROVED` fail-closed).
2. **Sibling ADK `BasePlugin` (`ADR-0002`)** — Registered ahead of frozen `tiergate[adk]==0.4.0` via `App(plugins=[guidevault_plugin, tiergate_plugin])`, injecting hash-verified `Guidance Card`s in `before_model_callback` and capturing `invocation_id`-keyed sanitized traces in `on_event_callback`.
3. **SME Trace-to-Eval Compiler (`ADR-0003`)** — Deterministic compilation of `Review Note`s + `Sweep Profile`s into paired `evalsets/<card_id>.evalset.json` (native ADK `EvalSet` compatibility without `google-adk[eval]`) and `evalsets/<card_id>.checks.json`, evaluated via core ADK `Runner` or offline JSONL trace replay.
4. **Isolated `guidevault[text2sql]` `Domain Pack` (`ADR-0004`)** — Optional extra discovered via `guidevault.domain_packs` entry points, AST-isolated from core `guidevault`, pairing a pure-Python synthetic SQLite fixture builder with a 4-layer read-only SQLite sandbox and re-executed `Dynamic Oracle`.

## Starter Build Milestones

- **#1 (M1 / T4):** Guidance Vault layout, frontmatter schemas, SHA-256 `Approval Record` gate, 5 lint guards, and sibling `BasePlugin` retrieval/injection.
- **#2 (M2 / T5):** `invocation_id`-keyed trace capture, HTML trace view, and 5-section Obsidian `Review Note` seeder.
- **#3 (M3 / T6):** Fenced-YAML compiler, `promote` / `compile` CLI lifecycle, `CaseRunRecord`, 7 `core.*` `Property Invariant`s, and offline/live `eval` runner.
- **#4 (M4 / T7):** Isolated `guidevault[text2sql]` `Domain Pack`, synthetic `acme_commerce` SQLite builder, 8 `sql.*` invariants, 4-layer read-only `sql.sqlite_query` `Dynamic Oracle`, and zero-key perturbed-seed CI.

## Local Offline Verification

All checks run 100% offline with zero live LLM calls and zero `google-adk[eval]` dependencies:

```sh
make sync
make check
```

To verify core SQL isolation without the optional `[text2sql]` extra:

```sh
uv sync --frozen --no-extra text2sql
uv run --no-sync python -c "import importlib.util, guidevault; assert importlib.util.find_spec('sqlglot') is None"
```
