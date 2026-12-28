# Contributor & Agent Guidelines (`guidevault`)

All human contributors and automated coding agents working on `Wilshercky/guidevault` must follow these rules without exception.

## Repository & Git Workflow

- **Feature-branch PRs only (Option A):** Work on a dedicated feature branch and open a pull request targeting `main`. Never push, force-push, or merge directly to `main`.
- **Private bootstrap:** Keep `Wilshercky/guidevault` private during bootstrap; never flip repository visibility.
- **Frozen companion boundary:** Never modify `Wilshercky/tiergate` or bypass `tiergate` policy enforcement.

## Architecture & Vocabulary

- **Canonical terminology:** Use the exact 11 terms defined in [GLOSSARY.md](GLOSSARY.md) (`Guidance Vault`, `Guidance Card`, `World Fact`, `Incident Retro`, `Approval Record`, `Review Note`, `Property Invariant`, `Dynamic Oracle`, `Domain Pack`, `Sweep Profile`, `Guidance Runtime`).
- **Locked ADRs:** Respect [ADR-0001](docs/adr/0001-split-mutability-vault-and-hash-gated-approvals.md) through [ADR-0005](docs/adr/0005-decoupled-core-python-runtime-and-mcp-adapter.md). Any change to a locked architectural decision requires a superseding ADR.
- **Core & adapter isolation:** Core modules under `src/guidevault/` (outside `src/guidevault/adapters/` and `src/guidevault/packs/`) must never import `google.adk`, `google.genai`, `tiergate`, `mcp`, `sqlglot`, `sqlite3`, or `guidevault.packs.*` (statically or dynamically). Base dependencies are strictly `pydantic` and `pyyaml`; optional integrations live in `[project.optional-dependencies]` (`adk`, `mcp`, `text2sql`), while `tiergate` stays strictly in `[dependency-groups].dev`.
- **Zero `google-adk[eval]`:** Never add `google-adk[eval]` or its transitive packages (`google-cloud-aiplatform`, `pandas`, `nltk`, `rouge-score`, `gepa`, `openpyxl`, `xlrd`) to `pyproject.toml` or `uv.lock`.

## Clean-Room & Offline CI Hygiene

- **100% synthetic `UrhG §69b` clean-room:** Zero employer, corporate, brokerage, or proprietary names, schemas, or datasets anywhere in code, docs, tests, or commit messages.
- **Offline CI:** Never make live LLM calls or network requests in tests. Keep `GEMINI_API_KEY` unset/empty during verification.
- **No binary DBs or secret files:** Never commit `*.sqlite`, `*.sqlite3`, `*.db`, `.env`, `.env.*`, API keys, private keys, Vertex ADC references, or absolute developer home paths.
- **Mandatory local gate:** Run `make check` before opening or updating any pull request.
