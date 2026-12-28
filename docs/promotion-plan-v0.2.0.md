# guidevault v0.2.0 Staged Promotion Plan

Status: Drafted for Gate 0A/0B readiness (do not execute public waves until Gate 0B post-release checks complete and `tiergate v0.5.0` Wave 2 settles)
Companion sequencing: Execute Wave 1+ only after Gate 0B completes and `tiergate v0.5.0` Wave 2 settles

---

## 1. Core Positioning and Messaging Guardrails

`guidevault` is an open-source, domain-agnostic **Guidance Vault**, **Guidance Runtime**, and domain-expert evaluation companion for Python, MCP, and Google ADK agents.

Key message pillars:

1. **Human-approved operating rules, not prompt spaghetti:** Domain experts author plain Markdown artifacts across split vault folders (`guidance/` for parametric, filter- and time-invariant **Guidance Card**s, `world/` for **World Fact**s, `retros/` for **Incident Retro**s, and `inbox/` for **Review Note**s). Every `status: active` Guidance Card is SHA-256 hash-gated via an append-only `state/approvals.jsonl` ledger over its hash-covered fields (`id`, `domain`, `tags`, `applies_to`, `priority`, and normalized body) and fails closed (`TAMPER_OR_UNAPPROVED`) before model execution if any hash-covered field is edited without re-approval.
2. **2-dependency core across Python, MCP, and Google ADK:** Base `pip install guidevault` installs only `pydantic` and `pyyaml`. Framework integrations are atomic extras (`guidevault[mcp]`, `guidevault[adk]`, `guidevault[text2sql]`) with zero mandatory coupling to any agent framework or policy engine.
3. **Trace-to-eval loop with Dynamic Oracles:** Failed invocations become sanitized static HTML traces and 5-section **Review Note**s that compile into **Property Invariant**s and **Dynamic Oracle**s across **Sweep Profile**s, catching stale answers and non-parametric shortcuts under perturbed synthetic fixtures.
4. **Clean separation from tool-policy enforcement:** `guidevault` governs human-approved operating guidance and evaluation; companion library `tiergate` enforces tool-level runtime policy gates (`ToolGuard`, `TiergateMcpGate`, `TiergateAdkPlugin`). Both compose side by side with zero mandatory coupling.

Clean-room and factual accuracy rules for every public post:

- Use only synthetic examples (`acme_commerce` Text2SQL and minimal custom `DomainPack`).
- Cite only verified offline CI counts and actual recorded live smoke metrics from `docs/audit-v0.2.0.md`.
- Never claim unverified benchmarks, production case studies, or unsupported frameworks.

---

## 2. Gate 0A (Private Prerequisites) and Gate 0B (Operator-Only Release Execution)

No visibility flip, package upload, or public post may occur out of order. Release progression is split into two strictly ordered gates:

### Gate 0A: Private Pre-Release Prerequisites (repo remains `PRIVATE`, banner remains intact)

1. **Milestones M5 to M8 merged to `main`:**
   - Core 2-dep decoupling, `GuidanceRuntime` + `guidevault eval --target`, `guidevault.adapters.mcp`, four zero-key quickstarts, hero SVG/GIF, public-ready `README.md` (keeping the private pre-release banner intact through Gate 0A), `0.2.0` version bump, and `docs/audit-v0.2.0.md`.
   - Required `offline-gate` CI passing on `main` across minimal core, isolated `--group test` core tests, `[adk]`, `[mcp]`, `[text2sql]`, and full dev environments.
2. **Opt-in `$0.50`-capped live Gemini E2E smoke on built `0.2.0` wheel:**
   - Run outside offline CI against the built `dist/guidevault-0.2.0-*.whl`, verifying end-to-end guidance injection, sanitized trace capture, and Dynamic Oracle evaluation within the `$0.50` cap.
3. **Explicit operator approval:**
   - Owner reviews offline audit and live E2E evidence and explicitly authorizes proceeding to Gate 0B.

### Gate 0B: Operator-Only Release Execution and Post-Release Checks (only after Gate 0A approval)

1. **Banner removal (single unambiguous point):** Land the single operator-approved pre-public commit/PR removing the private pre-release banner from `README.md` immediately before tagging `v0.2.0`.
2. **Visibility flip:** Operator flips `Wilshercky/guidevault` visibility from `PRIVATE` to `PUBLIC`.
3. **PyPI Trusted Publisher setup:** Operator configures PyPI Trusted Publishing (`Wilshercky/guidevault`, `.github/workflows/publish.yml`, environment `pypi`).
4. **GitHub Release and PyPI publish:** Operator tags and publishes GitHub Release `v0.2.0`, triggering `.github/workflows/publish.yml` OIDC upload.
5. **Post-release install verification:** Verify clean `pip install guidevault==0.2.0` (plus `[mcp]`, `[adk]`, `[text2sql]`) from PyPI.

### Mandatory Hold Before Promotional Waves

All promotional waves below (Waves 1 through 3) are strictly prohibited until **BOTH** Gate 0B post-release checks are complete **AND** `tiergate v0.5.0` Wave 2 has settled.

---

## 3. Wave 1: Direct Ecosystem and Technical Launch (Days 1 to 3 post-Gate 0B)

Goal: Reach builders working directly on MCP servers/clients, Google ADK agents, and deterministic agent evaluations with concrete, runnable code.

1. **GitHub Release notes (`v0.2.0`) and repository polish:**
   - Pin release highlights, architecture diagram / hero visual, and copy-pasteable `pip install` commands for core, `[mcp]`, `[adk]`, and `[text2sql]`.
   - Verify GitHub topics (`python`, `ai-agents`, `mcp`, `google-adk`, `llm-evaluation`, `pydantic`, `text2sql`).
2. **Companion pairing references (strictly on the `guidevault` side):**
   - Highlight the side-by-side Python (`ToolGuard`), MCP (`wrap_mcp_client` outside `TiergateMcpGate`), and ADK (`GuidevaultAdkPlugin` ahead of `TiergateAdkPlugin`) patterns in `guidevault`'s own `README.md`, `v0.2.0` Release notes, and `examples/`. Do NOT modify the frozen `Wilshercky/tiergate` repository (any independent companion link is solely at the companion repository owner's discretion).
3. **Focused developer communities (show-the-code posts):**
   - MCP developer community / Discord showcase highlighting read-only MCP Resources (`guidevault://cards`, `guidevault://card/{card_id}`, `guidevault://world`, `guidevault://world/{fact_id}`) where every read verifies active Guidance Card SHA-256 approvals before serving files (World Facts themselves have no card approval hash) plus `wrap_mcp_client` across `mcp 1.x` and `mcp 2.x`.
   - Google ADK community showcase highlighting zero-`google-adk[eval]` paired `EvalSet` + `checks.json` evaluation and sibling `BasePlugin` guidance injection with zero `session.state` mutation.

---

## 4. Wave 2: Deep-Dive Technical Write-Up and Broad Engineering Channels (Days 4 to 10 post-Gate 0B)

Goal: Explain the engineering trade-offs behind hash-gated guidance vaults and perturbed-seed Dynamic Oracles.

1. **Long-form technical article (blog / Dev.to / Substack):**
   - Title direction: *"Why Static Golden Answers Break Agent Evals (and How SHA-256 Guidance Vaults + Dynamic Oracles Fix Them)"*.
   - Walk through one synthetic `acme_commerce` failure trace -> static HTML trace viewer -> 5-section Obsidian Review Note -> compiled `SweepProfile` + perturbed-seed SQLite Dynamic Oracle.
   - Include the hero visual and a link to all four zero-key quickstarts in `examples/`.
2. **Engineering aggregators (Hacker News Show HN, Reddit `r/LocalLLaMA` / `r/Python` / `r/AI_Agents`):**
   - Lead with concrete architectural facts: 2-dependency core (`pydantic`, `pyyaml`), fail-closed SHA-256 approval ledger, offline deterministic CI with zero API keys, and read-only MCP fencing.
   - Answer technical questions promptly in comments with exact code references and honest scope boundaries (single built-in `text2sql` Domain Pack in `v0.2.0`; custom `DomainPack` extension API).

---

## 5. Wave 3: Follow-Up Tutorials, Community Packs, and v0.3.0 Feedback Loop (Weeks 2 to 4 post-Gate 0B)

Goal: Convert early evaluators into repeat users and gather real-world requirements for `v0.3.0`.

1. **Short walkthrough clips / runnable recipes:**
   - 60-second terminal/GIF clip of the 2-dependency plain Python `GuidanceRuntime` + `guidevault eval --target` loop.
   - Short recipe demonstrating building a custom `DomainPack` (`examples/custom_pack_quickstart.py`) for a non-SQL domain (for example, API response contracts or structured JSON extraction).
2. **Issue triage and `v0.3.0` roadmap input:**
   - Open a public GitHub Discussion polling which second built-in **Domain Pack** to prioritize for `v0.3.0` (deferred per `D3`).
   - Capture friction reports on `GuidanceRuntime`, `eval --target`, and `mcp 2.x` ergonomics to guide `v0.2.1` patch polish.

---

## 6. Success Signals (Qualitative and Quantitative)

- Clean install verification from PyPI across core, `[mcp]`, `[adk]`, and `[text2sql]` with zero dependency conflict reports.
- External developers running the zero-key quickstarts and opening concrete issues, discussions, or custom `DomainPack` proposals.
- Zero security or clean-room regressions across public release artifacts.
