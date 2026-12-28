# guidevault

A domain-agnostic guidance vault, Guidance Runtime, and domain-expert evaluation companion for Python, MCP, and Google ADK agents, keeping human-approved operating rules separate from tool-policy enforcement.

## Language

### Knowledge & Approval

**Guidance Vault**:
A versioned, human-curated repository of domain facts, parametric operating rules, and sanitized failure post-mortems that informs agent runs without holding runtime state.
_Avoid_: knowledge base, prompt library, RAG store

**Guidance Card**:
A single parametric, filter- and time-invariant rule authored by a domain expert in the Guidance Vault — never containing volatile answers, live totals, or fixed Top-N outputs.
_Avoid_: prompt snippet, policy gate, memory note

**World Fact**:
A verified domain reference truth (such as a schema definition or metric taxonomy) kept separate from mutable operating rules and unverified failure notes.
_Avoid_: data point, row snapshot, live record

**Incident Retro**:
A sanitized post-mortem of a failed agent run capturing the failure pattern and root cause so recurring mistakes become Guidance Cards and checks.
_Avoid_: log dump, bug ticket, raw trace

**Approval Record**:
An immutable human sign-off binding a specific Guidance Card version to an explicit reviewer decision before it can influence an agent run.
_Avoid_: whitelist, flag, auto-approval

### Evaluation & Domain Packs

**Review Note**:
A plain-English note seeded from a failed trace where a domain expert states the failure pattern, a generalizable rule, and check criteria — never hard-coded volatile answers.
_Avoid_: test fixture, annotation, expected output

**Property Invariant**:
A deterministic, filter- and time-invariant condition every valid answer or tool call for a rule must satisfy regardless of date range, slice, or underlying rows.
_Avoid_: golden string, hardcoded assertion, rubric

**Dynamic Oracle**:
A parameterized reference specification that computes the expected result on the fly for whichever filter, time window, or fixture snapshot is evaluated.
_Avoid_: static snapshot, hardcoded answer, mock

**Domain Pack**:
An isolated bundle of synthetic fixtures, parser checks, and Dynamic Oracles (such as Text2SQL) layered onto the domain-agnostic core without altering it.
_Avoid_: core module, plugin, template

**Sweep Profile**:
A reusable set of synthetic parameter slices (such as regions, time windows, or limits) used to expand one parametric Review Note into multi-slice evaluation cases without hard-coding literals into rules.
_Avoid_: test matrix, hardcoded params, fixture rows

### Runtime

**Guidance Runtime**:
The framework-agnostic runtime boundary that performs per-call SHA-256 verification, deterministic `[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]` injection, and sanitized trace capture without mutating caller state.
_Avoid_: middleware, prompt wrapper, session store
