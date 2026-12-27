# Split vault files by mutability and hash-gate active Guidance Cards

Status: accepted

Because domain experts edit Markdown notes freely in Obsidian while agents consume active rules at runtime, we split the Guidance Vault into human-authored Markdown folders (`world/`, `guidance/`, `retros/`, `inbox/`), CLI-owned compiled checks (`evalsets/`), and an append-only approval ledger (`state/approvals.jsonl`). Any `status: active` card whose canonical SHA-256 hash (semantic frontmatter plus normalized body) lacks a matching latest `approve` record fails closed loudly with `TAMPER_OR_UNAPPROVED` before the model runs, while `inbox/` is never loaded at runtime and `draft` cards remain safe for unapproved iteration.
