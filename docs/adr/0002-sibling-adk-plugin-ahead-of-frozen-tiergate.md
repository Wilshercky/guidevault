# Register a sibling ADK plugin ahead of frozen tiergate[adk] v0.4.0

Status: accepted

Rather than modifying `Wilshercky/tiergate` (whose `adapters/adk` module sits at `2,498 / 2,500` LOC, downgrades runtime `state["context_facts"]` to `USER_TICKET`, and keeps a single mutable `last_summary` slot), `guidevault` registers as a separate `BasePlugin` ahead of `tiergate` via `App(plugins=[guidevault_plugin, tiergate_plugin])` (required in `google-adk v2.17.1`, where `Runner(..., plugins=...)` is deprecated). `guidevault` injects hash-verified rules via `before_model_callback` (`llm_request.append_instructions(...)`) inside `[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]` and captures sanitized traces in `on_event_callback` keyed by `invocation_id`, leaving `tiergate[adk] v0.4.0` unchanged and concurrent-safe.
