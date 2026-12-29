"""Zero-key offline quickstart: read-only MCP adapter + wrap_mcp_client across mcp 1.x and 2.x.

Registers read-only Guidance Vault MCP Resources and Prompt on the installed MCP SDK server
(`MCPServer` on `mcp 2.x` or `FastMCP` on `mcp 1.x`) and wraps an offline MCP client with
`wrap_mcp_client`. When optional companion `tiergate` is installed, also demonstrates
`wrap_mcp_client` outside `TiergateMcpGate`; otherwise skips pairing cleanly.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import importlib.util
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from guidevault import (
    GUIDANCE_BLOCK_START,
    ApprovalAction,
    CheckVerdict,
    GuidanceRuntime,
    append_approval,
    get_core_invariant_checker,
    init_vault,
    load_guidance_cards,
)
from guidevault.adapters.mcp import register_guidevault_mcp, wrap_mcp_client

_CARD_MD = """\
---
id: net_revenue_refund_rule
title: Subtract refunds from gross revenue
domain: commerce
tags:
  - revenue
  - refunds
applies_to:
  - "*"
priority: policy
status: active
---

Always compute net revenue as gross revenue minus completed refunds and exclude voided orders.
"""

_WORLD_FACT_MD = """\
---
id: orders_schema_fact
title: Orders table reference
domain: commerce
tags:
  - schema
  - orders
source: synthetic_catalog
---

Orders table columns: `order_id`, `customer_id`, `region`, `gross_amount`, `refund_amount`.
"""


def _build_mcp_server(name: str) -> Any:
    """Create MCPServer (mcp 2.x) or FastMCP (mcp 1.x) transparently."""
    import mcp.server as mcp_server_mod

    high_cls = getattr(mcp_server_mod, "MCPServer", None)
    if high_cls is None:
        fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
        high_cls = getattr(fastmcp_mod, "FastMCP", None)
    if high_cls is None:
        raise RuntimeError("Installed mcp package exposes neither MCPServer nor FastMCP.")
    return high_cls(name)


def _make_call_tool_result(
    text: str,
    *,
    is_error: bool = False,
    structured: dict[str, Any] | None = None,
) -> Any:
    """Construct mcp.types.CallToolResult compatibly across mcp 1.x and mcp 2.x."""
    import mcp.types as mcp_types

    result_cls: Any = mcp_types.CallToolResult
    model_fields: dict[str, Any] = getattr(result_cls, "model_fields", {})
    err_key = "is_error" if "is_error" in model_fields else "isError"
    struct_key = (
        "structured_content" if "structured_content" in model_fields else "structuredContent"
    )
    kwargs: dict[str, Any] = {
        "content": [mcp_types.TextContent(type="text", text=text)],
        err_key: is_error,
    }
    if structured is not None and struct_key in model_fields:
        kwargs[struct_key] = structured
    return result_cls(**kwargs)


def _is_tool_result_error(result: Any) -> bool:
    return bool(getattr(result, "isError", False) or getattr(result, "is_error", False))


def _extract_resource_text(contents: Any) -> str:
    items = list(contents)
    if not items:
        raise RuntimeError("MCP resource returned empty contents.")
    first = items[0]
    raw = getattr(first, "content", None)
    if raw is None:
        raw = getattr(first, "text", None)
    if not isinstance(raw, str):
        raise RuntimeError(f"Unexpected MCP resource content item: {first!r}")
    return raw


def _extract_prompt_text(prompt_result: Any) -> str:
    messages = getattr(prompt_result, "messages", ())
    chunks: list[str] = []
    for msg in messages:
        content = getattr(msg, "content", None)
        text = getattr(content, "text", None)
        if isinstance(text, str):
            chunks.append(text)
    return "\n".join(chunks)


class _OfflineMcpClient:
    """Deterministic in-memory MCP client for offline quickstart verification."""

    def __init__(self) -> None:
        self.executed: list[tuple[str, dict[str, Any] | None]] = []

    async def list_tools(self) -> dict[str, Any]:
        return {"tools": [{"name": "query_metrics"}, {"name": "drop_warehouse"}]}

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        self.executed.append((name, arguments))
        if arguments and arguments.get("simulate_error"):
            return _make_call_tool_result("Simulated upstream timeout", is_error=True)
        payload = {"status": "ok", "tool": name, "region": (arguments or {}).get("region", "EMEA")}
        return _make_call_tool_result(
            json.dumps(payload),
            is_error=False,
            structured=payload,
        )


def _seed_approved_vault(vault: Path) -> None:
    init_vault(vault)
    (vault / "guidance" / "net_revenue_refund_rule.md").write_text(_CARD_MD, encoding="utf-8")
    (vault / "world" / "orders_schema_fact.md").write_text(_WORLD_FACT_MD, encoding="utf-8")
    cards = load_guidance_cards(vault)
    for card in cards:
        append_approval(
            vault,
            card_id=card.id,
            action=ApprovalAction.APPROVE,
            spec_hash=card.spec_hash,
            approved_by="sme_reviewer",
            note="Approved for MCP quickstart",
        )


async def _run_optional_tiergate_mcp_pairing(runtime: GuidanceRuntime) -> None:
    if importlib.util.find_spec("tiergate") is None:
        print(
            "[tiergate pairing] skipped (optional companion 'tiergate' is not installed; "
            "install with: pip install 'guidevault[mcp]' 'tiergate[mcp]>=0.5.0,<0.6')"
        )
        return

    from pydantic import BaseModel, ConfigDict
    from tiergate.adapters.mcp import TiergateMcpGate
    from tiergate.models import PolicyGateVerdict
    from tiergate.policies import ToolPolicy, ToolRule

    class _QueryArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        region: str
        simulate_error: bool = False

    class _DropArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        target: str

    policy = ToolPolicy(
        rules={
            "query_metrics": ToolRule(args_model=_QueryArgs, verdict=PolicyGateVerdict.ALLOW),
            "drop_warehouse": ToolRule(args_model=_DropArgs, verdict=PolicyGateVerdict.DENY),
        }
    )
    gate = TiergateMcpGate(policy)
    raw_client = _OfflineMcpClient()
    gated_client = gate.wrap_client_session(raw_client)
    checker = get_core_invariant_checker("core.no_tiergate_deny")

    # 1. Allowed call: wrap_mcp_client outside TiergateMcpGate -> executes & PASS
    async with runtime.record("inv_mcp_tg_allow") as rec_allow:
        traced = wrap_mcp_client(gated_client, rec_allow)
        res_ok = await traced.call_tool("query_metrics", {"region": "EMEA"})
        if _is_tool_result_error(res_ok):
            raise RuntimeError("Expected allowed MCP tool call to succeed.")
    if len(raw_client.executed) != 1:
        raise RuntimeError(f"Expected 1 underlying execution, got {len(raw_client.executed)}")
    if checker.evaluate(rec_allow.to_case_record(), {}).verdict is not CheckVerdict.PASS:
        raise RuntimeError("Expected core.no_tiergate_deny PASS on allowed MCP call.")

    # 2. Denied call: blocked by TiergateMcpGate (0 extra executions) & FAIL
    async with runtime.record("inv_mcp_tg_deny") as rec_deny:
        traced = wrap_mcp_client(gated_client, rec_deny)
        res_deny = await traced.call_tool("drop_warehouse", {"target": "orders"})
        if not _is_tool_result_error(res_deny):
            raise RuntimeError("Expected denied MCP tool call to return an error CallToolResult.")
    if len(raw_client.executed) != 1:
        raise RuntimeError("Denied tool must not execute underlying MCP client.")
    if checker.evaluate(rec_deny.to_case_record(), {}).verdict is not CheckVerdict.FAIL:
        raise RuntimeError("Expected core.no_tiergate_deny FAIL on denied MCP call.")

    # 3. Ordinary tool error on allowed tool: stays PASS (not misclassified as policy denial)
    async with runtime.record("inv_mcp_tg_err") as rec_err:
        traced = wrap_mcp_client(gated_client, rec_err)
        res_err = await traced.call_tool(
            "query_metrics",
            {"region": "EMEA", "simulate_error": True},
        )
        if not _is_tool_result_error(res_err):
            raise RuntimeError("Expected simulated tool error to report error status.")
    if checker.evaluate(rec_err.to_case_record(), {}).verdict is not CheckVerdict.PASS:
        raise RuntimeError("Ordinary tool error must not trigger core.no_tiergate_deny FAIL.")

    print(
        "[tiergate pairing] TiergateMcpGate paired check PASS "
        "(wrap_mcp_client outside TiergateMcpGate: allow=PASS, deny=FAIL, tool_error=PASS)"
    )


async def _run_async() -> None:
    mcp_version = importlib.metadata.version("mcp")
    with tempfile.TemporaryDirectory(prefix="gv-mcp-quickstart-") as tmp_dir:
        vault = Path(tmp_dir) / "vault"
        _seed_approved_vault(vault)

        # 1. Read-only MCP Resources + Prompt registration (mcp 1.x FastMCP or mcp 2.x MCPServer)
        server = _build_mcp_server("guidevault-quickstart")
        register_guidevault_mcp(server, vault)

        resources = await server.list_resources()
        uris = sorted(str(r.uri) for r in resources)
        if uris != ["guidevault://cards", "guidevault://world"]:
            raise RuntimeError(f"Unexpected MCP resource URIs: {uris}")

        cards_json = json.loads(
            _extract_resource_text(await server.read_resource("guidevault://cards"))
        )
        if [c["id"] for c in cards_json] != ["net_revenue_refund_rule"]:
            raise RuntimeError(f"Unexpected cards payload: {cards_json}")

        card_detail = json.loads(
            _extract_resource_text(
                await server.read_resource("guidevault://card/net_revenue_refund_rule")
            )
        )
        if card_detail["id"] != "net_revenue_refund_rule":
            raise RuntimeError(f"Unexpected card detail: {card_detail}")

        world_json = json.loads(
            _extract_resource_text(await server.read_resource("guidevault://world"))
        )
        if [w["id"] for w in world_json] != ["orders_schema_fact"]:
            raise RuntimeError(f"Unexpected world facts payload: {world_json}")

        prompt_res = await server.get_prompt(
            "guidevault_guidance",
            {"query": "compute net revenue subtracting refunds"},
        )
        prompt_text = _extract_prompt_text(prompt_res)
        if GUIDANCE_BLOCK_START not in prompt_text:
            raise RuntimeError("Expected GUIDANCE_BLOCK_START in guidevault_guidance prompt.")

        # 2. Standalone wrap_mcp_client trace capture (zero tiergate required)
        runtime = GuidanceRuntime(vault)
        raw_client = _OfflineMcpClient()
        checker = get_core_invariant_checker("core.no_tiergate_deny")
        async with runtime.record("inv_mcp_standalone") as recorder:
            traced = wrap_mcp_client(raw_client, recorder)
            ok_res = await traced.call_tool("query_metrics", {"region": "EMEA"})
            if _is_tool_result_error(ok_res):
                raise RuntimeError("Expected standalone MCP call_tool to succeed.")
            err_res = await traced.call_tool(
                "query_metrics",
                {"region": "EMEA", "simulate_error": True},
            )
            if not _is_tool_result_error(err_res):
                raise RuntimeError("Expected simulated MCP tool error to report error status.")
            recorder.record_final_response("MCP standalone quickstart completed.")

        standalone_record = recorder.to_case_record()
        if checker.evaluate(standalone_record, {}).verdict is not CheckVerdict.PASS:
            raise RuntimeError("Standalone ordinary tool error must pass core.no_tiergate_deny.")
        trace_path = recorder.save_trace()
        if not trace_path.is_file():
            raise RuntimeError("Expected sanitized MCP trace file to be persisted.")

        print(
            f"[mcp quickstart] mcp=={mcp_version} ({type(server).__name__}): "
            "guidevault://cards, guidevault://world, guidevault_guidance, "
            "and wrap_mcp_client PASS"
        )

        # 3. Opt-in standalone-safe TiergateMcpGate pairing
        await _run_optional_tiergate_mcp_pairing(runtime)


def main() -> int:
    os.environ["GEMINI_API_KEY"] = ""
    asyncio.run(_run_async())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
