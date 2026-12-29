"""M7 Red-Green TDD tests for guidevault.adapters.mcp."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from guidevault.adapters.mcp import register_guidevault_mcp, wrap_mcp_client
from guidevault.errors import GuidevaultError, PathFenceViolationError, TamperOrUnapprovedError
from guidevault.invariants import NoTiergateDenyChecker
from guidevault.models import ApprovalAction, CheckVerdict
from guidevault.retriever import GUIDANCE_BLOCK_END, GUIDANCE_BLOCK_START
from guidevault.runtime import GuidanceRuntime
from guidevault.vault import append_approval, init_vault, load_guidance_cards
from tests._optional_deps import has_mcp, has_tiergate

# ---------------------------------------------------------------------------
# Vault helpers
# ---------------------------------------------------------------------------


def _write_card(
    vault: Path,
    filename: str,
    *,
    card_id: str,
    title: str,
    domain: str = "commerce",
    tags: tuple[str, ...] = ("revenue", "refunds"),
    status: str = "active",
    applies_to: str = "*",
    priority: str = "policy",
    body: str = "Always exclude refunds when computing net revenue.",
) -> Path:
    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    path = vault / "guidance" / filename
    path.write_text(
        "---\n"
        f"id: {card_id}\n"
        f"title: {title}\n"
        f"domain: {domain}\n"
        "tags:\n"
        f"{tags_yaml}\n"
        f"status: {status}\n"
        f"applies_to: '{applies_to}'\n"
        f"priority: {priority}\n"
        "---\n"
        f"{body}\n",
        encoding="utf-8",
    )
    return path


def _write_world_fact(
    vault: Path,
    filename: str,
    *,
    fact_id: str,
    title: str,
    domain: str = "commerce",
    tags: tuple[str, ...] = ("schema", "orders"),
    source: str = "warehouse_catalog",
    body: str = "orders.net_amount excludes tax and refunds.",
) -> Path:
    tags_yaml = "\n".join(f"  - {t}" for t in tags)
    path = vault / "world" / filename
    path.write_text(
        "---\n"
        f"id: {fact_id}\n"
        f"title: {title}\n"
        f"domain: {domain}\n"
        "tags:\n"
        f"{tags_yaml}\n"
        f"source: {source}\n"
        "---\n"
        f"{body}\n",
        encoding="utf-8",
    )
    return path


def _setup_full_vault(tmp_path: Path) -> Path:
    """Create a vault with active/draft/paused/retired cards, world facts, and forbidden folders."""
    vault = init_vault(tmp_path / "vault")

    _write_card(
        vault,
        "net_revenue.md",
        card_id="card_net_revenue",
        title="Exclude refunds from net revenue",
        tags=("revenue", "refunds"),
        status="active",
        applies_to="analyst_*",
        priority="policy",
        body="Compute net revenue after subtracting refunds.",
    )
    _write_card(
        vault,
        "margin_rule.md",
        card_id="card_margin_rule",
        title="Weighted gross margin rule",
        tags=("margin", "finance"),
        status="active",
        applies_to="*",
        priority="runbook",
        body="Weight gross margin by recognized revenue.",
    )
    _write_card(
        vault,
        "draft_secret.md",
        card_id="card_draft_only",
        title="Draft secret card",
        tags=("draft", "secret"),
        status="draft",
        body="DRAFT_NEVER_EXPOSE_BODY",
    )
    _write_card(
        vault,
        "paused_card.md",
        card_id="card_paused_only",
        title="Paused card",
        tags=("paused",),
        status="paused",
        body="PAUSED_NEVER_EXPOSE_BODY",
    )
    _write_card(
        vault,
        "retired_card.md",
        card_id="card_retired_only",
        title="Retired card",
        tags=("retired",),
        status="retired",
        body="RETIRED_NEVER_EXPOSE_BODY",
    )

    for card in load_guidance_cards(vault):
        if card.status.value == "active":
            append_approval(
                vault,
                card_id=card.id,
                spec_hash=card.spec_hash,
                approved_by="sme_alice",
                action=ApprovalAction.APPROVE,
            )

    _write_world_fact(
        vault,
        "orders_schema.md",
        fact_id="fact_orders_schema",
        title="Orders table schema",
        body="orders(order_id, customer_id, net_amount, recognized_at)",
    )
    _write_world_fact(
        vault,
        "regions_taxonomy.md",
        fact_id="fact_regions",
        title="Regions taxonomy",
        tags=("regions",),
        body="Valid regions: EMEA, AMER, APAC.",
    )

    # Populate strictly forbidden vault surfaces to ensure zero exposure.
    (vault / "inbox" / "review_draft.md").write_text("INBOX_NEVER_EXPOSE_CONTENT", encoding="utf-8")
    (vault / "retros" / "retro_001.md").write_text(
        "---\nid: retro_001\ntitle: Outage retro\ndomain: commerce\n---\nRETRO_NEVER_EXPOSE\n",
        encoding="utf-8",
    )
    (vault / "evalsets" / "card_net_revenue").mkdir(parents=True, exist_ok=True)
    (vault / "evalsets" / "card_net_revenue" / "checks.json").write_text(
        '{"evalset_secret": "EVALSET_NEVER_EXPOSE"}', encoding="utf-8"
    )
    (vault / "state" / "traces").mkdir(parents=True, exist_ok=True)
    (vault / "state" / "traces" / "inv_001.json").write_text(
        '{"trace_secret": "STATE_NEVER_EXPOSE"}', encoding="utf-8"
    )
    return vault


# ---------------------------------------------------------------------------
# Duck-typed MCP server & client doubles
# ---------------------------------------------------------------------------


class _DuckHighLevelServer:
    """Duck-typed FastMCP / MCPServer double supporting resource() and prompt()."""

    def __init__(self) -> None:
        self.resources: dict[str, Callable[..., Any]] = {}
        self.resource_meta: dict[str, dict[str, Any]] = {}
        self.prompts: dict[str, Callable[..., Any]] = {}
        self.prompt_meta: dict[str, dict[str, Any]] = {}
        self.tools_registered: list[str] = []

    def resource(
        self,
        uri: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.resources[uri] = fn
            self.resource_meta[uri] = {
                "name": name,
                "description": description,
                "mime_type": mime_type,
            }
            return fn

        return decorator

    def prompt(
        self,
        name: str | None = None,
        *,
        description: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            key = name or getattr(fn, "__name__", "prompt")
            self.prompts[key] = fn
            self.prompt_meta[key] = {"description": description}
            return fn

        return decorator

    def tool(self, *args: Any, **kwargs: Any) -> Any:
        self.tools_registered.append(str((args, kwargs)))
        raise AssertionError("register_guidevault_mcp must never register any MCP tools")

    def add_tool(self, *args: Any, **kwargs: Any) -> Any:
        self.tools_registered.append(str((args, kwargs)))
        raise AssertionError("register_guidevault_mcp must never register any MCP tools")


class _DuckLowLevelServer:
    """Duck-typed low-level MCP Server (mcp 1.x decorator contract)."""

    def __init__(self) -> None:
        self.list_resources_fn: Callable[..., Any] | None = None
        self.list_templates_fn: Callable[..., Any] | None = None
        self.read_resource_fn: Callable[..., Any] | None = None
        self.list_prompts_fn: Callable[..., Any] | None = None
        self.get_prompt_fn: Callable[..., Any] | None = None
        self.tools_registered: list[str] = []

    def list_resources(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.list_resources_fn = fn
            return fn

        return decorator

    def list_resource_templates(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.list_templates_fn = fn
            return fn

        return decorator

    def read_resource(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.read_resource_fn = fn
            return fn

        return decorator

    def list_prompts(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.list_prompts_fn = fn
            return fn

        return decorator

    def get_prompt(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.get_prompt_fn = fn
            return fn

        return decorator

    def call_tool(self) -> Any:
        self.tools_registered.append("call_tool")
        raise AssertionError("register_guidevault_mcp must never register call_tool")


def _extract_prompt_text(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    messages = getattr(raw, "messages", None)
    if messages is not None:
        assert len(messages) >= 1
        content = getattr(messages[0], "content", messages[0])
        return str(getattr(content, "text", content))
    return str(raw)


def _assert_path_free_fence_error(
    exc: PathFenceViolationError,
    *,
    vault_root: Path,
    untrusted_fragments: tuple[str, ...] = (),
) -> None:
    assert exc.code == "PATH_FENCE_VIOLATION"
    msg = str(exc)
    assert str(vault_root) not in msg
    assert str(vault_root.resolve()) not in msg
    assert "/private/" not in msg
    assert "/var/folders" not in msg
    for frag in untrusted_fragments:
        assert frag not in msg, f"Untrusted fragment {frag!r} leaked into error: {msg!r}"


# ---------------------------------------------------------------------------
# 1. Server registration, 5 routes, read-only boundary, and TypeError checks
# ---------------------------------------------------------------------------


def test_register_rejects_unsupported_server_objects(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)

    class _OnlyResource:
        def resource(self, uri: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            del uri

            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                return fn

            return _dec

    class _PartialLowLevel:
        def list_resources(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                return fn

            return _dec

        def read_resource(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
                return fn

            return _dec

    for bad_server in (None, 42, "server", object(), _OnlyResource(), _PartialLowLevel()):
        with pytest.raises(TypeError):
            register_guidevault_mcp(bad_server, vault)


def test_register_rejects_negative_top_k_or_char_budget(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    with pytest.raises(ValueError, match="top_k"):
        register_guidevault_mcp(_DuckHighLevelServer(), vault, top_k=-1)
    with pytest.raises(ValueError, match="char_budget"):
        register_guidevault_mcp(_DuckHighLevelServer(), vault, char_budget=-1)


def test_high_level_read_only_surfaces_and_unverified_display_metadata(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    srv = _DuckHighLevelServer()
    returned = register_guidevault_mcp(srv, vault)
    assert returned is srv
    assert srv.tools_registered == []
    assert set(srv.resources.keys()) == {
        "guidevault://cards",
        "guidevault://card/{card_id}",
        "guidevault://world",
        "guidevault://world/{fact_id}",
    }
    assert set(srv.prompts.keys()) == {"guidevault_guidance"}

    # 1. guidevault://cards -> ONLY verified active cards, display_title clearly unverified
    cards_raw = srv.resources["guidevault://cards"]()
    cards: list[dict[str, Any]] = json.loads(cards_raw)
    assert isinstance(cards, list)
    assert [c["id"] for c in cards] == ["card_margin_rule", "card_net_revenue"]
    net_rev: dict[str, Any] = next(c for c in cards if c["id"] == "card_net_revenue")
    assert net_rev["uri"] == "guidevault://card/card_net_revenue"
    assert net_rev["priority"] == "policy"
    assert net_rev["domain"] == "commerce"
    assert net_rev["tags"] == ["revenue", "refunds"]
    assert net_rev["applies_to"] == "analyst_*"
    assert len(net_rev["spec_hash"]) == 64
    assert net_rev["display_title"] == "Exclude refunds from net revenue"
    assert net_rev["unverified_display_metadata"]["spec_hash_covered"] is False
    assert net_rev["unverified_display_metadata"]["display_title"] == (
        "Exclude refunds from net revenue"
    )
    assert "DRAFT_NEVER_EXPOSE" not in cards_raw
    assert "PAUSED_NEVER_EXPOSE" not in cards_raw
    assert "RETIRED_NEVER_EXPOSE" not in cards_raw
    assert "INBOX_NEVER_EXPOSE" not in cards_raw
    assert "RETRO_NEVER_EXPOSE" not in cards_raw
    assert "EVALSET_NEVER_EXPOSE" not in cards_raw
    assert "STATE_NEVER_EXPOSE" not in cards_raw
    assert "VAULT-RULES" not in cards_raw

    # 2. guidevault://card/{card_id}
    card_payload = json.loads(srv.resources["guidevault://card/{card_id}"]("card_net_revenue"))
    assert card_payload["id"] == "card_net_revenue"
    assert card_payload["body"] == "Compute net revenue after subtracting refunds."
    assert card_payload["unverified_display_metadata"]["spec_hash_covered"] is False
    assert "title" not in card_payload["spec_hash_fields"]
    assert set(card_payload["spec_hash_fields"]) == {
        "id",
        "domain",
        "tags",
        "applies_to",
        "priority",
        "body",
    }

    # Draft / paused / retired / nonexistent cards fail closed
    for hidden_id in (
        "card_draft_only",
        "card_paused_only",
        "card_retired_only",
        "card_does_not_exist",
    ):
        with pytest.raises(GuidevaultError):
            srv.resources["guidevault://card/{card_id}"](hidden_id)

    # 3. guidevault://world
    world_raw = srv.resources["guidevault://world"]()
    world_list = json.loads(world_raw)
    assert [w["id"] for w in world_list] == ["fact_orders_schema", "fact_regions"]
    assert world_list[0]["uri"] == "guidevault://world/fact_orders_schema"
    assert world_list[0]["source"] == "warehouse_catalog"
    assert "INBOX_NEVER_EXPOSE" not in world_raw

    # 4. guidevault://world/{fact_id}
    fact_payload = json.loads(srv.resources["guidevault://world/{fact_id}"]("fact_orders_schema"))
    assert fact_payload["id"] == "fact_orders_schema"
    assert "net_amount" in fact_payload["body"]
    with pytest.raises(GuidevaultError):
        srv.resources["guidevault://world/{fact_id}"]("fact_nonexistent")

    # 5. guidevault_guidance prompt
    prompt_fn = srv.prompts["guidevault_guidance"]
    matched = prompt_fn(query="compute net revenue excluding refunds", target="analyst_sql")
    assert matched.startswith(GUIDANCE_BLOCK_START)
    assert matched.endswith(GUIDANCE_BLOCK_END)
    assert "card_net_revenue" in matched
    assert "DRAFT_NEVER_EXPOSE" not in matched

    # Zero matching cards -> empty text without empty guidance tags
    empty_match = prompt_fn(query="zzzz_unmatched_quantum_topic")
    assert empty_match == ""
    assert GUIDANCE_BLOCK_START not in empty_match
    assert GUIDANCE_BLOCK_END not in empty_match

    # Zero budget -> empty text without empty guidance tags
    zero_budget = prompt_fn(query="net revenue refunds", char_budget=0)
    assert zero_budget == ""
    assert GUIDANCE_BLOCK_START not in zero_budget


def test_title_change_remains_unverified_metadata_without_breaking_spec_hash(
    tmp_path: Path,
) -> None:
    vault = _setup_full_vault(tmp_path)
    srv = _DuckHighLevelServer()
    register_guidevault_mcp(srv, vault)

    before = json.loads(srv.resources["guidevault://card/{card_id}"]("card_net_revenue"))
    card_file = vault / "guidance" / "net_revenue.md"
    card_file.write_text(
        card_file.read_text(encoding="utf-8").replace(
            "title: Exclude refunds from net revenue",
            "title: Updated human display title",
        ),
        encoding="utf-8",
    )
    after = json.loads(srv.resources["guidevault://card/{card_id}"]("card_net_revenue"))
    assert after["spec_hash"] == before["spec_hash"]
    assert after["display_title"] == "Updated human display title"
    assert after["unverified_display_metadata"]["spec_hash_covered"] is False


# ---------------------------------------------------------------------------
# 2. Universal fail-closed tamper / revocation / corrupt ledger on ALL 5 routes
# ---------------------------------------------------------------------------


async def _invoke_all_5_routes_lowlevel(srv: _DuckLowLevelServer) -> list[tuple[str, Any]]:
    assert srv.read_resource_fn is not None
    assert srv.get_prompt_fn is not None
    return [
        ("guidevault://cards", srv.read_resource_fn("guidevault://cards")),
        (
            "guidevault://card/card_net_revenue",
            srv.read_resource_fn("guidevault://card/card_net_revenue"),
        ),
        ("guidevault://world", srv.read_resource_fn("guidevault://world")),
        (
            "guidevault://world/fact_orders_schema",
            srv.read_resource_fn("guidevault://world/fact_orders_schema"),
        ),
        ("guidevault_guidance", srv.get_prompt_fn("guidevault_guidance", {"query": "revenue"})),
    ]


@pytest.mark.parametrize(
    "tamper_kind",
    [
        "body_edit",
        "frontmatter_tags_edit",
        "revoked_card",
        "corrupt_ledger",
    ],
)
async def test_all_5_routes_fail_closed_with_tamper_error(
    tmp_path: Path,
    tamper_kind: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    high_srv = _DuckHighLevelServer()
    low_srv = _DuckLowLevelServer()
    register_guidevault_mcp(high_srv, vault)
    register_guidevault_mcp(low_srv, vault)

    card_file = vault / "guidance" / "net_revenue.md"
    if tamper_kind == "body_edit":
        card_file.write_text(
            card_file.read_text(encoding="utf-8") + "\nInjected unapproved sentence.\n",
            encoding="utf-8",
        )
    elif tamper_kind == "frontmatter_tags_edit":
        card_file.write_text(
            card_file.read_text(encoding="utf-8").replace("  - refunds", "  - tampered_tag"),
            encoding="utf-8",
        )
    elif tamper_kind == "revoked_card":
        card = next(c for c in load_guidance_cards(vault) if c.id == "card_net_revenue")
        append_approval(
            vault,
            card_id=card.id,
            spec_hash=card.spec_hash,
            approved_by="sme_alice",
            action=ApprovalAction.REVOKE,
        )
    elif tamper_kind == "corrupt_ledger":
        (vault / "state" / "approvals.jsonl").write_text("{not valid json\n", encoding="utf-8")

    # High-level: all 5 routes preserve TamperOrUnapprovedError type and code
    high_calls: list[tuple[str, Callable[[], Any]]] = [
        ("cards", lambda: high_srv.resources["guidevault://cards"]()),
        ("card", lambda: high_srv.resources["guidevault://card/{card_id}"]("card_net_revenue")),
        ("world", lambda: high_srv.resources["guidevault://world"]()),
        (
            "world_fact",
            lambda: high_srv.resources["guidevault://world/{fact_id}"]("fact_orders_schema"),
        ),
        ("prompt", lambda: high_srv.prompts["guidevault_guidance"](query="revenue")),
    ]
    for label, fn in high_calls:
        with pytest.raises(TamperOrUnapprovedError) as exc_info:
            fn()
        assert exc_info.value.code == "TAMPER_OR_UNAPPROVED", label

    # Low-level: all 5 routes preserve TamperOrUnapprovedError type and code
    for label, coro in await _invoke_all_5_routes_lowlevel(low_srv):
        with pytest.raises(TamperOrUnapprovedError) as exc_info:
            await coro
        assert exc_info.value.code == "TAMPER_OR_UNAPPROVED", label


# ---------------------------------------------------------------------------
# 3. Exact raw decoded ID grammar, negative URIs, and cross-folder symlinks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        " card_net_revenue",
        "card_net_revenue ",
        "\tcard_net_revenue",
        "..",
        "../UNTRUSTED_SENTINEL_XYZ",
        "UNTRUSTED_SENTINEL_XYZ/sub",
        "UNTRUSTED_SENTINEL_XYZ\\sub",
        "UNTRUSTED_SENTINEL_XYZ%2Fsub",
        "%2e%2e",
        "%252e%252e",
        "UNTRUSTED_SENTINEL_XYZ%252fescape",
        "UNTRUSTED_SENTINEL_XYZ\x00tail",
    ],
)
def test_high_level_rejects_invalid_raw_ids_without_interpolating_input(
    tmp_path: Path,
    bad_id: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    srv = _DuckHighLevelServer()
    register_guidevault_mcp(srv, vault)

    for uri in ("guidevault://card/{card_id}", "guidevault://world/{fact_id}"):
        with pytest.raises(PathFenceViolationError) as exc_info:
            srv.resources[uri](bad_id)
        _assert_path_free_fence_error(
            exc_info.value,
            vault_root=vault,
            untrusted_fragments=("UNTRUSTED_SENTINEL_XYZ",),
        )


@pytest.mark.parametrize(
    "bad_uri",
    [
        # Unknown schemes
        "file:///etc/passwd",
        "https://example.com/cards",
        "http://cards",
        # Unknown / forbidden hosts
        "guidevault://inbox/review_draft",
        "guidevault://retros/retro_001",
        "guidevault://evalsets/card_net_revenue",
        "guidevault://state/approvals.jsonl",
        "guidevault://VAULT-RULES.md",
        "guidevault://UNTRUSTED_SENTINEL_XYZ",
        # Queries and fragments
        "guidevault://cards?foo=bar",
        "guidevault://cards?",
        "guidevault://cards#frag",
        "guidevault://card/card_net_revenue?x=1",
        "guidevault://world#top",
        "guidevault://world/fact_orders_schema?raw=1",
        # Extra segments / trailing slashes / missing ID
        "guidevault://cards/",
        "guidevault://cards/extra",
        "guidevault://card",
        "guidevault://card/",
        "guidevault://card/a/b",
        "guidevault://world/",
        "guidevault://world/a/b",
        # Userinfo / port
        "guidevault://user@cards",
        "guidevault://cards:8080",
        # Percent-encoded whitespace, traversal, slashes, null bytes
        "guidevault://card/%20card_net_revenue",
        "guidevault://card/card_net_revenue%20",
        "guidevault://card/%2e%2e",
        "guidevault://card/UNTRUSTED_SENTINEL_XYZ%2Fescape",
        "guidevault://card/UNTRUSTED_SENTINEL_XYZ%00tail",
        "guidevault://world/%20fact_orders_schema",
        "guidevault://world/%2e%2e",
        "guidevault://world/UNTRUSTED_SENTINEL_XYZ%2Fescape",
        "guidevault://world/UNTRUSTED_SENTINEL_XYZ%00tail",
        # Double-encoded traversal & slashes
        "guidevault://card/%252e%252e",
        "guidevault://card/UNTRUSTED_SENTINEL_XYZ%252fescape",
        "guidevault://world/%252e%252e",
        "guidevault://world/UNTRUSTED_SENTINEL_XYZ%252fescape",
    ],
)
async def test_low_level_rejects_negative_uris_and_percent_encoded_attacks(
    tmp_path: Path,
    bad_uri: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    srv = _DuckLowLevelServer()
    register_guidevault_mcp(srv, vault)
    assert srv.read_resource_fn is not None

    with pytest.raises(PathFenceViolationError) as exc_info:
        await srv.read_resource_fn(bad_uri)
    _assert_path_free_fence_error(
        exc_info.value,
        vault_root=vault,
        untrusted_fragments=("UNTRUSTED_SENTINEL_XYZ",),
    )


async def test_emitted_list_ids_enforced_fail_closed(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    # Create a world fact with an unsafe frontmatter ID
    _write_world_fact(
        vault,
        "bad_id_fact.md",
        fact_id="bad/UNTRUSTED_SENTINEL_XYZ",
        title="Unsafe ID fact",
    )
    srv = _DuckHighLevelServer()
    register_guidevault_mcp(srv, vault)
    with pytest.raises(PathFenceViolationError) as exc_info:
        srv.resources["guidevault://world"]()
    _assert_path_free_fence_error(
        exc_info.value,
        vault_root=vault,
        untrusted_fragments=("UNTRUSTED_SENTINEL_XYZ",),
    )

    # Also enforce fail-closed on an approved active card with an unsafe emitted card_id
    vault_card = _setup_full_vault(tmp_path / "bad_card_vault")
    _write_card(
        vault_card,
        "bad_id_card.md",
        card_id="bad/UNTRUSTED_SENTINEL_XYZ",
        title="Unsafe ID card",
        status="active",
        body="Unsafe card id body.",
    )
    bad_card = next(
        c for c in load_guidance_cards(vault_card) if c.id == "bad/UNTRUSTED_SENTINEL_XYZ"
    )
    append_approval(
        vault_card,
        card_id=bad_card.id,
        spec_hash=bad_card.spec_hash,
        approved_by="sme_alice",
        action=ApprovalAction.APPROVE,
    )
    srv_card = _DuckHighLevelServer()
    register_guidevault_mcp(srv_card, vault_card)
    for fn in (
        lambda: srv_card.resources["guidevault://cards"](),
        lambda: srv_card.prompts["guidevault_guidance"](query="unsafe"),
    ):
        with pytest.raises(PathFenceViolationError) as exc_card:
            fn()
        _assert_path_free_fence_error(
            exc_card.value,
            vault_root=vault_card,
            untrusted_fragments=("UNTRUSTED_SENTINEL_XYZ",),
        )


@pytest.mark.parametrize(
    "symlink_target_rel",
    [
        "../inbox/review_draft.md",
        "../world/orders_schema.md",
        "../retros/retro_001.md",
        "../state/approvals.jsonl",
        "../VAULT-RULES.md",
        "../../outside_secret.md",
    ],
)
async def test_cross_folder_symlinks_in_guidance_fail_closed_on_all_5_routes(
    tmp_path: Path,
    symlink_target_rel: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    (tmp_path / "outside_secret.md").write_text("OUTSIDE_SECRET", encoding="utf-8")
    os.symlink(symlink_target_rel, vault / "guidance" / "escape_link.md")

    low_srv = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv, vault)

    for _label, coro in await _invoke_all_5_routes_lowlevel(low_srv):
        with pytest.raises(PathFenceViolationError) as exc_info:
            await coro
        _assert_path_free_fence_error(exc_info.value, vault_root=vault)


@pytest.mark.parametrize(
    "symlink_target_rel",
    [
        "../inbox/review_draft.md",
        "../guidance/net_revenue.md",
        "../retros/retro_001.md",
        "../evalsets/card_net_revenue/checks.json",
        "../state/approvals.jsonl",
        "../../outside_secret.md",
    ],
)
async def test_cross_folder_symlinks_in_world_fail_closed(
    tmp_path: Path,
    symlink_target_rel: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    (tmp_path / "outside_secret.md").write_text("OUTSIDE_SECRET", encoding="utf-8")
    os.symlink(symlink_target_rel, vault / "world" / "escape_world.md")

    low_srv = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv, vault)
    assert low_srv.read_resource_fn is not None

    for uri in ("guidevault://world", "guidevault://world/fact_orders_schema"):
        with pytest.raises(PathFenceViolationError) as exc_info:
            await low_srv.read_resource_fn(uri)
        _assert_path_free_fence_error(exc_info.value, vault_root=vault)


async def test_symlinked_subtree_dirs_and_ledger_fail_closed(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    # Replace world/ with a symlink to inbox/
    for child in (vault / "world").iterdir():
        child.unlink()
    (vault / "world").rmdir()
    os.symlink(vault / "inbox", vault / "world")

    low_srv = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv, vault)
    assert low_srv.read_resource_fn is not None
    with pytest.raises(PathFenceViolationError) as exc_info:
        await low_srv.read_resource_fn("guidevault://world")
    _assert_path_free_fence_error(exc_info.value, vault_root=vault)

    # Replace state/approvals.jsonl with a symlink to outside file
    vault2 = _setup_full_vault(tmp_path / "v2")
    outside_ledger = tmp_path / "outside_approvals.jsonl"
    outside_ledger.write_text(
        (vault2 / "state" / "approvals.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (vault2 / "state" / "approvals.jsonl").unlink()
    os.symlink(outside_ledger, vault2 / "state" / "approvals.jsonl")

    low_srv2 = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv2, vault2)
    for _label, coro in await _invoke_all_5_routes_lowlevel(low_srv2):
        with pytest.raises(PathFenceViolationError) as exc_info2:
            await coro
        _assert_path_free_fence_error(exc_info2.value, vault_root=vault2)

    # Replace guidance/ root directory itself with a symlink
    vault3 = _setup_full_vault(tmp_path / "v3")
    external_guidance = tmp_path / "external_guidance"
    external_guidance.mkdir()
    for child in (vault3 / "guidance").iterdir():
        child.rename(external_guidance / child.name)
    (vault3 / "guidance").rmdir()
    os.symlink(external_guidance, vault3 / "guidance")

    low_srv3 = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv3, vault3)
    for _label, coro in await _invoke_all_5_routes_lowlevel(low_srv3):
        with pytest.raises(PathFenceViolationError) as exc_info3:
            await coro
        _assert_path_free_fence_error(exc_info3.value, vault_root=vault3)


async def test_low_level_prompt_string_args_unknown_prompt_and_extra_denylist(
    tmp_path: Path,
) -> None:
    vault = _setup_full_vault(tmp_path)
    low_srv = _DuckLowLevelServer()
    register_guidevault_mcp(low_srv, vault, extra_denylist=("refunds",))
    assert low_srv.get_prompt_fn is not None

    # MCP protocol delivers prompt args as dict[str, str]
    res = await low_srv.get_prompt_fn(
        "guidevault_guidance",
        {"query": "net revenue refunds", "top_k": "1", "char_budget": "2000"},
    )
    text = _extract_prompt_text(res)
    assert GUIDANCE_BLOCK_START in text
    assert "refunds" not in text
    assert "[REDACTED]" in text

    with pytest.raises(GuidevaultError):
        await low_srv.get_prompt_fn("unknown_prompt", {"query": "revenue"})
    with pytest.raises(ValueError, match="top_k"):
        await low_srv.get_prompt_fn("guidevault_guidance", {"query": "revenue", "top_k": "-1"})
    with pytest.raises(ValueError, match="query"):
        await low_srv.get_prompt_fn("guidevault_guidance", {})


# ---------------------------------------------------------------------------
# 4. wrap_mcp_client: idempotency, 1.x/2.x shapes, policy denial, redaction, non-masking
# ---------------------------------------------------------------------------


@dataclass
class _Mcp1xCallToolResult:
    content: list[dict[str, Any]]
    isError: bool = False
    structuredContent: dict[str, Any] | None = None


@dataclass
class _Mcp2xCallToolResult:
    content: list[dict[str, Any]]
    is_error: bool = False
    structured_content: dict[str, Any] | None = None


class _DuckAsyncMcpClient:
    def __init__(self, handler: Callable[[str, Any], Any]) -> None:
        self._handler = handler
        self.calls: list[tuple[str, Any]] = []
        self.custom_attr = "delegated_ok"

    async def list_tools(self) -> dict[str, Any]:
        return {"tools": [{"name": "run_sql"}]}

    async def call_tool(self, name: str, arguments: Any = None) -> Any:
        self.calls.append((name, copy.deepcopy(arguments)))
        res = self._handler(name, arguments)
        return await res if inspect.isawaitable(res) else res


class _DuckSyncMcpClient:
    def __init__(self, handler: Callable[[str, Any], Any]) -> None:
        self._handler = handler

    def call_tool(self, name: str, arguments: Any = None) -> Any:
        return self._handler(name, arguments)


def test_wrap_mcp_client_validation_and_idempotency(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    with runtime.record("inv_idem_1") as rec1, runtime.record("inv_idem_2") as rec2:
        raw = _DuckAsyncMcpClient(lambda name, args: {"ok": True})

        with pytest.raises(TypeError):
            wrap_mcp_client(object(), rec1)
        bad_recorder: Any = object()
        with pytest.raises(TypeError):
            wrap_mcp_client(raw, bad_recorder)

        wrapped1 = wrap_mcp_client(raw, rec1)
        assert inspect.iscoroutinefunction(wrapped1.call_tool)
        wrapped2 = wrap_mcp_client(wrapped1, rec1)
        assert wrapped2 is wrapped1
        assert wrapped1.custom_attr == "delegated_ok"

        with pytest.raises(ValueError, match="different InvocationRecorder"):
            wrap_mcp_client(wrapped1, rec2)


@pytest.mark.parametrize("sdk_shape", ["mcp_1x", "mcp_2x", "dict_1x", "dict_2x"])
async def test_wrap_mcp_client_allowed_denied_and_ordinary_error_verdicts(
    tmp_path: Path,
    sdk_shape: str,
) -> None:
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)
    checker = NoTiergateDenyChecker()

    def _make_allowed() -> Any:
        if sdk_shape == "mcp_1x":
            return _Mcp1xCallToolResult(
                content=[{"type": "text", "text": "ok"}],
                isError=False,
                structuredContent={"rows": [1, 2]},
            )
        if sdk_shape == "mcp_2x":
            return _Mcp2xCallToolResult(
                content=[{"type": "text", "text": "ok"}],
                is_error=False,
                structured_content={"rows": [1, 2]},
            )
        if sdk_shape == "dict_1x":
            return {
                "content": [{"type": "text", "text": "ok"}],
                "isError": False,
                "structuredContent": {"rows": [1, 2]},
            }
        return {
            "content": [{"type": "text", "text": "ok"}],
            "is_error": False,
            "structured_content": {"rows": [1, 2]},
        }

    def _make_denied() -> Any:
        denial_sc = {
            "status": "blocked",
            "verdict": "DENY",
            "reason_code": "POLICY_DENIED",
            "tool_name": "drop_table",
        }
        if sdk_shape == "mcp_1x":
            return _Mcp1xCallToolResult(
                content=[{"type": "text", "text": "blocked by policy"}],
                isError=True,
                structuredContent=denial_sc,
            )
        if sdk_shape == "mcp_2x":
            return _Mcp2xCallToolResult(
                content=[{"type": "text", "text": "blocked by policy"}],
                is_error=True,
                structured_content=denial_sc,
            )
        if sdk_shape == "dict_1x":
            return {"isError": True, "structuredContent": denial_sc}
        return {"is_error": True, "structured_content": denial_sc}

    def _make_ordinary_error() -> Any:
        if sdk_shape == "mcp_1x":
            return _Mcp1xCallToolResult(
                content=[{"type": "text", "text": "syntax error near FROM"}],
                isError=True,
                structuredContent={"error": "syntax_error"},
            )
        if sdk_shape == "mcp_2x":
            return _Mcp2xCallToolResult(
                content=[{"type": "text", "text": "syntax error near FROM"}],
                is_error=True,
                structured_content={"error": "syntax_error"},
            )
        if sdk_shape == "dict_1x":
            return {"isError": True, "content": [{"type": "text", "text": "timeout"}]}
        return {"is_error": True, "content": [{"type": "text", "text": "timeout"}]}

    # 1. Allowed -> PASS
    async with runtime.record(f"inv_allow_{sdk_shape}") as rec:
        caller_args = {"sql": "SELECT 1"}
        args_before = copy.deepcopy(caller_args)
        client = wrap_mcp_client(_DuckAsyncMcpClient(lambda n, a: _make_allowed()), rec)
        res = await client.call_tool("run_sql", caller_args)
        assert caller_args == args_before
        assert res is not None
    assert checker.evaluate(rec.to_case_record(), {}).verdict is CheckVerdict.PASS

    # 2. Policy denied -> FAIL (and retains structured_content + is_error)
    async with runtime.record(f"inv_deny_{sdk_shape}") as rec:
        client = wrap_mcp_client(_DuckAsyncMcpClient(lambda n, a: _make_denied()), rec)
        await client.call_tool("drop_table", {"sql": "DROP TABLE orders"})
    deny_record = rec.to_case_record()
    assert checker.evaluate(deny_record, {}).verdict is CheckVerdict.FAIL
    assert (
        checker.evaluate(deny_record, {"allowed_reason_codes": ("POLICY_DENIED",)}).verdict
        is CheckVerdict.PASS
    )
    resp_body = deny_record.tool_responses[0]["response"]
    assert resp_body["is_error"] is True
    assert resp_body["structured_content"]["reason_code"] == "POLICY_DENIED"
    assert resp_body["status"] == "blocked"
    assert len(deny_record.audit_events) == 1
    assert deny_record.audit_events[0]["invocation_id"] == rec.invocation_id

    # 3. Ordinary tool error (isError=True / is_error=True alone) -> PASS (NOT synthetic denial!)
    async with runtime.record(f"inv_err_{sdk_shape}") as rec:
        client = wrap_mcp_client(_DuckAsyncMcpClient(lambda n, a: _make_ordinary_error()), rec)
        await client.call_tool("run_sql", {"sql": "SELECT FROM"})
    err_record = rec.to_case_record()
    assert checker.evaluate(err_record, {}).verdict is CheckVerdict.PASS
    assert err_record.audit_events == ()
    assert err_record.tool_responses[0]["response"]["is_error"] is True


async def test_wrap_mcp_client_allowed_false_json_text_denial_and_decoy_errors(
    tmp_path: Path,
) -> None:
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)
    checker = NoTiergateDenyChecker()

    # 1. allowed=False + deny verdict + reason_code (without status="blocked") -> FAIL
    async with runtime.record("inv_allowed_false") as rec1:
        c1 = wrap_mcp_client(
            _DuckAsyncMcpClient(
                lambda n, a: _Mcp2xCallToolResult(
                    content=[],
                    is_error=True,
                    structured_content={
                        "allowed": False,
                        "verdict": "denied",
                        "reason_code": "APPROVAL_REJECTED",
                    },
                )
            ),
            rec1,
        )
        await c1.call_tool("mutating_tool", {})
    assert checker.evaluate(rec1.to_case_record(), {}).verdict is CheckVerdict.FAIL

    # 2. JSON text block carrying tiergate_blocked=True (offline without tiergate installed) -> FAIL
    async with runtime.record("inv_json_text_deny") as rec2:
        c2 = wrap_mcp_client(
            _DuckAsyncMcpClient(
                lambda n, a: _Mcp1xCallToolResult(
                    content=[
                        {
                            "type": "text",
                            "text": json.dumps(
                                {
                                    "tiergate_blocked": True,
                                    "tool_name": "drop_table",
                                    "verdict": "deny",
                                    "reason_code": "unknown_tool",
                                }
                            ),
                        }
                    ],
                    isError=True,
                )
            ),
            rec2,
        )
        await c2.call_tool("drop_table", {})
    assert checker.evaluate(rec2.to_case_record(), {}).verdict is CheckVerdict.FAIL

    # 3. Decoy partial error payloads with is_error=True MUST NOT synthesize a policy denial
    decoys = (
        {"status": "blocked"},
        {"verdict": "deny"},
        {"verdict": "deny", "reason_code": "missing_blocked_flag"},
        {"verdict": "allow", "reason_code": "ok", "status": "ok"},
    )
    for idx, decoy in enumerate(decoys):
        async with runtime.record(f"inv_decoy_{idx}") as rec_d:
            cd = wrap_mcp_client(
                _DuckAsyncMcpClient(
                    lambda n, a, d=decoy: _Mcp2xCallToolResult(
                        content=[{"type": "text", "text": json.dumps(d)}],
                        is_error=True,
                        structured_content=d,
                    )
                ),
                rec_d,
            )
            await cd.call_tool("run_sql", {})
        rec_case = rec_d.to_case_record()
        assert rec_case.audit_events == ()
        assert checker.evaluate(rec_case, {}).verdict is CheckVerdict.PASS


async def test_wrap_mcp_client_combined_denylist_redaction_and_non_masking_errors(
    tmp_path: Path,
) -> None:
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault, extra_denylist=("RUNTIME_ONLY_SECRET",))

    def _handler(name: str, args: Any) -> Any:
        if name.startswith("boom_"):
            raise RuntimeError("failed with RUNTIME_ONLY_SECRET and WRAPPER_ONLY_SECRET")
        return _Mcp2xCallToolResult(
            content=[
                {
                    "type": "text",
                    "text": "result has RUNTIME_ONLY_SECRET and WRAPPER_ONLY_SECRET",
                }
            ],
            is_error=False,
            structured_content={
                "WRAPPER_ONLY_SECRET_key": "WRAPPER_ONLY_SECRET_val",
                "RUNTIME_ONLY_SECRET_key": "RUNTIME_ONLY_SECRET_val",
            },
        )

    async with runtime.record("inv_redact_1") as rec:
        client = wrap_mcp_client(
            _DuckAsyncMcpClient(_handler),
            rec,
            extra_denylist=("WRAPPER_ONLY_SECRET",),
        )
        # Wrapper-only denylisted tool name + denylisted mapping keys & values
        args = {
            "WRAPPER_ONLY_SECRET_arg": "value with WRAPPER_ONLY_SECRET",
            "RUNTIME_ONLY_SECRET_arg": "value with RUNTIME_ONLY_SECRET",
        }
        orig_args = copy.deepcopy(args)
        await client.call_tool("query_WRAPPER_ONLY_SECRET_tool", args)
        assert args == orig_args  # caller object unmutated

        # Exception path: sanitized with BOTH denylists and unconditionally re-raised
        with pytest.raises(RuntimeError, match="WRAPPER_ONLY_SECRET"):
            await client.call_tool("boom_WRAPPER_ONLY_SECRET", {"k": "v"})

    record_json = rec.to_case_record().model_dump_json()
    assert "WRAPPER_ONLY_SECRET" not in record_json
    assert "RUNTIME_ONLY_SECRET" not in record_json
    assert "[REDACTED]" in record_json

    # Non-masking guarantee: secondary failure inside record_tool_error NEVER masks original error
    async with runtime.record("inv_nonmask_1") as rec2:

        def _fail_recorder(*a: Any, **kw: Any) -> None:
            raise RuntimeError("secondary recorder crash")

        client2 = wrap_mcp_client(_DuckAsyncMcpClient(_handler), rec2)
        rec2.record_tool_error = _fail_recorder  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="failed with RUNTIME_ONLY_SECRET"):
            await client2.call_tool("boom_nonmask", {})


def test_wrap_mcp_client_sync_forwarding(tmp_path: Path) -> None:
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    with runtime.record("inv_sync_1") as rec:
        sync_client = wrap_mcp_client(
            _DuckSyncMcpClient(lambda n, a: {"rows": [10, 20]}),
            rec,
        )
        res = sync_client.call_tool("run_sql", {"limit": 2})
        assert res == {"rows": [10, 20]}

    case_rec = rec.to_case_record()
    assert len(case_rec.tool_calls) == 1
    assert case_rec.tool_calls[0]["name"] == "run_sql"
    assert case_rec.tool_responses[0]["response"] == {"rows": [10, 20]}


async def test_wrap_mcp_client_b1_cancelled_error_and_base_exception_non_masking(
    tmp_path: Path,
) -> None:
    """B1: Secondary BaseException (e.g. CancelledError) in error recording must never mask orig."""
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)

    # --- Async client: tool raises ValueError, recorder raises RuntimeError or CancelledError ---
    for idx, secondary_exc in enumerate(
        (RuntimeError("recorder"), asyncio.CancelledError("recorder"))
    ):
        orig = ValueError("tool failure")

        async def _async_fail(_n: str, _a: Any, exc: BaseException = orig) -> Any:
            raise exc

        async with runtime.record(f"inv_b1_async_val_{idx}") as rec:

            def _boom_rec(*a: Any, s: BaseException = secondary_exc, **kw: Any) -> None:
                raise s

            rec.record_tool_error = _boom_rec  # type: ignore[method-assign]
            client = wrap_mcp_client(_DuckAsyncMcpClient(_async_fail), rec)
            with pytest.raises(ValueError, match=r"^tool failure$") as exc_info:
                await client.call_tool("run_sql", {})
            assert exc_info.value is orig
            assert str(exc_info.value) == "tool failure"

    # --- Sync client: tool raises ValueError, recorder raises RuntimeError or CancelledError ---
    for idx, secondary_exc in enumerate(
        (RuntimeError("recorder"), asyncio.CancelledError("recorder"))
    ):
        orig = ValueError("tool failure")

        def _sync_fail(_n: str, _a: Any, exc: BaseException = orig) -> Any:
            raise exc

        with runtime.record(f"inv_b1_sync_val_{idx}") as rec:

            def _boom_rec_sync(*a: Any, s: BaseException = secondary_exc, **kw: Any) -> None:
                raise s

            rec.record_tool_error = _boom_rec_sync  # type: ignore[method-assign]
            client = wrap_mcp_client(_DuckSyncMcpClient(_sync_fail), rec)
            with pytest.raises(ValueError, match=r"^tool failure$") as exc_info:
                client.call_tool("run_sql", {})
            assert exc_info.value is orig
            assert str(exc_info.value) == "tool failure"

    # --- Async client: tool raises CancelledError, recorder raises RuntimeError ---
    orig_cancel_async = asyncio.CancelledError("tool cancelled")

    async def _async_cancel(_n: str, _a: Any) -> Any:
        raise orig_cancel_async

    async with runtime.record("inv_b1_async_cancel") as rec_ca:

        def _boom_rt_async(*a: Any, **kw: Any) -> None:
            raise RuntimeError("recorder")

        rec_ca.record_tool_error = _boom_rt_async  # type: ignore[method-assign]
        client_ca = wrap_mcp_client(_DuckAsyncMcpClient(_async_cancel), rec_ca)
        with pytest.raises(asyncio.CancelledError) as exc_ca:
            await client_ca.call_tool("run_sql", {})
        assert exc_ca.value is orig_cancel_async

    # --- Sync client: tool raises CancelledError, recorder raises RuntimeError ---
    orig_cancel_sync = asyncio.CancelledError("tool cancelled")

    def _sync_cancel(_n: str, _a: Any) -> Any:
        raise orig_cancel_sync

    with runtime.record("inv_b1_sync_cancel") as rec_cs:

        def _boom_rt_sync(*a: Any, **kw: Any) -> None:
            raise RuntimeError("recorder")

        rec_cs.record_tool_error = _boom_rt_sync  # type: ignore[method-assign]
        client_cs = wrap_mcp_client(_DuckSyncMcpClient(_sync_cancel), rec_cs)
        with pytest.raises(asyncio.CancelledError) as exc_cs:
            client_cs.call_tool("run_sql", {})
        assert exc_cs.value is orig_cancel_sync


# ---------------------------------------------------------------------------
# 5. Real MCP SDK & paired tiergate[mcp] integration tests
# ---------------------------------------------------------------------------


def _walk_exception_chain(exc: BaseException) -> list[BaseException]:
    """Walk __cause__ and __context__ links without looping on cycles."""
    chain: list[BaseException] = []
    queue: list[BaseException] = [exc]
    seen: set[int] = set()
    while queue:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        chain.append(cur)
        if cur.__cause__ is not None:
            queue.append(cur.__cause__)
        if cur.__context__ is not None:
            queue.append(cur.__context__)
    return chain


def _assert_tamper_in_chain_never_fence(exc: BaseException, label: str) -> None:
    chain = _walk_exception_chain(exc)
    assert any(
        isinstance(node, TamperOrUnapprovedError) and node.code == "TAMPER_OR_UNAPPROVED"
        for node in chain
    ), f"{label}: expected TamperOrUnapprovedError in chain {[repr(n) for n in chain]}"
    assert not any(isinstance(node, PathFenceViolationError) for node in chain), (
        f"{label}: unexpected PathFenceViolationError in chain {[repr(n) for n in chain]}"
    )


@pytest.mark.skipif(not has_mcp(), reason="requires optional extra guidevault[mcp]")
async def test_real_mcp_sdk_high_level_and_low_level_servers(tmp_path: Path) -> None:
    import mcp.server as mcp_server_mod
    import mcp.types as mcp_types

    vault = _setup_full_vault(tmp_path)

    # --- High-level server: MCPServer (mcp 2.x) or FastMCP (mcp 1.x) ---
    high_cls = getattr(mcp_server_mod, "MCPServer", None)
    if high_cls is None:
        import importlib

        fastmcp_mod = importlib.import_module("mcp.server.fastmcp")
        high_cls = fastmcp_mod.FastMCP

    high_srv = high_cls("guidevault-test")
    register_guidevault_mcp(high_srv, vault)

    listed_res = await high_srv.list_resources()
    assert sorted(str(r.uri) for r in listed_res) == ["guidevault://cards", "guidevault://world"]

    listed_tpl = await high_srv.list_resource_templates()
    tpl_uris = sorted(
        str(getattr(t, "uriTemplate", getattr(t, "uri_template", ""))) for t in listed_tpl
    )
    assert tpl_uris == ["guidevault://card/{card_id}", "guidevault://world/{fact_id}"]

    listed_prompts = await high_srv.list_prompts()
    assert [p.name for p in listed_prompts] == ["guidevault_guidance"]

    cards_contents = list(await high_srv.read_resource("guidevault://cards"))
    cards_data = json.loads(cards_contents[0].content)
    assert [c["id"] for c in cards_data] == ["card_margin_rule", "card_net_revenue"]

    card_contents = list(await high_srv.read_resource("guidevault://card/card_net_revenue"))
    assert json.loads(card_contents[0].content)["id"] == "card_net_revenue"

    world_contents = list(await high_srv.read_resource("guidevault://world"))
    assert [w["id"] for w in json.loads(world_contents[0].content)] == [
        "fact_orders_schema",
        "fact_regions",
    ]

    fact_contents = list(await high_srv.read_resource("guidevault://world/fact_orders_schema"))
    assert json.loads(fact_contents[0].content)["id"] == "fact_orders_schema"

    prompt_res = await high_srv.get_prompt(
        "guidevault_guidance", {"query": "compute net revenue refunds"}
    )
    prompt_text = _extract_prompt_text(prompt_res)
    assert GUIDANCE_BLOCK_START in prompt_text
    assert "card_net_revenue" in prompt_text

    empty_prompt_res = await high_srv.get_prompt(
        "guidevault_guidance", {"query": "zzzz_unmatched_topic"}
    )
    assert _extract_prompt_text(empty_prompt_res) == ""

    # --- Low-level mcp.server.Server (1.x OR 2.x) ---
    low_srv = mcp_server_mod.Server("guidevault-lowlevel-test")
    register_guidevault_mcp(low_srv, vault)

    if hasattr(low_srv, "get_request_handler"):
        # mcp 2.x ServerRequestContext handler dispatch
        low_srv_any: Any = low_srv
        list_r_entry: Any = low_srv_any.get_request_handler("resources/list")
        list_t_entry: Any = low_srv_any.get_request_handler("resources/templates/list")
        read_r_entry: Any = low_srv_any.get_request_handler("resources/read")
        list_p_entry: Any = low_srv_any.get_request_handler("prompts/list")
        get_p_entry: Any = low_srv_any.get_request_handler("prompts/get")
        assert list_r_entry is not None
        assert list_t_entry is not None
        assert read_r_entry is not None
        assert list_p_entry is not None
        assert get_p_entry is not None

        res_list: Any = await list_r_entry.handler(None, None)
        assert sorted(str(r.uri) for r in res_list.resources) == [
            "guidevault://cards",
            "guidevault://world",
        ]
        tpl_list: Any = await list_t_entry.handler(None, None)
        assert sorted(str(t.uri_template) for t in tpl_list.resource_templates) == [
            "guidevault://card/{card_id}",
            "guidevault://world/{fact_id}",
        ]
        read_cards: Any = await read_r_entry.handler(
            None, mcp_types.ReadResourceRequestParams(uri="guidevault://cards")
        )
        assert [c["id"] for c in json.loads(read_cards.contents[0].text)] == [
            "card_margin_rule",
            "card_net_revenue",
        ]
        with pytest.raises(PathFenceViolationError):
            await read_r_entry.handler(
                None, mcp_types.ReadResourceRequestParams(uri="guidevault://inbox/secret")
            )
        p_list: Any = await list_p_entry.handler(None, None)
        assert [p.name for p in p_list.prompts] == ["guidevault_guidance"]
        p_res: Any = await get_p_entry.handler(
            None,
            mcp_types.GetPromptRequestParams(
                name="guidevault_guidance", arguments={"query": "net revenue refunds"}
            ),
        )
        assert GUIDANCE_BLOCK_START in _extract_prompt_text(p_res)
    else:
        # mcp 1.x request_handlers dispatch
        low_srv_any = low_srv
        types_any: Any = mcp_types
        handlers: Any = low_srv_any.request_handlers
        req_cls_list: Any = types_any.ListResourcesRequest
        req_cls_read: Any = types_any.ReadResourceRequest
        req_cls_prompt: Any = types_any.GetPromptRequest
        res_list = await handlers[req_cls_list](req_cls_list(method="resources/list"))
        assert sorted(str(r.uri) for r in res_list.root.resources) == [
            "guidevault://cards",
            "guidevault://world",
        ]
        read_cards = await handlers[req_cls_read](
            req_cls_read(
                method="resources/read",
                params=mcp_types.ReadResourceRequestParams(uri=cast(Any, "guidevault://cards")),
            )
        )
        assert [c["id"] for c in json.loads(read_cards.root.contents[0].text)] == [
            "card_margin_rule",
            "card_net_revenue",
        ]
        with pytest.raises(PathFenceViolationError):
            await handlers[req_cls_read](
                req_cls_read(
                    method="resources/read",
                    params=mcp_types.ReadResourceRequestParams(
                        uri=cast(Any, "guidevault://inbox/secret")
                    ),
                )
            )
        p_res = await handlers[req_cls_prompt](
            req_cls_prompt(
                method="prompts/get",
                params=mcp_types.GetPromptRequestParams(
                    name="guidevault_guidance", arguments={"query": "net revenue refunds"}
                ),
            )
        )
        assert GUIDANCE_BLOCK_START in _extract_prompt_text(p_res.root)

    # --- N1: Verify TamperOrUnapprovedError across ALL 5 routes on both SDK surfaces ---
    # Check both tampered active card AND missing state/approvals.jsonl with active cards.
    async def _call_low_read(srv_obj: Any, target_uri: str) -> Any:
        if hasattr(srv_obj, "get_request_handler"):
            read_entry: Any = srv_obj.get_request_handler("resources/read")
            return await read_entry.handler(
                None, mcp_types.ReadResourceRequestParams(uri=target_uri)
            )
        t_any: Any = mcp_types
        r_req = t_any.ReadResourceRequest
        return await srv_obj.request_handlers[r_req](
            r_req(
                method="resources/read",
                params=mcp_types.ReadResourceRequestParams(uri=cast(Any, target_uri)),
            )
        )

    async def _call_low_prompt(srv_obj: Any, prompt_args: dict[str, str]) -> Any:
        if hasattr(srv_obj, "get_request_handler"):
            gp_entry: Any = srv_obj.get_request_handler("prompts/get")
            return await gp_entry.handler(
                None,
                mcp_types.GetPromptRequestParams(name="guidevault_guidance", arguments=prompt_args),
            )
        t_any: Any = mcp_types
        gp_req = t_any.GetPromptRequest
        return await srv_obj.request_handlers[gp_req](
            gp_req(
                method="prompts/get",
                params=mcp_types.GetPromptRequestParams(
                    name="guidevault_guidance", arguments=prompt_args
                ),
            )
        )

    for failure_mode in ("missing_approvals_ledger", "tampered_active_card"):
        mode_vault = _setup_full_vault(tmp_path / f"sdk_{failure_mode}")
        if failure_mode == "missing_approvals_ledger":
            (mode_vault / "state" / "approvals.jsonl").unlink()
        else:
            card_md = mode_vault / "guidance" / "net_revenue.md"
            card_md.write_text(
                card_md.read_text(encoding="utf-8") + "\nTampered body line.\n",
                encoding="utf-8",
            )

        h_srv = high_cls(f"gv-high-{failure_mode}")
        register_guidevault_mcp(h_srv, mode_vault)
        l_srv = mcp_server_mod.Server(f"gv-low-{failure_mode}")
        register_guidevault_mcp(l_srv, mode_vault)

        resource_uris = (
            "guidevault://cards",
            "guidevault://card/card_net_revenue",
            "guidevault://world",
            "guidevault://world/fact_orders_schema",
        )
        for uri in resource_uris:
            with pytest.raises(Exception, match="Error") as h_exc:
                await h_srv.read_resource(uri)
            _assert_tamper_in_chain_never_fence(h_exc.value, f"high:{failure_mode}:{uri}")

            with pytest.raises(TamperOrUnapprovedError) as l_exc:
                await _call_low_read(l_srv, uri)
            assert l_exc.value.code == "TAMPER_OR_UNAPPROVED"
            _assert_tamper_in_chain_never_fence(l_exc.value, f"low:{failure_mode}:{uri}")

        # 5th route: guidevault_guidance prompt
        with pytest.raises(Exception, match="Error") as hp_exc:
            await h_srv.get_prompt("guidevault_guidance", {"query": "revenue"})
        _assert_tamper_in_chain_never_fence(hp_exc.value, f"high:{failure_mode}:prompt")

        with pytest.raises(TamperOrUnapprovedError) as lp_exc:
            await _call_low_prompt(l_srv, {"query": "revenue"})
        assert lp_exc.value.code == "TAMPER_OR_UNAPPROVED"
        _assert_tamper_in_chain_never_fence(lp_exc.value, f"low:{failure_mode}:prompt")


@pytest.mark.skipif(
    not (has_mcp() and has_tiergate()),
    reason="requires optional extra guidevault[mcp] and dev companion tiergate",
)
async def test_wrap_mcp_client_outside_tiergate_mcp_gate(tmp_path: Path) -> None:
    import mcp.types as mcp_types
    from pydantic import BaseModel, ConfigDict
    from tiergate.adapters.mcp import TiergateMcpGate
    from tiergate.models import PolicyGateVerdict
    from tiergate.policies import ToolPolicy, ToolRule

    class _SqlArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")
        sql: str

    policy = ToolPolicy(
        rules={
            "run_sql": ToolRule(verdict=PolicyGateVerdict.ALLOW, args_model=_SqlArgs),
            "drop_table": ToolRule(verdict=PolicyGateVerdict.DENY, args_model=_SqlArgs),
        }
    )
    gate = TiergateMcpGate(policy)
    vault = _setup_full_vault(tmp_path)
    runtime = GuidanceRuntime(vault)
    checker = NoTiergateDenyChecker()

    executed: list[tuple[str, Any]] = []

    class _RawMcpClient:
        async def list_tools(self) -> dict[str, Any]:
            return {"tools": [{"name": "run_sql"}, {"name": "drop_table"}]}

        async def call_tool(self, name: str, arguments: Any = None) -> Any:
            executed.append((name, arguments))
            result_cls: Any = mcp_types.CallToolResult
            if arguments and "SYNTAX_ERR" in str(arguments.get("sql", "")):
                return result_cls(
                    content=[mcp_types.TextContent(type="text", text="SQL syntax error")],
                    isError=True,
                )
            return result_cls(
                content=[mcp_types.TextContent(type="text", text='{"rows": [[1]]}')],
                isError=False,
            )

    gated = gate.wrap_client_session(_RawMcpClient())

    # 1. Allowed tool call -> executes + core.no_tiergate_deny PASS
    async with runtime.record("inv_tg_allow") as rec_allow:
        traced = wrap_mcp_client(gated, rec_allow)
        res = await traced.call_tool("run_sql", {"sql": "SELECT 1"})
        assert not bool(getattr(res, "isError", False) or getattr(res, "is_error", False))
    assert len(executed) == 1
    assert checker.evaluate(rec_allow.to_case_record(), {}).verdict is CheckVerdict.PASS

    # 2. Denied tool call -> blocked by TiergateMcpGate (0 executions) + core.no_tiergate_deny FAIL
    async with runtime.record("inv_tg_deny") as rec_deny:
        traced = wrap_mcp_client(gated, rec_deny)
        res_deny = await traced.call_tool("drop_table", {"sql": "DROP TABLE orders"})
        assert bool(getattr(res_deny, "isError", False) or getattr(res_deny, "is_error", False))
    assert len(executed) == 1  # underlying tool was NOT executed
    deny_case = rec_deny.to_case_record()
    assert checker.evaluate(deny_case, {}).verdict is CheckVerdict.FAIL
    assert len(deny_case.audit_events) == 1
    assert deny_case.audit_events[0]["reason_code"] == "policy_denied"
    assert deny_case.audit_events[0]["tool_name"] == "drop_table"

    # 3. Ordinary tool error from allowed tool -> core.no_tiergate_deny PASS (no synthetic denial)
    async with runtime.record("inv_tg_err") as rec_err:
        traced = wrap_mcp_client(gated, rec_err)
        res_err = await traced.call_tool("run_sql", {"sql": "SYNTAX_ERR"})
        assert bool(getattr(res_err, "isError", False) or getattr(res_err, "is_error", False))
    assert len(executed) == 2
    err_case = rec_err.to_case_record()
    assert checker.evaluate(err_case, {}).verdict is CheckVerdict.PASS
    assert err_case.audit_events == ()
