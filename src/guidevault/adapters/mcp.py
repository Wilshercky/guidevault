"""Read-only fail-closed MCP adapter and idempotent client trace wrapper for guidevault."""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import os
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from guidevault.errors import GuidevaultError, PathFenceViolationError
from guidevault.models import (
    GuidanceCard,
    WorldFact,
    normalize_markdown_body,
    validate_safe_identifier,
)
from guidevault.retriever import (
    DEFAULT_CHAR_BUDGET,
    DEFAULT_TOP_K,
    retrieve_guidance,
)
from guidevault.runtime import InvocationRecorder, sanitize_mapping_value
from guidevault.trace import sanitize_trace_text
from guidevault.vault import load_verified_active_cards, load_world_facts

_URI_CARDS = "guidevault://cards"
_URI_CARD_TEMPLATE = "guidevault://card/{card_id}"
_URI_WORLD = "guidevault://world"
_URI_WORLD_TEMPLATE = "guidevault://world/{fact_id}"
_PROMPT_GUIDANCE = "guidevault_guidance"
_MIME_JSON = "application/json"

_SPEC_HASH_FIELDS: tuple[str, ...] = (
    "id",
    "domain",
    "tags",
    "applies_to",
    "priority",
    "body",
)
_DENY_VERDICTS: frozenset[str] = frozenset({"deny", "denied", "block", "blocked"})
_LOWLEVEL_DECORATOR_METHODS: tuple[str, ...] = (
    "list_resources",
    "list_resource_templates",
    "read_resource",
    "list_prompts",
    "get_prompt",
)


@dataclasses.dataclass(frozen=True)
class _FallbackReadResourceContents:
    """Fallback matching mcp.server.lowlevel.helper_types.ReadResourceContents."""

    content: str
    mime_type: str = _MIME_JSON


@dataclasses.dataclass(frozen=True)
class _FallbackResource:
    uri: str
    name: str
    description: str
    mimeType: str = _MIME_JSON


@dataclasses.dataclass(frozen=True)
class _FallbackResourceTemplate:
    uriTemplate: str
    name: str
    description: str
    mimeType: str = _MIME_JSON


@dataclasses.dataclass(frozen=True)
class _FallbackPromptArgument:
    name: str
    description: str
    required: bool = False


@dataclasses.dataclass(frozen=True)
class _FallbackPrompt:
    name: str
    description: str
    arguments: list[_FallbackPromptArgument]


@dataclasses.dataclass(frozen=True)
class _FallbackTextContent:
    type: str = "text"
    text: str = ""


@dataclasses.dataclass(frozen=True)
class _FallbackPromptMessage:
    role: str
    content: _FallbackTextContent


@dataclasses.dataclass(frozen=True)
class _FallbackGetPromptResult:
    description: str
    messages: list[_FallbackPromptMessage]


def _normalize_denylist(extra_denylist: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in extra_denylist:
        term = item.strip()
        if term and term not in seen:
            seen.add(term)
            cleaned.append(term)
    return tuple(cleaned)


def _validate_mcp_identifier(raw_id: Any, field_name: str) -> str:
    """Enforce exact raw-input equality against validate_safe_identifier without echoing input."""
    if not isinstance(raw_id, str):
        raise PathFenceViolationError(f"Path fence violation: {field_name} must be a string.")
    try:
        validated = validate_safe_identifier(raw_id, field_name)
    except ValueError:
        raise PathFenceViolationError(f"Path fence violation: invalid {field_name}.") from None
    if raw_id != validated:
        raise PathFenceViolationError(
            f"Path fence violation: {field_name} must not contain leading or trailing whitespace."
        )
    return validated


def _verify_approvals_fence(vault_root: Path) -> None:
    """Verify state/ and state/approvals.jsonl resolve strictly inside vault_root."""
    try:
        root_resolved = vault_root.resolve()
        state_dir = root_resolved / "state"
        if state_dir.is_symlink():
            raise PathFenceViolationError(
                "Path fence violation: vault state directory symlink is not permitted."
            )
        if state_dir.exists():
            if not state_dir.is_dir():
                raise PathFenceViolationError(
                    "Path fence violation: vault state entry is not a directory."
                )
            state_resolved = state_dir.resolve()
            if not state_resolved.is_relative_to(root_resolved) or state_resolved != state_dir:
                raise PathFenceViolationError(
                    "Path fence violation: vault state directory escapes vault root."
                )
            ledger = state_resolved / "approvals.jsonl"
            if ledger.is_symlink():
                raise PathFenceViolationError(
                    "Path fence violation: approval ledger symlink is not permitted."
                )
            if ledger.exists():
                ledger_resolved = ledger.resolve(strict=False)
                if not ledger_resolved.is_relative_to(state_resolved):
                    raise PathFenceViolationError(
                        "Path fence violation: approval ledger escapes vault state directory."
                    )
    except PathFenceViolationError:
        raise
    except (OSError, RuntimeError):
        raise PathFenceViolationError(
            "Path fence violation: unable to verify vault state directory containment."
        ) from None


def _verify_subtree_fence(vault_root: Path, folder_name: str) -> None:
    """Verify physical containment strictly inside <vault_root>/<folder_name>/."""
    try:
        root_resolved = vault_root.resolve()
        folder = root_resolved / folder_name
        if folder.is_symlink():
            raise PathFenceViolationError(
                "Path fence violation: vault subtree symlink is not permitted."
            )
        if not folder.exists():
            return
        if not folder.is_dir():
            raise PathFenceViolationError("Path fence violation: vault subtree is not a directory.")
        subtree_resolved = folder.resolve()
        if not subtree_resolved.is_relative_to(root_resolved) or subtree_resolved != folder:
            raise PathFenceViolationError(
                "Path fence violation: vault subtree resolves outside permitted directory."
            )

        for dirpath, dirnames, filenames in os.walk(subtree_resolved, followlinks=False):
            base = Path(dirpath)
            for name in (*dirnames, *filenames):
                entry = base / name
                resolved_target = entry.resolve(strict=False)
                if not resolved_target.is_relative_to(subtree_resolved):
                    raise PathFenceViolationError(
                        "Path fence violation: entry escapes permitted vault subtree."
                    )
    except PathFenceViolationError:
        raise
    except (OSError, RuntimeError):
        raise PathFenceViolationError(
            "Path fence violation: unable to verify vault subtree containment."
        ) from None


def _load_fenced_verified_cards(vault_root: Path) -> tuple[GuidanceCard, ...]:
    """Enforce guidance/ + state/ subtree containment and SHA-256 active card verification."""
    _verify_approvals_fence(vault_root)
    _verify_subtree_fence(vault_root, "guidance")
    cards = load_verified_active_cards(vault_root)
    for card in cards:
        _validate_mcp_identifier(card.id, "card_id")
    return cards


def _load_fenced_world_facts(vault_root: Path) -> tuple[WorldFact, ...]:
    """Verify active card approvals FIRST, then load world/ facts under strict subtree fence."""
    _load_fenced_verified_cards(vault_root)
    _verify_subtree_fence(vault_root, "world")
    facts = load_world_facts(vault_root)
    for fact in facts:
        _validate_mcp_identifier(fact.id, "fact_id")
    return facts


def _parse_guidevault_uri(uri: Any) -> tuple[str, str | None]:
    """Parse and strictly validate a guidevault:// resource URI (fail closed, path-free)."""
    raw_uri = uri if isinstance(uri, str) else str(uri)
    if (
        not raw_uri
        or raw_uri != raw_uri.strip()
        or "\x00" in raw_uri
        or "\\" in raw_uri
        or "?" in raw_uri
        or "#" in raw_uri
        or any(ord(ch) < 32 for ch in raw_uri)
    ):
        raise PathFenceViolationError("Path fence violation: invalid guidevault resource URI.")

    parsed = urllib.parse.urlsplit(raw_uri)
    if parsed.scheme != "guidevault":
        raise PathFenceViolationError("Path fence violation: unsupported resource URI scheme.")
    if (
        parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or "@" in parsed.netloc
        or ":" in parsed.netloc
    ):
        raise PathFenceViolationError("Path fence violation: invalid guidevault resource URI.")

    host = parsed.netloc
    path = parsed.path

    if host == "cards":
        if path != "":
            raise PathFenceViolationError(
                "Path fence violation: unexpected path on guidevault://cards URI."
            )
        return ("cards", None)

    if host == "world":
        if path == "":
            return ("world", None)
        if not path.startswith("/"):
            raise PathFenceViolationError("Path fence violation: invalid world resource URI.")
        rest = path[1:]
        if not rest or "/" in rest:
            raise PathFenceViolationError("Path fence violation: invalid world resource path.")
        decoded = urllib.parse.unquote(rest)
        return ("world_fact", _validate_mcp_identifier(decoded, "fact_id"))

    if host == "card":
        if not path.startswith("/"):
            raise PathFenceViolationError("Path fence violation: missing card_id in resource URI.")
        rest = path[1:]
        if not rest or "/" in rest:
            raise PathFenceViolationError("Path fence violation: invalid card resource path.")
        decoded = urllib.parse.unquote(rest)
        return ("card", _validate_mcp_identifier(decoded, "card_id"))

    raise PathFenceViolationError("Path fence violation: unsupported guidevault resource host.")


def _serialize_card_summary(card: GuidanceCard, *, denylist: tuple[str, ...]) -> dict[str, Any]:
    safe_id = _validate_mcp_identifier(card.id, "card_id")
    display_title = sanitize_trace_text(card.title, extra_denylist=denylist)
    applies_to: str | list[str] = (
        list(card.applies_to) if isinstance(card.applies_to, tuple) else card.applies_to
    )
    return {
        "applies_to": applies_to,
        "display_title": display_title,
        "domain": card.domain,
        "id": safe_id,
        "priority": str(card.priority),
        "spec_hash": card.spec_hash,
        "tags": list(card.tags),
        "unverified_display_metadata": {
            "display_title": display_title,
            "spec_hash_covered": False,
        },
        "uri": f"guidevault://card/{safe_id}",
    }


def _serialize_card_detail(card: GuidanceCard, *, denylist: tuple[str, ...]) -> dict[str, Any]:
    payload = _serialize_card_summary(card, denylist=denylist)
    payload["body"] = sanitize_trace_text(
        normalize_markdown_body(card.body),
        extra_denylist=denylist,
    )
    payload["spec_hash_fields"] = list(_SPEC_HASH_FIELDS)
    return payload


def _serialize_world_summary(fact: WorldFact, *, denylist: tuple[str, ...]) -> dict[str, Any]:
    safe_id = _validate_mcp_identifier(fact.id, "fact_id")
    return {
        "domain": fact.domain,
        "id": safe_id,
        "source": (
            sanitize_trace_text(fact.source, extra_denylist=denylist)
            if fact.source is not None
            else None
        ),
        "tags": list(fact.tags),
        "title": sanitize_trace_text(fact.title, extra_denylist=denylist),
        "uri": f"guidevault://world/{safe_id}",
    }


def _serialize_world_detail(fact: WorldFact, *, denylist: tuple[str, ...]) -> dict[str, Any]:
    payload = _serialize_world_summary(fact, denylist=denylist)
    payload["body"] = sanitize_trace_text(
        normalize_markdown_body(fact.body),
        extra_denylist=denylist,
    )
    return payload


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _parse_optional_nonneg_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer, not bool.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer.") from exc
    else:
        raise ValueError(f"{name} must be an integer.")
    if parsed < 0:
        raise ValueError(f"{name} must be >= 0.")
    return parsed


def _load_mcp_types_module() -> Any | None:
    try:
        return importlib.import_module("mcp.types")
    except ImportError:
        return None


def _load_read_resource_contents_cls() -> Any:
    try:
        mod = importlib.import_module("mcp.server.lowlevel.helper_types")
        cls = getattr(mod, "ReadResourceContents", None)
        if cls is not None:
            return cls
    except ImportError:
        pass
    return _FallbackReadResourceContents


def _call_compatible_decorator(
    decorator_factory: Callable[..., Any],
    *args: Any,
    **optional_kwargs: Any,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    try:
        sig = inspect.signature(decorator_factory)
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        filtered = (
            optional_kwargs
            if has_var_kw
            else {k: v for k, v in optional_kwargs.items() if k in sig.parameters}
        )
    except (TypeError, ValueError):
        filtered = optional_kwargs
    return cast(
        Callable[[Callable[..., Any]], Callable[..., Any]],
        decorator_factory(*args, **filtered),
    )


def register_guidevault_mcp(
    server: Any,
    vault_root: Path | str,
    *,
    top_k: int = DEFAULT_TOP_K,
    char_budget: int = DEFAULT_CHAR_BUDGET,
    extra_denylist: Sequence[str] = (),
) -> Any:
    """Register strictly read-only guidevault MCP Resources (4) and Prompt (1) on server.

    Supports high-level FastMCP (mcp 1.x) / MCPServer (mcp 2.x), low-level mcp.server.Server
    (both mcp 1.x decorator and mcp 2.x add_request_handler APIs), and duck-typed equivalents.
    Never registers any write tools. Raises TypeError on unsupported server objects.

    Fail-closed tamper semantics:
    Adapter callbacks and low-level ``mcp.server.Server`` handlers preserve
    ``TamperOrUnapprovedError`` (``TAMPER_OR_UNAPPROVED``) directly on all five routes.
    High-level ``FastMCP`` / ``MCPServer`` SDK wrappers may wrap callback exceptions
    (e.g. ``ResourceError``, ``UnexpectedResourceError``, or ``ValueError``) while keeping
    ``TamperOrUnapprovedError`` in the exception chain (``__cause__`` / ``__context__``).
    """
    if top_k < 0:
        raise ValueError("top_k must be >= 0.")
    if char_budget < 0:
        raise ValueError("char_budget must be >= 0.")

    root = Path(vault_root)
    denylist = _normalize_denylist(extra_denylist)

    def _read_cards() -> str:
        cards = _load_fenced_verified_cards(root)
        entries = [_serialize_card_summary(card, denylist=denylist) for card in cards]
        return _canonical_json(entries)

    def _read_card(card_id: str) -> str:
        safe_id = _validate_mcp_identifier(card_id, "card_id")
        cards = _load_fenced_verified_cards(root)
        for card in cards:
            if card.id == safe_id:
                return _canonical_json(_serialize_card_detail(card, denylist=denylist))
        raise GuidevaultError("Requested active Guidance Card is unavailable.")

    def _read_world() -> str:
        facts = _load_fenced_world_facts(root)
        entries = [_serialize_world_summary(fact, denylist=denylist) for fact in facts]
        return _canonical_json(entries)

    def _read_world_fact(fact_id: str) -> str:
        safe_id = _validate_mcp_identifier(fact_id, "fact_id")
        facts = _load_fenced_world_facts(root)
        for fact in facts:
            if fact.id == safe_id:
                return _canonical_json(_serialize_world_detail(fact, denylist=denylist))
        raise GuidevaultError("Requested World Fact is unavailable.")

    def _render_guidance_prompt(
        query: str,
        target: str | None = None,
        top_k_override: Any = None,
        char_budget_override: Any = None,
    ) -> str:
        if not isinstance(query, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("query must be a string.")
        if (
            target is not None and not isinstance(target, str)  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            raise ValueError("target must be a string or None.")
        eff_top_k = _parse_optional_nonneg_int(top_k_override, "top_k")
        eff_budget = _parse_optional_nonneg_int(char_budget_override, "char_budget")

        cards = _load_fenced_verified_cards(root)
        result = retrieve_guidance(
            cards,
            query=query,
            target=target if target else None,
            top_k=top_k if eff_top_k is None else eff_top_k,
            char_budget=char_budget if eff_budget is None else eff_budget,
        )
        if not result.formatted_block:
            return ""
        return sanitize_trace_text(result.formatted_block, extra_denylist=denylist)

    def _dispatch_uri(uri: Any) -> str:
        route, item_id = _parse_guidevault_uri(uri)
        if route == "cards":
            return _read_cards()
        if route == "card":
            assert item_id is not None  # noqa: S101
            return _read_card(item_id)
        if route == "world":
            return _read_world()
        if route == "world_fact":
            assert item_id is not None  # noqa: S101
            return _read_world_fact(item_id)
        raise PathFenceViolationError("Path fence violation: unsupported guidevault resource URI.")

    # Surface 1: High-level FastMCP (mcp 1.x) / MCPServer (mcp 2.x) / duck-typed equivalent.
    # Callbacks raise TamperOrUnapprovedError directly; SDK wrappers may wrap it while
    # preserving TamperOrUnapprovedError on __cause__ / __context__.
    resource_reg = getattr(server, "resource", None)
    prompt_reg = getattr(server, "prompt", None)
    if callable(resource_reg) and callable(prompt_reg):

        def _guidevault_cards() -> str:
            return _read_cards()

        def _guidevault_card(card_id: str) -> str:
            return _read_card(card_id)

        def _guidevault_world() -> str:
            return _read_world()

        def _guidevault_world_fact(fact_id: str) -> str:
            return _read_world_fact(fact_id)

        def _guidevault_guidance(
            query: str,
            target: str | None = None,
            top_k: int | None = None,
            char_budget: int | None = None,
        ) -> str:
            return _render_guidance_prompt(
                query=query,
                target=target,
                top_k_override=top_k,
                char_budget_override=char_budget,
            )

        _call_compatible_decorator(
            resource_reg,
            _URI_CARDS,
            name="guidevault_cards",
            description="Verified active Guidance Cards metadata (read-only).",
            mime_type=_MIME_JSON,
        )(_guidevault_cards)
        _call_compatible_decorator(
            resource_reg,
            _URI_CARD_TEMPLATE,
            name="guidevault_card",
            description="Single verified active Guidance Card (read-only).",
            mime_type=_MIME_JSON,
        )(_guidevault_card)
        _call_compatible_decorator(
            resource_reg,
            _URI_WORLD,
            name="guidevault_world",
            description="Verified Guidance Vault World Facts metadata (read-only).",
            mime_type=_MIME_JSON,
        )(_guidevault_world)
        _call_compatible_decorator(
            resource_reg,
            _URI_WORLD_TEMPLATE,
            name="guidevault_world_fact",
            description="Single Guidance Vault World Fact (read-only).",
            mime_type=_MIME_JSON,
        )(_guidevault_world_fact)
        _call_compatible_decorator(
            prompt_reg,
            name=_PROMPT_GUIDANCE,
            description=(
                "Retrieve verified active Guidance Cards wrapped in "
                "[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]."
            ),
        )(_guidevault_guidance)
        return server

    # Shared low-level metadata builders (real mcp.types when installed, frozen fallback otherwise)
    def _build_resources() -> list[Any]:
        mt = _load_mcp_types_module()
        res_cls = (
            getattr(mt, "Resource", _FallbackResource) if mt is not None else _FallbackResource
        )
        return [
            res_cls(
                uri=_URI_CARDS,
                name="guidevault_cards",
                description="Verified active Guidance Cards metadata (read-only).",
                mimeType=_MIME_JSON,
            ),
            res_cls(
                uri=_URI_WORLD,
                name="guidevault_world",
                description="Verified Guidance Vault World Facts metadata (read-only).",
                mimeType=_MIME_JSON,
            ),
        ]

    def _build_resource_templates() -> list[Any]:
        mt = _load_mcp_types_module()
        tpl_cls = (
            getattr(mt, "ResourceTemplate", _FallbackResourceTemplate)
            if mt is not None
            else _FallbackResourceTemplate
        )
        return [
            tpl_cls(
                uriTemplate=_URI_CARD_TEMPLATE,
                name="guidevault_card",
                description="Single verified active Guidance Card (read-only).",
                mimeType=_MIME_JSON,
            ),
            tpl_cls(
                uriTemplate=_URI_WORLD_TEMPLATE,
                name="guidevault_world_fact",
                description="Single Guidance Vault World Fact (read-only).",
                mimeType=_MIME_JSON,
            ),
        ]

    def _build_prompts() -> list[Any]:
        mt = _load_mcp_types_module()
        prompt_cls = getattr(mt, "Prompt", _FallbackPrompt) if mt is not None else _FallbackPrompt
        arg_cls = (
            getattr(mt, "PromptArgument", _FallbackPromptArgument)
            if mt is not None
            else _FallbackPromptArgument
        )
        return [
            prompt_cls(
                name=_PROMPT_GUIDANCE,
                description=(
                    "Retrieve verified active Guidance Cards wrapped in "
                    "[GUIDEVAULT_GUIDANCE]...[/GUIDEVAULT_GUIDANCE]."
                ),
                arguments=[
                    arg_cls(
                        name="query",
                        description="User query used for deterministic Guidance Card retrieval.",
                        required=True,
                    ),
                    arg_cls(
                        name="target",
                        description="Optional agent/target pattern matched against applies_to.",
                        required=False,
                    ),
                    arg_cls(
                        name="top_k",
                        description="Optional maximum number of Guidance Cards to include.",
                        required=False,
                    ),
                    arg_cls(
                        name="char_budget",
                        description="Optional maximum character budget for the guidance block.",
                        required=False,
                    ),
                ],
            )
        ]

    def _build_prompt_result(name: str, arguments: Mapping[str, Any] | None) -> Any:
        if name != _PROMPT_GUIDANCE:
            raise GuidevaultError("Requested prompt is unavailable.")
        args_map: Mapping[str, Any] = arguments if arguments is not None else {}
        if "query" not in args_map:
            raise ValueError("Prompt 'guidevault_guidance' requires argument 'query'.")
        rendered = _render_guidance_prompt(
            query=args_map["query"],
            target=args_map.get("target"),
            top_k_override=args_map.get("top_k"),
            char_budget_override=args_map.get("char_budget"),
        )
        mt = _load_mcp_types_module()
        if mt is not None:
            return mt.GetPromptResult(
                description="Verified Guidance Vault guidance block.",
                messages=[
                    mt.PromptMessage(
                        role="user",
                        content=mt.TextContent(type="text", text=rendered),
                    )
                ],
            )
        return _FallbackGetPromptResult(
            description="Verified Guidance Vault guidance block.",
            messages=[
                _FallbackPromptMessage(
                    role="user",
                    content=_FallbackTextContent(type="text", text=rendered),
                )
            ],
        )

    # Surface 2: Low-level mcp 2.x mcp.server.Server (add_request_handler API).
    # Handlers preserve TamperOrUnapprovedError (TAMPER_OR_UNAPPROVED) directly.
    add_req_handler = getattr(server, "add_request_handler", None)
    if callable(add_req_handler):
        mt = _load_mcp_types_module()
        if mt is None:
            raise ImportError(
                "Low-level MCP Server registration requires optional extra 'mcp'. "
                "Install it with: pip install 'guidevault[mcp]'"
            )

        async def _on_list_resources(ctx: Any, params: Any) -> Any:
            del ctx, params
            return mt.ListResourcesResult(resources=_build_resources())

        async def _on_list_resource_templates(ctx: Any, params: Any) -> Any:
            del ctx, params
            return mt.ListResourceTemplatesResult(resourceTemplates=_build_resource_templates())

        async def _on_read_resource(ctx: Any, params: Any) -> Any:
            del ctx
            uri_str = str(getattr(params, "uri", ""))
            payload = _dispatch_uri(uri_str)
            return mt.ReadResourceResult(
                contents=[
                    mt.TextResourceContents(
                        uri=uri_str,
                        mimeType=_MIME_JSON,
                        text=payload,
                    )
                ]
            )

        async def _on_list_prompts(ctx: Any, params: Any) -> Any:
            del ctx, params
            return mt.ListPromptsResult(prompts=_build_prompts())

        async def _on_get_prompt(ctx: Any, params: Any) -> Any:
            del ctx
            name = str(getattr(params, "name", ""))
            arguments = getattr(params, "arguments", None)
            return _build_prompt_result(
                name,
                cast(Mapping[str, Any] | None, arguments),
            )

        add_req_handler("resources/list", mt.PaginatedRequestParams, _on_list_resources)
        add_req_handler(
            "resources/templates/list",
            mt.PaginatedRequestParams,
            _on_list_resource_templates,
        )
        add_req_handler("resources/read", mt.ReadResourceRequestParams, _on_read_resource)
        add_req_handler("prompts/list", mt.PaginatedRequestParams, _on_list_prompts)
        add_req_handler("prompts/get", mt.GetPromptRequestParams, _on_get_prompt)
        return server

    # Surface 3: Low-level mcp 1.x mcp.server.Server & duck-typed low-level servers.
    # Handlers preserve TamperOrUnapprovedError (TAMPER_OR_UNAPPROVED) directly.
    if all(callable(getattr(server, m, None)) for m in _LOWLEVEL_DECORATOR_METHODS):
        read_contents_cls = _load_read_resource_contents_cls()

        @server.list_resources()
        async def _ll_list_resources() -> list[Any]:
            return _build_resources()

        @server.list_resource_templates()
        async def _ll_list_resource_templates() -> list[Any]:
            return _build_resource_templates()

        @server.read_resource()
        async def _ll_read_resource(uri: Any) -> list[Any]:
            payload = _dispatch_uri(uri)
            return [read_contents_cls(content=payload, mime_type=_MIME_JSON)]

        @server.list_prompts()
        async def _ll_list_prompts() -> list[Any]:
            return _build_prompts()

        @server.get_prompt()
        async def _ll_get_prompt(
            name: str,
            arguments: Mapping[str, Any] | None = None,
        ) -> Any:
            return _build_prompt_result(name, arguments)

        return server

    raise TypeError(
        f"Unsupported MCP server object of type {type(server).__name__!r}: "
        "expected FastMCP/MCPServer (resource/prompt) or low-level MCP Server."
    )


# ---------------------------------------------------------------------------
# Client trace wrapper (wrap_mcp_client)
# ---------------------------------------------------------------------------


def _to_plain_json_value(value: Any, *, _depth: int = 0) -> Any:
    """Convert MCP Pydantic/dataclass/mapping objects into plain JSON-compatible structures."""
    if _depth >= 32:
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            dumped = value.model_dump(mode="json")
        except TypeError:
            dumped = value.model_dump()
        return _to_plain_json_value(dumped, _depth=_depth + 1)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_plain_json_value(dataclasses.asdict(value), _depth=_depth + 1)
    if isinstance(value, Mapping):
        typed_map = cast(Mapping[Any, Any], value)
        return {str(k): _to_plain_json_value(v, _depth=_depth + 1) for k, v in typed_map.items()}
    if isinstance(value, (list, tuple)):
        typed_seq = cast(Sequence[Any], value)
        return [_to_plain_json_value(item, _depth=_depth + 1) for item in typed_seq]
    # Lightweight duck-typed content blocks (e.g. simple objects with type/text)
    if hasattr(value, "type") and hasattr(value, "text"):
        return {
            "type": str(getattr(value, "type", "text")),
            "text": str(getattr(value, "text", "")),
        }
    return str(value)


def _extract_policy_denial(candidate: Mapping[Any, Any]) -> dict[str, Any] | None:
    """Return normalized policy-denial metadata ONLY when explicit denial evidence is present."""
    verdict_raw = candidate.get("verdict")
    if not isinstance(verdict_raw, str):
        return None
    verdict_norm = verdict_raw.strip().lower()
    if verdict_norm not in _DENY_VERDICTS:
        return None

    reason_raw = candidate.get("reason_code")
    if not isinstance(reason_raw, str) or not reason_raw.strip():
        return None

    status_raw = candidate.get("status")
    status_blocked = isinstance(status_raw, str) and status_raw.strip().lower() == "blocked"
    allowed_false = candidate.get("allowed") is False
    explicit_blocked_flag = candidate.get("tiergate_blocked") is True
    if not (status_blocked or allowed_false or explicit_blocked_flag):
        return None

    extracted: dict[str, Any] = {
        "status": "blocked",
        "verdict": verdict_raw.strip(),
        "reason_code": reason_raw.strip(),
        "allowed": False,
    }
    tool_name = candidate.get("tool_name")
    if isinstance(tool_name, str) and tool_name.strip():
        extracted["tool_name"] = tool_name.strip()
    detail = candidate.get("detail")
    if detail is not None:
        extracted["detail"] = detail
    return extracted


def _extract_denial_from_result(
    *,
    raw_result: Any,
    plain_structured: Any,
    plain_content: Any,
) -> dict[str, Any] | None:
    """Search structured_content, top-level mapping, and JSON text blocks for policy denials."""
    if isinstance(plain_structured, Mapping):
        denial = _extract_policy_denial(cast(Mapping[Any, Any], plain_structured))
        if denial is not None:
            return denial

    if isinstance(raw_result, Mapping):
        denial = _extract_policy_denial(cast(Mapping[Any, Any], raw_result))
        if denial is not None:
            return denial

    if isinstance(plain_content, list):
        for block in cast(list[Any], plain_content):
            if not isinstance(block, Mapping):
                continue
            typed_block = cast(Mapping[Any, Any], block)
            text = typed_block.get("text")
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not (stripped.startswith("{") and stripped.endswith("}")):
                continue
            try:
                parsed: Any = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, Mapping):
                denial = _extract_policy_denial(cast(Mapping[Any, Any], parsed))
                if denial is not None:
                    return denial

    return None


def _normalize_call_tool_result(
    result: Any,
    *,
    sanitized_tool_name: str,
    combined_denylist: tuple[str, ...],
) -> tuple[Any, bool, dict[str, Any] | None]:
    """Normalize mcp 1.x/2.x/dict CallToolResult and extract sanitized policy-denial evidence."""
    is_mcp_shape = False
    is_error = False
    raw_content: Any = None
    has_content = False
    raw_structured: Any = None
    has_structured = False

    if isinstance(result, Mapping):
        typed_map = cast(Mapping[Any, Any], result)
        is_error = bool(typed_map.get("isError") or typed_map.get("is_error"))
        if "content" in typed_map:
            raw_content = typed_map["content"]
            has_content = True
        if "structured_content" in typed_map:
            raw_structured = typed_map["structured_content"]
            has_structured = True
        elif "structuredContent" in typed_map:
            raw_structured = typed_map["structuredContent"]
            has_structured = True
        is_mcp_shape = (
            has_content or has_structured or "isError" in typed_map or "is_error" in typed_map
        )
    else:
        has_is_error_attr = hasattr(result, "isError") or hasattr(result, "is_error")
        has_content_attr = hasattr(result, "content")
        has_sc_attr = hasattr(result, "structured_content") or hasattr(result, "structuredContent")
        is_mcp_shape = has_is_error_attr or has_content_attr or has_sc_attr
        if has_is_error_attr:
            is_error = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
        if has_content_attr:
            raw_content = getattr(result, "content", None)
            has_content = raw_content is not None
        if has_sc_attr:
            sc_v2 = getattr(result, "structured_content", None)
            sc_v1 = getattr(result, "structuredContent", None)
            raw_structured = sc_v2 if sc_v2 is not None else sc_v1
            has_structured = raw_structured is not None

    plain_content = _to_plain_json_value(raw_content) if has_content else None
    plain_structured = _to_plain_json_value(raw_structured) if has_structured else None

    denial = _extract_denial_from_result(
        raw_result=result,
        plain_structured=plain_structured,
        plain_content=plain_content,
    )

    sanitized_denial: dict[str, Any] | None = None
    if denial is not None:
        raw_denial_tool = denial.get("tool_name")
        denial_tool_name = (
            sanitize_trace_text(str(raw_denial_tool), extra_denylist=combined_denylist)
            if raw_denial_tool is not None
            else sanitized_tool_name
        )
        sanitized_denial = {
            "allowed": False,
            "reason_code": sanitize_trace_text(
                str(denial["reason_code"]), extra_denylist=combined_denylist
            ),
            "status": "blocked",
            "tool_name": denial_tool_name,
            "verdict": sanitize_trace_text(
                str(denial["verdict"]), extra_denylist=combined_denylist
            ),
        }
        if "detail" in denial:
            sanitized_denial["detail"] = sanitize_mapping_value(
                denial["detail"], extra_denylist=combined_denylist
            )

    if is_mcp_shape:
        payload: dict[str, Any] = {"is_error": is_error}
        if has_content:
            payload["content"] = sanitize_mapping_value(
                plain_content, extra_denylist=combined_denylist
            )
        if has_structured:
            payload["structured_content"] = sanitize_mapping_value(
                plain_structured, extra_denylist=combined_denylist
            )
        if isinstance(result, Mapping):
            typed_map = cast(Mapping[Any, Any], result)
            _mcp_keys = {
                "content",
                "structuredContent",
                "structured_content",
                "isError",
                "is_error",
            }
            extras = {
                str(k): _to_plain_json_value(v) for k, v in typed_map.items() if k not in _mcp_keys
            }
            if extras:
                sanitized_extras = cast(
                    dict[str, Any],
                    sanitize_mapping_value(extras, extra_denylist=combined_denylist),
                )
                for k, v in sanitized_extras.items():
                    payload.setdefault(k, v)
        if sanitized_denial is not None:
            payload["status"] = "blocked"
            payload["verdict"] = sanitized_denial["verdict"]
            payload["reason_code"] = sanitized_denial["reason_code"]
            payload["tool_name"] = sanitized_denial["tool_name"]
        return payload, is_error, sanitized_denial

    plain_generic: Any = _to_plain_json_value(result)
    sanitized_generic: Any = sanitize_mapping_value(plain_generic, extra_denylist=combined_denylist)
    if sanitized_denial is not None and isinstance(sanitized_generic, dict):
        typed_generic = cast(dict[str, Any], sanitized_generic)
        typed_generic["status"] = "blocked"
        typed_generic["verdict"] = sanitized_denial["verdict"]
        typed_generic["reason_code"] = sanitized_denial["reason_code"]
        typed_generic["tool_name"] = sanitized_denial["tool_name"]
        return typed_generic, is_error, sanitized_denial
    return sanitized_generic, is_error, sanitized_denial


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    if callable(fn) and not inspect.isclass(fn) and not inspect.isroutine(fn):
        return inspect.iscoroutinefunction(type(fn).__call__)
    return False


class _TracedMcpClient:
    """Idempotent client proxy recording sanitized call_tool traces into InvocationRecorder."""

    def __init__(
        self,
        client: Any,
        recorder: InvocationRecorder,
        combined_denylist: tuple[str, ...],
    ) -> None:
        self._client = client
        self._recorder = recorder
        self._combined_denylist = combined_denylist

    @property
    def recorder(self) -> InvocationRecorder:
        return self._recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def __enter__(self) -> _TracedMcpClient:
        self._client.__enter__()
        return self

    def __exit__(self, *exc_info: object) -> Any:
        return self._client.__exit__(*exc_info)

    async def __aenter__(self) -> _TracedMcpClient:
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc_info: object) -> Any:
        return await self._client.__aexit__(*exc_info)

    def _safe_record_error(self, sanitized_name: str, exc: BaseException) -> None:
        """Best-effort error recording invoked ONLY while handling an already-raised tool error.

        Catches BaseException (including asyncio.CancelledError) so secondary recording or
        sanitization failures can never replace or mask the in-flight original tool failure.
        """
        try:
            try:
                raw_msg = str(exc)
            except BaseException:
                raw_msg = f"{type(exc).__name__}: <unprintable exception>"
            sanitized_msg = sanitize_trace_text(raw_msg, extra_denylist=self._combined_denylist)
            sanitized_type_name = sanitize_trace_text(
                type(exc).__name__, extra_denylist=self._combined_denylist
            )
            proxy_cls = type(sanitized_type_name, (Exception,), {})
            self._recorder.record_tool_error(sanitized_name, proxy_cls(sanitized_msg))
        except BaseException:
            # Intentional non-masking guarantee: never replace the in-flight tool exception.
            return

    def _record_result(self, sanitized_name: str, result: Any) -> None:
        normalized_response, is_error, sanitized_denial = _normalize_call_tool_result(
            result,
            sanitized_tool_name=sanitized_name,
            combined_denylist=self._combined_denylist,
        )
        self._recorder.record_tool_result(
            sanitized_name,
            normalized_response,
            is_error=is_error,
        )
        if sanitized_denial is not None:
            audit_event: dict[str, Any] = {
                "invocation_id": self._recorder.invocation_id,
                **sanitized_denial,
            }
            self._recorder.record_audit_event(audit_event)

    def _prepare_and_record_call(
        self, name: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> str:
        sanitized_name = sanitize_trace_text(str(name), extra_denylist=self._combined_denylist)
        raw_arguments: Any = args[0] if args else kwargs.get("arguments")
        if raw_arguments is None:
            sanitized_args: dict[str, Any] = {}
        elif isinstance(raw_arguments, Mapping):
            sanitized_args = cast(
                dict[str, Any],
                sanitize_mapping_value(
                    _to_plain_json_value(raw_arguments),
                    extra_denylist=self._combined_denylist,
                ),
            )
        else:
            sanitized_args = {
                "value": sanitize_mapping_value(
                    _to_plain_json_value(raw_arguments),
                    extra_denylist=self._combined_denylist,
                )
            }
        self._recorder.record_tool_call(sanitized_name, sanitized_args)
        return sanitized_name

    def call_tool(self, name: Any, *args: Any, **kwargs: Any) -> Any:
        """Forward sync (or awaitable-returning) call_tool while recording sanitized traces."""
        sanitized_name = self._prepare_and_record_call(name, args, kwargs)

        try:
            raw = self._client.call_tool(name, *args, **kwargs)
        except BaseException as exc:
            self._safe_record_error(sanitized_name, exc)
            raise

        if inspect.isawaitable(raw):

            async def _await_and_record() -> Any:
                try:
                    result = await raw
                except BaseException as exc:
                    self._safe_record_error(sanitized_name, exc)
                    raise
                self._record_result(sanitized_name, result)
                return result

            return _await_and_record()

        self._record_result(sanitized_name, raw)
        return raw


class _AsyncTracedMcpClient(_TracedMcpClient):
    """Async variant preserving inspect.iscoroutinefunction(client.call_tool) == True."""

    async def call_tool(self, name: Any, *args: Any, **kwargs: Any) -> Any:
        """Forward async call_tool while recording sanitized traces without mutation."""
        sanitized_name = self._prepare_and_record_call(name, args, kwargs)

        try:
            raw = self._client.call_tool(name, *args, **kwargs)
            result = await raw if inspect.isawaitable(raw) else raw
        except BaseException as exc:
            self._safe_record_error(sanitized_name, exc)
            raise

        self._record_result(sanitized_name, result)
        return result


def wrap_mcp_client(
    client: Any,
    recorder: InvocationRecorder,
    *,
    extra_denylist: Sequence[str] = (),
) -> Any:
    """Wrap an MCP ClientSession or duck-typed client with idempotent sanitized trace capture.

    Re-wrapping with the same InvocationRecorder returns the existing wrapper without stacking.
    Re-wrapping with a different InvocationRecorder raises ValueError.
    """
    if not isinstance(recorder, InvocationRecorder):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"recorder must be an InvocationRecorder, got {type(recorder).__name__!r}.")

    if isinstance(client, _TracedMcpClient):
        if client.recorder is recorder:
            return client
        raise ValueError("MCP client is already wrapped with a different InvocationRecorder.")

    call_tool_fn = getattr(client, "call_tool", None)
    if not callable(call_tool_fn):
        raise TypeError(
            f"Unsupported MCP client object of type {type(client).__name__!r}: "
            "expected callable 'call_tool'."
        )

    combined_denylist = _normalize_denylist((*recorder.runtime.extra_denylist, *extra_denylist))
    if _is_async_callable(call_tool_fn):
        return _AsyncTracedMcpClient(client, recorder, combined_denylist)
    return _TracedMcpClient(client, recorder, combined_denylist)


__all__ = [
    "register_guidevault_mcp",
    "wrap_mcp_client",
]
