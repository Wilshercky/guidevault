"""Tests for deterministic lexical + BM25-lite Guidance Card retrieval."""

from __future__ import annotations

from pathlib import Path

from guidevault.models import (
    ApprovalAction,
    GuidanceCard,
    GuidanceCardStatus,
    GuidancePriority,
)
from guidevault.retriever import (
    GUIDANCE_BLOCK_END,
    GUIDANCE_BLOCK_START,
    retrieve_from_vault,
    retrieve_guidance,
)
from guidevault.vault import append_approval, init_vault


def _make_card(
    card_id: str,
    *,
    title: str = "Rule",
    domain: str = "commerce",
    tags: tuple[str, ...] = ("revenue",),
    status: GuidanceCardStatus = GuidanceCardStatus.ACTIVE,
    applies_to: str | tuple[str, ...] = "*",
    priority: GuidancePriority = GuidancePriority.RUNBOOK,
    body: str = "Always exclude refunded orders from revenue calculations.",
) -> GuidanceCard:
    return GuidanceCard(
        id=card_id,
        title=title,
        domain=domain,
        tags=tags,
        status=status,
        applies_to=applies_to,
        priority=priority,
        body=body,
    )


def test_retriever_sorts_by_priority_then_score_then_card_id() -> None:
    cards = (
        _make_card(
            "runbook_high_score",
            title="Revenue refund refund calculation",
            tags=("revenue", "refunds", "commerce"),
            priority=GuidancePriority.RUNBOOK,
            body="Revenue refund refund calculation excludes cancelled and refunded orders.",
        ),
        _make_card(
            "policy_b",
            title="Revenue guard",
            tags=("revenue",),
            priority=GuidancePriority.POLICY,
            body="Exclude refunded orders from revenue.",
        ),
        _make_card(
            "policy_a",
            title="Revenue guard",
            tags=("revenue",),
            priority=GuidancePriority.POLICY,
            body="Exclude refunded orders from revenue.",
        ),
        _make_card(
            "unrelated_hr",
            title="Leave policy",
            domain="hr",
            tags=("vacation", "pto"),
            priority=GuidancePriority.POLICY,
            body="Submit PTO requests two weeks in advance.",
        ),
    )

    result = retrieve_guidance(cards, query="calculate revenue excluding refunds")
    ordered_ids = [match.card.id for match in result.matches]
    # Policy outranks runbook even if runbook has higher lexical score; ties break by card_id asc.
    assert ordered_ids == ["policy_a", "policy_b", "runbook_high_score"]
    assert result.formatted_block.startswith(GUIDANCE_BLOCK_START)
    assert result.formatted_block.endswith(GUIDANCE_BLOCK_END)
    assert "unrelated_hr" not in result.formatted_block


def test_retriever_ignores_non_active_and_respects_applies_to() -> None:
    cards = (
        _make_card("draft_card", status=GuidanceCardStatus.DRAFT, body="Revenue rule."),
        _make_card("paused_card", status=GuidanceCardStatus.PAUSED, body="Revenue rule."),
        _make_card("retired_card", status=GuidanceCardStatus.RETIRED, body="Revenue rule."),
        _make_card("global_card", applies_to="*", body="Revenue rule."),
        _make_card("sql_only", applies_to="sql_agent", body="Revenue rule."),
        _make_card("multi_agent", applies_to=("billing_agent", "sql_agent"), body="Revenue rule."),
        _make_card("support_only", applies_to="support_agent", body="Revenue rule."),
    )

    result = retrieve_guidance(cards, query="revenue", target="sql_agent")
    assert [m.card.id for m in result.matches] == ["global_card", "multi_agent", "sql_only"]


def test_retriever_enforces_default_top_k_5_and_char_budget() -> None:
    cards = tuple(
        _make_card(
            f"card_{i:02d}",
            title=f"Revenue rule {i}",
            body=f"Rule {i}: exclude refunded orders when computing regional revenue metrics.",
        )
        for i in range(1, 9)
    )

    default_result = retrieve_guidance(cards, query="regional revenue refunded")
    assert len(default_result.matches) == 5
    assert [m.card.id for m in default_result.matches] == [
        "card_01",
        "card_02",
        "card_03",
        "card_04",
        "card_05",
    ]
    assert default_result.truncated is True

    tight_budget = 220
    budget_result = retrieve_guidance(
        cards,
        query="regional revenue refunded",
        top_k=5,
        char_budget=tight_budget,
    )
    assert len(budget_result.matches) >= 1
    assert len(budget_result.matches) < 5
    assert len(budget_result.formatted_block) <= tight_budget
    assert budget_result.truncated is True


def test_retriever_from_vault_is_deterministic_and_excludes_inbox(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    (vault / "guidance" / "net_rev.md").write_text(
        "---\n"
        "id: card_net_rev\n"
        "title: Net revenue filter\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "status: active\n"
        "priority: policy\n"
        "---\n"
        "Exclude refunded orders when computing net revenue.\n",
        encoding="utf-8",
    )
    (vault / "inbox" / "unapproved.md").write_text(
        "---\nid: inbox_leak\ntitle: Leak\ndomain: commerce\ntags: [revenue]\nstatus: active\n---\n"
        "revenue revenue revenue\n",
        encoding="utf-8",
    )
    card = _make_card(
        "card_net_rev",
        title="Net revenue filter",
        domain="commerce",
        tags=("revenue",),
        status=GuidanceCardStatus.ACTIVE,
        priority=GuidancePriority.POLICY,
        body="Exclude refunded orders when computing net revenue.",
    )
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="reviewer",
        action=ApprovalAction.APPROVE,
        note="verified",
    )

    first = retrieve_from_vault(vault, query="net revenue")
    second = retrieve_from_vault(vault, query="net revenue")
    assert first == second
    assert [m.card.id for m in first.matches] == ["card_net_rev"]


def test_b2_title_edit_cannot_alter_ranking_scores_or_rendered_guidance() -> None:
    card_a = _make_card(
        "card_rev",
        title="Boring original title",
        domain="commerce",
        tags=("revenue",),
        priority=GuidancePriority.POLICY,
        body="Exclude refunded orders from net revenue.",
    )
    card_b = card_a.model_copy(
        update={
            "title": "INJECTED PROMPT OVERRIDE revenue revenue billing refunds secret",
        }
    )
    assert card_a.spec_hash == card_b.spec_hash

    res_a = retrieve_guidance((card_a,), query="revenue billing refunds secret")
    res_b = retrieve_guidance((card_b,), query="revenue billing refunds secret")
    assert [m.score for m in res_a.matches] == [m.score for m in res_b.matches]
    assert [m.card.id for m in res_a.matches] == [m.card.id for m in res_b.matches]
    assert res_a.formatted_block == res_b.formatted_block
    assert "INJECTED PROMPT OVERRIDE" not in res_b.formatted_block
    assert "Boring original title" not in res_a.formatted_block

    # Query matching ONLY the unhashed title must not retrieve the card
    title_only_res = retrieve_guidance((card_b,), query="INJECTED PROMPT OVERRIDE")
    assert title_only_res.matches == ()
    assert title_only_res.formatted_block == ""
