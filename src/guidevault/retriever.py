"""Deterministic lexical + BM25-lite Guidance Card retriever (zero vector DB)."""

from __future__ import annotations

import fnmatch
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from guidevault.models import (
    GuidanceCard,
    GuidanceCardStatus,
    GuidancePriority,
    normalize_markdown_body,
)
from guidevault.vault import load_verified_active_cards

GUIDANCE_BLOCK_START = "[GUIDEVAULT_GUIDANCE]"
GUIDANCE_BLOCK_END = "[/GUIDEVAULT_GUIDANCE]"
DEFAULT_TOP_K = 5
DEFAULT_CHAR_BUDGET = 4000

_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)


class RetrievedCard(BaseModel):
    """Single matched Guidance Card paired with its deterministic retrieval score."""

    model_config = _STRICT_CONFIG

    card: GuidanceCard
    score: float


class RetrievalResult(BaseModel):
    """Deterministic retrieval output formatted for ADK instruction injection."""

    model_config = _STRICT_CONFIG

    matches: tuple[RetrievedCard, ...]
    formatted_block: str
    total_chars: int
    truncated: bool


def _tokenize(text: str) -> list[str]:
    raw_tokens = _TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    return filtered if filtered else raw_tokens


def _matches_applies_to(applies_to: str | tuple[str, ...], target: str | None) -> bool:
    if target is None:
        return True
    patterns = (applies_to,) if isinstance(applies_to, str) else applies_to
    return any(pat == "*" or fnmatch.fnmatchcase(target, pat) for pat in patterns)


def _priority_rank(priority: GuidancePriority) -> int:
    return 0 if priority is GuidancePriority.POLICY else 1


def _format_card_entry(card: GuidanceCard) -> str:
    body = normalize_markdown_body(card.body)
    return f"- [{card.priority}] {card.id} ({card.title}): {body}"


def retrieve_guidance(
    cards: Sequence[GuidanceCard],
    *,
    query: str,
    target: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    char_budget: int = DEFAULT_CHAR_BUDGET,
) -> RetrievalResult:
    """Deterministically rank and budget verified active Guidance Cards (lexical + BM25-lite)."""
    if top_k < 0:
        raise ValueError("top_k must be >= 0.")
    if char_budget < 0:
        raise ValueError("char_budget must be >= 0.")

    eligible = [
        card
        for card in cards
        if card.status is GuidanceCardStatus.ACTIVE and _matches_applies_to(card.applies_to, target)
    ]
    query_tokens = _tokenize(query)
    if not eligible or not query_tokens or top_k == 0:
        return RetrievalResult(matches=(), formatted_block="", total_chars=0, truncated=False)

    unique_query_tokens = tuple(dict.fromkeys(query_tokens))
    query_lower = query.lower()

    # Build tokenized corpus over eligible active cards for BM25-lite
    doc_counters: list[Counter[str]] = []
    doc_lengths: list[int] = []
    df_counts: Counter[str] = Counter()

    for card in eligible:
        doc_text = " ".join(
            [card.title, card.domain, *card.tags, normalize_markdown_body(card.body)]
        )
        tokens = _tokenize(doc_text)
        counts = Counter(tokens)
        doc_counters.append(counts)
        doc_lengths.append(len(tokens))
        for token in counts:
            df_counts[token] += 1

    num_docs = len(eligible)
    avg_dl = sum(doc_lengths) / num_docs if num_docs > 0 else 1.0
    if avg_dl <= 0.0:
        avg_dl = 1.0

    k1 = 1.2
    b = 0.75

    scored: list[RetrievedCard] = []
    query_token_set = set(unique_query_tokens)
    for card, counts, dl in zip(eligible, doc_counters, doc_lengths, strict=True):
        bm25 = 0.0
        for token in unique_query_tokens:
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            df = df_counts[token]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            bm25 += idf * ((tf * (k1 + 1.0)) / denom)

        lexical_boost = 0.0
        for tag in card.tags:
            tag_lower = tag.lower()
            tag_tokens = set(_tokenize(tag_lower))
            if tag_lower in query_lower or (tag_tokens and tag_tokens.issubset(query_token_set)):
                lexical_boost += 2.0
            elif tag_tokens & query_token_set:
                lexical_boost += 1.0

        domain_tokens = set(_tokenize(card.domain))
        if domain_tokens & query_token_set:
            lexical_boost += 1.0

        title_tokens = set(_tokenize(card.title))
        lexical_boost += 0.5 * len(title_tokens & query_token_set)

        total_score = round(bm25 + lexical_boost, 6)
        if total_score > 0.0:
            scored.append(RetrievedCard(card=card, score=total_score))

    if not scored:
        return RetrievalResult(matches=(), formatted_block="", total_chars=0, truncated=False)

    # Deterministic sort: policy outranks runbook, higher score first, card_id ascending on ties.
    scored.sort(key=lambda item: (_priority_rank(item.card.priority), -item.score, item.card.id))

    selected: list[RetrievedCard] = []
    entries: list[str] = []
    truncated = False
    wrapper_overhead = len(GUIDANCE_BLOCK_START) + len(GUIDANCE_BLOCK_END) + 2  # two newlines

    for idx, item in enumerate(scored):
        if len(selected) >= top_k:
            truncated = True
            break
        entry = _format_card_entry(item.card)
        candidate_entries = [*entries, entry]
        candidate_len = wrapper_overhead + len("\n".join(candidate_entries))
        if candidate_len <= char_budget:
            selected.append(item)
            entries.append(entry)
        else:
            truncated = True
            if idx == len(scored) - 1:
                break

    if not selected:
        return RetrievalResult(matches=(), formatted_block="", total_chars=0, truncated=truncated)

    formatted = f"{GUIDANCE_BLOCK_START}\n" + "\n".join(entries) + f"\n{GUIDANCE_BLOCK_END}"
    return RetrievalResult(
        matches=tuple(selected),
        formatted_block=formatted,
        total_chars=len(formatted),
        truncated=truncated,
    )


def retrieve_from_vault(
    vault_root: Path | str,
    *,
    query: str,
    target: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    char_budget: int = DEFAULT_CHAR_BUDGET,
) -> RetrievalResult:
    """Verify active Guidance Cards (fail-closed) and run deterministic retrieval."""
    verified_active = load_verified_active_cards(vault_root)
    return retrieve_guidance(
        verified_active,
        query=query,
        target=target,
        top_k=top_k,
        char_budget=char_budget,
    )


__all__ = [
    "DEFAULT_CHAR_BUDGET",
    "DEFAULT_TOP_K",
    "GUIDANCE_BLOCK_END",
    "GUIDANCE_BLOCK_START",
    "RetrievalResult",
    "RetrievedCard",
    "retrieve_from_vault",
    "retrieve_guidance",
]
