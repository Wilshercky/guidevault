"""Tests for M2 strict Review Note frontmatter, 5-section parser, and template seeder."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from guidevault.errors import GuidevaultError
from guidevault.models import GuidanceCardStatus, GuidancePriority, ReviewNoteFrontmatter
from guidevault.review_note import (
    REVIEW_NOTE_HEADINGS,
    load_review_note_file,
    load_review_notes,
    parse_review_note,
    seed_review_note_markdown,
    validate_minimum_checks,
    validate_promotion_readiness,
)
from guidevault.vault import init_vault


def _valid_review_note_md(
    *,
    extra_frontmatter: str = "",
    sec1: str = "Observed defect when aggregating net revenue for a regional query.\n",
    sec2: str = "Always exclude refunded and cancelled orders when computing net revenue.\n",
    sec3: str = (
        "```yaml\n"
        "- id: inv_exclude_refunds\n"
        "  kind: core.must_not_contain\n"
        "  params:\n"
        "    column: status\n"
        "    excluded_values:\n"
        "      - refunded\n"
        "      - cancelled\n"
        "```\n"
    ),
    sec4: str = "<!-- Optional Dynamic Oracle -->\n",
    sec5: str = "- Reviewer: `@sme_reviewer`\n- [x] Verified parametric rule\n",
    trace_html: str | None = "state/traces/inv_001.html",
    status: str = "draft",
) -> str:
    trace_html_line = f"trace_html: {trace_html}\n" if trace_html is not None else ""
    return (
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_001\n"
        "target_card_id: card_net_revenue\n"
        "title: Exclude refunded orders from net revenue\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        "  - refunds\n"
        f"status: {status}\n"
        'prompt_template: "Compute net revenue for {{region}} over {{window}}."\n'
        f"{trace_html_line}"
        f"{extra_frontmatter}"
        "---\n"
        "\n"
        "## 1. What went wrong\n"
        f"{sec1}\n"
        "## 2. General rule\n"
        f"{sec2}\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n"
        f"{sec3}\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n"
        f"{sec4}\n"
        "## 5. Human sign-off\n"
        f"{sec5}"
    )


def test_review_note_frontmatter_strict_defaults_and_extra_forbid() -> None:
    fm = ReviewNoteFrontmatter.model_validate(
        {
            "note_type": "review_note",
            "trace_id": "inv_001",
            "target_card_id": "card_net_revenue",
            "title": "Exclude refunded orders",
            "domain": "commerce",
            "tags": ["revenue", "refunds"],
            "status": "draft",
            "prompt_template": "Compute net revenue for {{region}}.",
        }
    )
    assert fm.note_type == "review_note"
    assert fm.applies_to == "*"
    assert fm.priority is GuidancePriority.RUNBOOK
    assert fm.status is GuidanceCardStatus.DRAFT
    assert fm.source_retro is None
    assert fm.trace_html is None
    assert fm.sweep_profile is None

    # Frozen
    with pytest.raises(ValidationError):
        fm.title = "Mutated"  # type: ignore[misc]

    # extra="forbid"
    with pytest.raises(ValidationError):
        ReviewNoteFrontmatter.model_validate(
            {
                "note_type": "review_note",
                "trace_id": "inv_001",
                "target_card_id": "card_net_revenue",
                "title": "Exclude refunded orders",
                "domain": "commerce",
                "tags": ["revenue"],
                "status": "draft",
                "prompt_template": "Compute net revenue.",
                "unexpected_key": True,
            }
        )

    # Wrong note_type
    with pytest.raises(ValidationError):
        ReviewNoteFrontmatter.model_validate(
            {
                "note_type": "guidance_card",
                "trace_id": "inv_001",
                "target_card_id": "card_net_revenue",
                "title": "Wrong type",
                "domain": "commerce",
                "tags": ["revenue"],
                "status": "draft",
                "prompt_template": "Compute net revenue.",
            }
        )


@pytest.mark.parametrize(
    "bad_trace_html",
    [
        "../outside.html",
        "/etc/passwd",
        "state/traces/../approvals.jsonl",
        "state/traces/sub/nested.html",
        "state/traces/inv_001.md",
        "guidance/inv_001.html",
        r"state\traces\inv_001.html",
    ],
)
def test_review_note_frontmatter_rejects_unsafe_trace_html(bad_trace_html: str) -> None:
    with pytest.raises(ValidationError):
        ReviewNoteFrontmatter.model_validate(
            {
                "note_type": "review_note",
                "trace_id": "inv_001",
                "target_card_id": "card_net_revenue",
                "title": "Bad trace_html",
                "domain": "commerce",
                "tags": ["revenue"],
                "status": "draft",
                "prompt_template": "Compute net revenue.",
                "trace_html": bad_trace_html,
            }
        )


def test_parse_valid_five_section_review_note_and_ignore_fenced_headings() -> None:
    md = _valid_review_note_md(
        sec2=(
            "Always exclude refunded orders.\n\n"
            "```markdown\n"
            "## 2. General rule\n"
            "## Fake heading inside code fence\n"
            "```\n"
        ),
    )
    note = parse_review_note(md, source_label="inbox/rev_001.md")
    assert note.frontmatter.target_card_id == "card_net_revenue"
    assert note.frontmatter.trace_html == "state/traces/inv_001.html"
    assert len(REVIEW_NOTE_HEADINGS) == 5
    assert "Observed defect" in note.sections.what_went_wrong.content
    assert "Always exclude refunded orders." in note.sections.general_rule.content
    assert "inv_exclude_refunds" in note.sections.property_invariants.content
    assert note.has_minimum_checks is True
    validate_minimum_checks(note)


def test_parse_review_note_rejects_missing_section() -> None:
    md = _valid_review_note_md().replace(
        "## 4. Optional reference formula (Dynamic Oracle)\n<!-- Optional Dynamic Oracle -->\n\n",
        "",
    )
    with pytest.raises(GuidevaultError, match="Missing"):
        parse_review_note(md, source_label="inbox/missing.md")


def test_parse_review_note_rejects_duplicate_section() -> None:
    md = _valid_review_note_md() + "\n## 2. General rule\nDuplicate content.\n"
    with pytest.raises(GuidevaultError, match="Duplicate"):
        parse_review_note(md, source_label="inbox/dup.md")


def test_parse_review_note_rejects_out_of_order_sections() -> None:
    md = (
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_001\n"
        "target_card_id: card_order\n"
        "title: Out of order\n"
        "domain: commerce\n"
        "tags: [revenue]\n"
        "status: draft\n"
        'prompt_template: "Compute revenue for {{region}}."\n'
        "---\n"
        "## 1. What went wrong\nFailure.\n"
        "## 3. Must-always-be-true checks (Property Invariants)\n- Check.\n"
        "## 2. General rule\nRule.\n"
        "## 4. Optional reference formula (Dynamic Oracle)\n\n"
        "## 5. Human sign-off\n- Reviewer: `@sme`\n"
    )
    with pytest.raises(GuidevaultError, match="order"):
        parse_review_note(md, source_label="inbox/out_of_order.md")


def test_parse_review_note_rejects_unexpected_h2_heading() -> None:
    md = _valid_review_note_md(sec2="Always exclude refunds.\n\n## Extra stray heading\nOops.\n")
    with pytest.raises(GuidevaultError, match="Unexpected"):
        parse_review_note(md, source_label="inbox/extra_h2.md")


def test_minimum_check_rule_requires_property_invariant_or_dynamic_oracle() -> None:
    # Neither Section 3 nor Section 4 has substantive checks (only comments/placeholders)
    empty_checks_md = _valid_review_note_md(
        sec3="<!-- Add at least one Property Invariant -->\n```yaml\n# placeholder\n```\n",
        sec4="<!-- Optional -->\nN/A\n",
    )
    note_empty = parse_review_note(empty_checks_md, source_label="inbox/empty_checks.md")
    assert note_empty.has_minimum_checks is False
    with pytest.raises(GuidevaultError, match=r"Property Invariant|Dynamic Oracle"):
        validate_promotion_readiness(note_empty)

    # Section 3 empty, Section 4 has Dynamic Oracle -> passes minimum check rule
    oracle_only_md = _valid_review_note_md(
        trace_html=None,
        sec3="<!-- None yet -->\n",
        sec4=(
            "```yaml\n"
            "kind: core.reference_formula\n"
            "params:\n"
            "  formula: \"sum(net_amount) where status != 'refunded'\"\n"
            "```\n"
        ),
    )
    note_oracle = parse_review_note(oracle_only_md, source_label="inbox/oracle_only.md")
    assert note_oracle.has_minimum_checks is True
    validate_promotion_readiness(note_oracle)

    # Section 2 empty -> promotion readiness fails even if Section 3 has checks
    empty_rule_md = _valid_review_note_md(sec2="<!-- TODO: write rule -->\n")
    note_no_rule = parse_review_note(empty_rule_md, source_label="inbox/no_rule.md")
    with pytest.raises(GuidevaultError, match="General rule"):
        validate_promotion_readiness(note_no_rule)


def test_seed_review_note_markdown_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    rendered_1 = seed_review_note_markdown(
        trace_id="inv_seed_01",
        target_card_id="card_net_revenue",
        title="Exclude refunded orders",
        domain="commerce",
        tags=("revenue", "refunds"),
        prompt_template="Compute net revenue for {{region}} over {{window}}.",
        trace_html="state/traces/inv_seed_01.html",
        what_went_wrong="Agent failed to exclude refunded orders during the trace.",
        sweep_profile="regional_default",
    )
    rendered_2 = seed_review_note_markdown(
        trace_id="inv_seed_01",
        target_card_id="card_net_revenue",
        title="Exclude refunded orders",
        domain="commerce",
        tags=("revenue", "refunds"),
        prompt_template="Compute net revenue for {{region}} over {{window}}.",
        trace_html="state/traces/inv_seed_01.html",
        what_went_wrong="Agent failed to exclude refunded orders during the trace.",
        sweep_profile="regional_default",
    )
    assert rendered_1 == rendered_2

    out_path = vault / "inbox" / "review_inv_seed_01.md"
    out_path.write_text(rendered_1, encoding="utf-8")

    loaded = load_review_note_file(vault, out_path)
    assert loaded.frontmatter.note_type == "review_note"
    assert loaded.frontmatter.trace_id == "inv_seed_01"
    assert loaded.frontmatter.target_card_id == "card_net_revenue"
    assert loaded.frontmatter.trace_html == "state/traces/inv_seed_01.html"
    assert loaded.frontmatter.sweep_profile == "regional_default"
    assert "Agent failed to exclude refunded orders" in loaded.sections.what_went_wrong.content

    all_notes = load_review_notes(vault)
    assert len(all_notes) == 1
    assert all_notes[0] == loaded


def test_load_review_note_file_rejects_symlink_trace_html(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    traces_dir = vault / "state" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.html"
    outside.write_text("<html></html>", encoding="utf-8")
    (traces_dir / "inv_001.html").symlink_to(outside)

    note_path = vault / "inbox" / "sym.md"
    note_path.write_text(
        _valid_review_note_md(trace_html="state/traces/inv_001.html"),
        encoding="utf-8",
    )

    with pytest.raises(GuidevaultError, match=r"Path fence|symlink"):
        load_review_note_file(vault, note_path)
