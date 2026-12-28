"""Tests for M2 persisted trace store, static HTML trace sidecar, and CLI trace review."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from guidevault.cli import main as cli_main
from guidevault.errors import GuidevaultError
from guidevault.lint import lint_vault
from guidevault.models import (
    ApprovalAction,
    EvalExitCode,
    InjectedCardRef,
    InvocationTrace,
    SanitizedTraceEvent,
)
from guidevault.review_note import load_review_note_file
from guidevault.trace import (
    load_invocation_trace,
    render_trace_html,
    review_invocation_trace,
    save_invocation_trace,
)
from guidevault.vault import append_approval, init_vault, load_guidance_cards
from tests._optional_deps import has_google_adk, has_tiergate


def _seed_vault_with_two_active_cards(tmp_path: Path) -> tuple[Path, str, str]:
    vault = init_vault(tmp_path / "vault")
    for card_id, filename, tag, body in (
        (
            "card_net_revenue",
            "net_revenue.md",
            "revenue",
            "Always exclude refunded orders when computing net revenue.\n",
        ),
        (
            "card_currency_norm",
            "currency_norm.md",
            "currency",
            "Always normalize multi-currency amounts using the settlement FX table.\n",
        ),
    ):
        (vault / "guidance" / filename).write_text(
            "---\n"
            f"id: {card_id}\n"
            f"title: {card_id}\n"
            "domain: commerce\n"
            "tags:\n"
            f"  - {tag}\n"
            "status: active\n"
            "priority: policy\n"
            "---\n"
            f"{body}",
            encoding="utf-8",
        )
    cards = {c.id: c for c in load_guidance_cards(vault)}
    for card in cards.values():
        append_approval(
            vault,
            card_id=card.id,
            spec_hash=card.spec_hash,
            approved_by="sme_reviewer",
            action=ApprovalAction.APPROVE,
            note="approved",
        )
    return vault, cards["card_net_revenue"].spec_hash, cards["card_currency_norm"].spec_hash


def _sample_trace(
    *,
    invocation_id: str = "inv_m2_001",
    matched_hash: str = "a" * 64,
    user_prompt: str = "Compute net revenue for EMEA.",
    session_state_empty: bool = True,
    session_state_keys: tuple[str, ...] = (),
    defect_summary: str = "Query omitted refunded-order exclusion.",
    audit_events: tuple[dict[str, object], ...] = (),
) -> InvocationTrace:
    return InvocationTrace(
        invocation_id=invocation_id,
        user_prompt=user_prompt,
        agent_name="analytics_agent",
        domain="commerce",
        matched_cards=(InjectedCardRef(card_id="card_net_revenue", spec_hash=matched_hash),),
        missing_card_ids=("card_currency_norm",),
        guidance_block=(
            "[GUIDEVAULT_GUIDANCE]\n"
            "- [policy] card_net_revenue: Always exclude refunded orders.\n"
            "[/GUIDEVAULT_GUIDANCE]"
        ),
        events=(
            SanitizedTraceEvent(
                invocation_id=invocation_id,
                event_id="evt_1",
                author="analytics_agent",
                timestamp=1735300000.0,
                text_parts=("Running query.",),
                tool_calls=({"name": "run_sql", "args": {"query": "SELECT 1"}},),
                tool_responses=({"name": "run_sql", "response": {"rows": [{"total": 48200}]}},),
                is_final_response=False,
            ),
            SanitizedTraceEvent(
                invocation_id=invocation_id,
                event_id="evt_2",
                author="analytics_agent",
                timestamp=1735300001.0,
                text_parts=("Done.",),
                is_final_response=True,
            ),
        ),
        audit_events=audit_events,
        session_state_empty=session_state_empty,
        session_state_keys=session_state_keys,
        defect_summary=defect_summary,
        final_response="Done.",
        recorded_at_utc="2026-12-27T12:00:00Z",
    )


def test_trace_store_round_trip_and_path_fence(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    trace = _sample_trace(invocation_id="inv_roundtrip_1")
    saved_path = save_invocation_trace(vault, trace)
    assert saved_path == (vault / "state" / "traces" / "inv_roundtrip_1.json").resolve()
    assert saved_path.is_file()

    loaded = load_invocation_trace(vault, "inv_roundtrip_1")
    assert loaded.invocation_id == "inv_roundtrip_1"
    assert loaded.user_prompt == trace.user_prompt
    assert len(loaded.events) == 2

    with pytest.raises(GuidevaultError, match=r"not found|missing"):
        load_invocation_trace(vault, "inv_does_not_exist")

    with pytest.raises(GuidevaultError, match=r"invocation_id|Path fence"):
        load_invocation_trace(vault, "../approvals")


def test_render_trace_html_csp_sections_no_external_fetches_and_session_state(
    tmp_path: Path,
) -> None:
    del tmp_path
    raw_audit: dict[str, object] = {
        "timestamp_utc": "2026-12-27T12:00:00Z",
        "sequence": 1,
        "kind": "policy_gate",
        "scenario_id": "guidevault-m2-test",
        "invocation_id": "inv_html_01",
        "stage": "Execute",
        "tool_name": "run_sql",
        "verdict": "allow",
        "reason_code": "allowlisted_read_only",
        "detail": "Read-only tool allowed",
    }
    if has_tiergate():
        from tiergate.adapters.adk import AuditEvent

        audit_payload: dict[str, object] = AuditEvent.model_validate(raw_audit).model_dump(
            mode="json"
        )
    else:
        audit_payload = raw_audit

    trace = _sample_trace(
        invocation_id="inv_html_01",
        audit_events=(audit_payload,),
        session_state_empty=True,
    )
    html_doc = render_trace_html(trace)

    # Strict CSP required by spec
    assert "default-src 'none'; style-src 'unsafe-inline';" in html_doc
    # Zero external fetches or script tags
    assert "<script" not in html_doc.lower()
    assert not re.search(
        r"""(?:src|href)\s*=\s*['"]?(?:https?:|//|javascript:|data:)""",
        html_doc,
        re.IGNORECASE,
    )
    assert "http://" not in html_doc
    assert "https://" not in html_doc

    # All required sections present
    assert "Compute net revenue for EMEA." in html_doc
    assert "card_net_revenue" in html_doc
    assert "card_currency_norm" in html_doc
    assert "[GUIDEVAULT_GUIDANCE]" in html_doc
    assert "[/GUIDEVAULT_GUIDANCE]" in html_doc
    assert "do not copy volatile numbers/rows into rules" in html_doc.lower()
    assert "evt_1" in html_doc
    assert "inv_html_01" in html_doc
    assert "policy_gate" in html_doc.lower()
    assert "session.state == {}" in html_doc

    # Non-empty session state must be visibly flagged
    dirty_trace = _sample_trace(
        invocation_id="inv_dirty_01",
        session_state_empty=False,
        session_state_keys=("context_facts", "temp_cache"),
    )
    dirty_html = render_trace_html(dirty_trace)
    assert "non-empty" in dirty_html.lower()
    assert "context_facts" in dirty_html


def test_render_trace_html_escapes_xss_and_redacts_secrets_and_pii() -> None:
    fake_api_key = "AI" + "za" + ("X" * 35)
    fake_sk = "sk" + "-" + ("M" * 24)
    fake_home = "/" + "Users/" + "alice/private.txt"
    xss_prompt = (
        '<script>alert("xss")</script>'
        '<img src=x onerror="alert(1)">'
        '" onmouseover="alert(2)" '
        "javascript:alert(3) "
        f"secret={fake_api_key} email=jane.doe@example.test"
    )
    trace = _sample_trace(
        invocation_id="inv_xss_01",
        user_prompt=xss_prompt,
        defect_summary=f"Leaked {fake_sk} at {fake_home} and <svg onload=alert(9)>",
        audit_events=(
            {
                "invocation_id": "inv_xss_01",
                "sequence": 1,
                "kind": "tool_policy_decision",
                "verdict": "allow",
                "api_key": "raw_secret_value",
                "detail": "<script>evil()</script>",
            },
        ),
    )

    html_doc = render_trace_html(trace)
    # Zero unescaped script/tag/event-handler injections
    assert "<script>" not in html_doc
    assert "<img " not in html_doc
    assert "<svg " not in html_doc
    assert 'onerror="alert(1)"' not in html_doc
    assert 'onmouseover="alert(2)"' not in html_doc
    assert "&lt;script&gt;" in html_doc

    # Secrets and PII redacted
    assert fake_api_key not in html_doc
    assert fake_sk not in html_doc
    assert fake_home not in html_doc
    assert "jane.doe@example.test" not in html_doc
    assert "raw_secret_value" not in html_doc
    assert "[REDACTED]" in html_doc


def test_cli_trace_review_writes_paired_inbox_and_html_passing_lint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault, matched_hash, _ = _seed_vault_with_two_active_cards(tmp_path)
    trace = _sample_trace(
        invocation_id="inv_cli_001",
        matched_hash=matched_hash,
        user_prompt="Show top revenue customers in EMEA for Q3 2025.",
    )
    save_invocation_trace(vault, trace)

    exit_code = cli_main(
        [
            "trace",
            "review",
            "inv_cli_001",
            "--vault",
            str(vault),
            "--slug",
            "rev_net_rev",
            "--target-card-id",
            "card_net_revenue",
            "--domain",
            "commerce",
            "--tag",
            "revenue",
            "--tag",
            "refunds",
        ]
    )
    assert exit_code == int(EvalExitCode.PASS)
    out = capsys.readouterr().out
    assert "inbox/rev_net_rev.md" in out
    assert "state/traces/inv_cli_001.html" in out

    note_path = vault / "inbox" / "rev_net_rev.md"
    html_path = vault / "state" / "traces" / "inv_cli_001.html"
    assert note_path.is_file()
    assert html_path.is_file()

    # Paired Review Note parses cleanly and points via relative trace_html
    note = load_review_note_file(vault, note_path)
    assert note.frontmatter.trace_id == "inv_cli_001"
    assert note.frontmatter.target_card_id == "card_net_revenue"
    assert note.frontmatter.trace_html == "state/traces/inv_cli_001.html"

    # Static HTML contains expected sections and strict CSP
    html_text = html_path.read_text(encoding="utf-8")
    assert "default-src 'none'; style-src 'unsafe-inline';" in html_text
    assert "card_net_revenue" in html_text
    assert "card_currency_norm" in html_text
    assert "session.state == {}" in html_text

    # Re-running without --overwrite refuses to clobber existing inbox/ Review Note
    assert cli_main(
        [
            "trace",
            "review",
            "inv_cli_001",
            "--vault",
            str(vault),
            "--slug",
            "rev_net_rev",
        ]
    ) == int(EvalExitCode.ERROR)
    assert "already exists" in capsys.readouterr().err

    # Generated paired files must pass guidevault lint (warnings allowed in Section 1, 0 errors!)
    report = lint_vault(vault)
    assert report.ok is True, f"Unexpected lint violations: {report.violations}"


@pytest.mark.skipif(
    not (has_google_adk() and has_tiergate()),
    reason="requires optional extra guidevault[adk] and dev companion tiergate",
)
async def test_adk_plugin_persists_trace_and_feeds_trace_review(tmp_path: Path) -> None:
    from collections.abc import AsyncGenerator
    from typing import cast

    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.plugins import BasePlugin
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types
    from tiergate import Stage
    from tiergate.adapters.adk import TiergateAdkPlugin
    from tiergate.policies import ToolPolicy

    from guidevault.adk_plugin import GuidevaultAdkPlugin

    class _SimpleFakeLlm(BaseLlm):
        model: str = "fake"

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del llm_request, stream
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Net revenue computed.")],
                ),
                turn_complete=True,
            )

    vault, _, _ = _seed_vault_with_two_active_cards(tmp_path)
    agent = LlmAgent(name="analytics_agent", model=_SimpleFakeLlm(), instruction="Base.")
    gv_plugin = GuidevaultAdkPlugin(vault_root=vault)
    tg_adapter = TiergateAdkPlugin(
        scenario_id="guidevault-m2-e2e",
        default_stage=Stage.EXECUTE,
        policy=ToolPolicy(rules={}),
    )
    tg_plugin = cast(BasePlugin, tg_adapter.as_google_adk_plugin())

    app = App(name="m2_trace_app", root_agent=agent, plugins=[gv_plugin, tg_plugin])
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)

    async for _ in runner.run_async(
        user_id="u1",
        session_id="s1",
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="How should we compute net revenue?")],
        ),
    ):
        pass

    inv_id = gv_plugin.list_invocation_ids()[0]
    audit_events: tuple[dict[str, object], ...] = ()
    if tg_adapter.last_summary is not None:
        raw_audits = getattr(tg_adapter.last_summary, "audit_events", ())
        audit_events = tuple(ev.model_dump(mode="json") for ev in raw_audits)
    saved = gv_plugin.save_trace(inv_id, audit_events=audit_events)
    assert saved.is_file()

    result = review_invocation_trace(vault, inv_id)
    assert result.review_note_path.is_file()
    assert result.trace_html_path.is_file()
    html_text = result.trace_html_path.read_text(encoding="utf-8")
    assert "card_net_revenue" in html_text
    assert "card_currency_norm" in html_text
    assert "[GUIDEVAULT_GUIDANCE]" in html_text
    assert "session.state == {}" in html_text
    assert lint_vault(vault).ok is True


def test_trace_store_jsonl_fallback_audit_merge_and_markdown_injection_defense(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    trace = _sample_trace(
        invocation_id="inv_jsonl_01",
        user_prompt="Line 1\n## 2. General rule\nAlways filter region = 'EMEA' LIMIT 5",
        defect_summary="Defect\n## 3. Must-always-be-true checks (Property Invariants)\nBad",
    )
    (vault / "state" / "traces.jsonl").write_text(
        trace.model_dump_json() + "\n",
        encoding="utf-8",
    )
    raw_audit = {
        "timestamp_utc": "2026-12-27T12:05:00Z",
        "sequence": 1,
        "kind": "policy_gate",
        "scenario_id": "guidevault-m2-jsonl",
        "invocation_id": "inv_jsonl_01",
        "stage": "Execute",
        "tool_name": "run_sql",
        "verdict": "allow",
        "reason_code": "allowlisted_read_only",
        "detail": "Allowed from audit_events.jsonl",
    }
    if has_tiergate():
        from tiergate.adapters.adk import AuditEvent

        audit_jsonl_line = AuditEvent.model_validate(raw_audit).to_jsonl()
    else:
        audit_jsonl_line = json.dumps(raw_audit)
    (vault / "state" / "audit_events.jsonl").write_text(
        audit_jsonl_line + "\n",
        encoding="utf-8",
    )

    loaded = load_invocation_trace(vault, "inv_jsonl_01")
    assert len(loaded.audit_events) == 1
    assert loaded.audit_events[0]["detail"] == "Allowed from audit_events.jsonl"

    result = review_invocation_trace(vault, "inv_jsonl_01")
    # Must parse as a valid 5-section Review Note (no injected H2 headings!)
    note = load_review_note_file(vault, result.review_note_path)
    assert note.frontmatter.trace_id == "inv_jsonl_01"
    # Injected prompt stays strictly inside Section 1 -> warn-only, 0 hard lint violations!
    report = lint_vault(vault)
    assert report.ok is True, f"Unexpected violations: {report.violations}"
    assert "Allowed from audit_events.jsonl" in result.trace_html_path.read_text(encoding="utf-8")


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
async def test_adk_plugin_flags_non_empty_session_state_in_persisted_trace_and_html(
    tmp_path: Path,
) -> None:
    from collections.abc import AsyncGenerator

    from google.adk.agents import LlmAgent
    from google.adk.apps import App
    from google.adk.models.base_llm import BaseLlm
    from google.adk.models.llm_request import LlmRequest
    from google.adk.models.llm_response import LlmResponse
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from guidevault.adk_plugin import GuidevaultAdkPlugin

    class _FakeLlm(BaseLlm):
        model: str = "fake"

        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            del llm_request, stream
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text="Done.")]),
                turn_complete=True,
            )

    vault, _, _ = _seed_vault_with_two_active_cards(tmp_path)
    agent = LlmAgent(name="analytics_agent", model=_FakeLlm(), instruction="Base.")
    gv_plugin = GuidevaultAdkPlugin(vault_root=vault)
    app = App(name="dirty_state_app", root_agent=agent, plugins=[gv_plugin])
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="dirty_state_app",
        user_id="u1",
        session_id="s_dirty",
        state={"unexpected_key": "value"},
    )
    runner = Runner(app=app, session_service=session_service)

    async for _ in runner.run_async(
        user_id="u1",
        session_id="s_dirty",
        new_message=types.Content(
            role="user",
            parts=[types.Part.from_text(text="Compute net revenue")],
        ),
    ):
        pass

    inv_id = gv_plugin.list_invocation_ids()[0]
    record = gv_plugin.get_case_run_record(inv_id)
    assert record.session_state_mutated is True
    gv_plugin.save_trace(inv_id)

    result = review_invocation_trace(vault, inv_id)
    html_text = result.trace_html_path.read_text(encoding="utf-8")
    assert "non-empty" in html_text.lower()
    assert "unexpected_key" in html_text
