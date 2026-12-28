"""Regression tests for Astra Round-1 review findings (B1-B5, N1-N3)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from guidevault.cli import main as cli_main
from guidevault.errors import (
    GuidevaultError,
    PathFenceViolationError,
    ReviewNoteFormatError,
    ReviewNoteValidationError,
    TraceCorruptError,
    TraceNotFoundError,
    TraceReviewOutputExistsError,
)
from guidevault.lint import LintSeverity, lint_vault
from guidevault.models import (
    EvalExitCode,
    InvocationTrace,
    SanitizedTraceEvent,
)
from guidevault.review_note import (
    load_review_note_file,
    load_review_notes,
    parse_review_note,
    seed_review_note_markdown,
    validate_minimum_checks,
    validate_promotion_readiness,
)
from guidevault.trace import (
    load_invocation_trace,
    render_trace_html,
    review_invocation_trace,
    save_invocation_trace,
)
from guidevault.vault import init_vault
from tests._optional_deps import has_google_adk


def _write_note(
    vault: Path,
    filename: str,
    *,
    status: str = "active",
    trace_html: str | None = None,
    source_retro: str | None = None,
    sec1: str = "Sanitized failure summary.\n",
    sec2: str = "Use the requested interval and exclude refunded orders.\n",
    sec3: str = "- Output must exclude refunded orders across all date slices.\n",
    sec4: str = "<!-- Optional -->\n",
    sec5: str = "- Reviewer: `@sme_reviewer`\n",
) -> Path:
    opt = ""
    if trace_html is not None:
        opt += f"trace_html: {trace_html}\n"
    if source_retro is not None:
        opt += f"source_retro: {source_retro}\n"
    md = (
        "---\n"
        "note_type: review_note\n"
        "trace_id: inv_reg_01\n"
        "target_card_id: card_reg\n"
        "title: Regression Review Note\n"
        "domain: commerce\n"
        "tags:\n"
        "  - revenue\n"
        f"status: {status}\n"
        'prompt_template: "Compute revenue for {{window}}."\n'
        f"{opt}"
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
    path = vault / "inbox" / filename
    path.write_text(md, encoding="utf-8")
    return path


# --- B1: Missing observations must never produce a positive session.state verdict ---


@pytest.mark.skipif(not has_google_adk(), reason="requires optional extra guidevault[adk]")
def test_b1_unobserved_save_trace_fails_closed(tmp_path: Path) -> None:
    from guidevault.adk_plugin import GuidevaultAdkPlugin

    vault = init_vault(tmp_path / "vault")
    plugin = GuidevaultAdkPlugin(vault_root=vault)

    with pytest.raises(TraceNotFoundError) as exc_info:
        plugin.save_trace("unobserved")
    assert exc_info.value.code == "TRACE_NOT_FOUND"
    assert isinstance(exc_info.value, GuidevaultError)

    with pytest.raises(TraceNotFoundError):
        plugin.build_invocation_trace("unobserved")


def test_b1_jsonl_without_session_state_observation_renders_unverified(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    (vault / "state" / "traces.jsonl").write_text(
        '{"invocation_id": "inv_unobs", "user_prompt": "Check revenue"}\n',
        encoding="utf-8",
    )

    loaded = load_invocation_trace(vault, "inv_unobs")
    assert loaded.session_state_empty is None

    result = review_invocation_trace(vault, "inv_unobs")
    html_text = result.trace_html_path.read_text(encoding="utf-8")
    assert "unverified" in html_text.lower() or "not observed" in html_text.lower()
    assert "session.state == {} confirmed" not in html_text
    assert "zero runtime state mutation" not in html_text


def test_b1_observed_empty_and_non_empty_session_state_html_verdicts() -> None:
    observed_empty = InvocationTrace(
        invocation_id="inv_empty",
        user_prompt="Check revenue",
        session_state_empty=True,
    )
    empty_html = render_trace_html(observed_empty)
    assert "session.state == {}" in empty_html
    assert "observed in captured callback snapshot" in empty_html.lower()
    assert "zero runtime state mutation" not in empty_html.lower()

    observed_dirty = InvocationTrace(
        invocation_id="inv_dirty",
        user_prompt="Check revenue",
        session_state_empty=False,
        session_state_keys=("leaked_key",),
    )
    dirty_html = render_trace_html(observed_dirty)
    assert "non-empty" in dirty_html.lower()
    assert "leaked_key" in dirty_html

    # Contradictory state_empty=True with non-empty keys must fail validation
    with pytest.raises(ValidationError):
        InvocationTrace(
            invocation_id="inv_bad",
            session_state_empty=True,
            session_state_keys=("x",),
        )


# --- B2: Static viewer must never combine events from different invocations ---


def test_b2_invocation_trace_rejects_mixed_invocation_events_and_audits(tmp_path: Path) -> None:
    spring_ev = SanitizedTraceEvent(
        invocation_id="spring",
        event_id="evt_1",
        author="agent",
        tool_calls=({"name": "spring_tool", "args": {}},),
    )
    autumn_ev = SanitizedTraceEvent(
        invocation_id="autumn",
        event_id="evt_2",
        author="agent",
        tool_calls=({"name": "autumn_tool", "args": {}},),
    )

    with pytest.raises(ValidationError):
        InvocationTrace(invocation_id="spring", events=(spring_ev, autumn_ev))

    with pytest.raises(ValidationError):
        InvocationTrace(
            invocation_id="spring",
            events=(spring_ev,),
            audit_events=({"invocation_id": "autumn", "kind": "policy_gate", "verdict": "allow"},),
        )

    # Mixed events in persisted JSON file -> TraceCorruptError
    vault = init_vault(tmp_path / "vault_json")
    traces_dir = vault / "state" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    mixed_json = (
        '{"invocation_id":"spring","events":['
        '{"invocation_id":"spring","event_id":"e1","tool_calls":[{"name":"t1","args":{}}]},'
        '{"invocation_id":"autumn","event_id":"e2","tool_calls":[{"name":"t2","args":{}}]}'
        "]}\n"
    )
    (traces_dir / "spring.json").write_text(mixed_json, encoding="utf-8")
    with pytest.raises(TraceCorruptError) as json_exc:
        load_invocation_trace(vault, "spring")
    assert json_exc.value.code == "TRACE_CORRUPT"

    # Mixed events in persisted JSONL file -> TraceCorruptError
    vault2 = init_vault(tmp_path / "vault_jsonl")
    (vault2 / "state" / "traces.jsonl").write_text(mixed_json, encoding="utf-8")
    with pytest.raises(TraceCorruptError) as jsonl_exc:
        load_invocation_trace(vault2, "spring")
    assert jsonl_exc.value.code == "TRACE_CORRUPT"


# --- B3: Placeholder bullets or standalone Sweep Profile must not satisfy minimum check rule ---


_SWEEP_ONLY = (
    "```yaml\nname: windows\nslices:\n  - slice_id: s1\n    params:\n      window: 30d\n```\n"
)

_SWEEP_WRAPPED = (
    "```yaml\n"
    "sweep_profile:\n"
    "  name: windows\n"
    "  slices:\n"
    "    - slice_id: s1\n"
    "      params:\n"
    "        window: 30d\n"
    "```\n"
)


@pytest.mark.parametrize(
    ("label", "placeholder_body"),
    [
        ("dash-todo", "- TODO\n"),
        ("dash-tbd", "- TBD\n"),
        ("checkbox-todo", "- [ ] TODO\n"),
        ("checked-tbd", "- [x] TBD\n"),
        ("ordered-todo", "1. TODO: add check later\n"),
        ("star-placeholder", "* placeholder\n"),
        ("dash-placeholder-for-future-check", "- placeholder for a future check\n"),
        ("dash-placeholder-hyphen", "- placeholder - fill in later\n"),
        ("dash-placeholder-check", "- placeholder check\n"),
        ("star-pending", "* pending\n"),
        ("dash-pending-colon", "- pending: add invariant later\n"),
        ("dash-pending-review", "- pending review\n"),
        ("dash-pending-signoff", "- pending sign-off\n"),
        ("dash-pending-approval", "- pending approval\n"),
        ("standalone-sweep", _SWEEP_ONLY),
        ("wrapped-sweep", _SWEEP_WRAPPED),
    ],
)
@pytest.mark.parametrize("section_slot", ["sec3", "sec4"])
def test_b3_placeholder_or_sweep_only_fails_minimum_checks_and_active_lint(
    tmp_path: Path,
    label: str,
    placeholder_body: str,
    section_slot: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_b3_{section_slot}_{label}")
    sec3 = placeholder_body if section_slot == "sec3" else "<!-- empty -->\n"
    sec4 = placeholder_body if section_slot == "sec4" else "<!-- empty -->\n"
    note_path = _write_note(vault, "bad_checks.md", status="active", sec3=sec3, sec4=sec4)

    note = parse_review_note(note_path.read_text(encoding="utf-8"), source_label="inbox/bad.md")
    assert note.has_minimum_checks is False
    with pytest.raises(ReviewNoteValidationError) as min_exc:
        validate_minimum_checks(note)
    assert min_exc.value.code == "REVIEW_NOTE_VALIDATION"
    with pytest.raises(ReviewNoteValidationError) as exc_info:
        validate_promotion_readiness(note)
    assert exc_info.value.code == "REVIEW_NOTE_VALIDATION"

    report = lint_vault(vault)
    assert report.ok is False, f"Expected active lint fail for {section_slot}/{label}"
    assert any(v.guard == "schema_and_ids" for v in report.violations)
    assert cli_main(["lint", str(vault)]) == int(EvalExitCode.FAIL)


@pytest.mark.parametrize(
    ("section_slot", "label", "prose_body"),
    [
        ("sec2", "pending-plain", "Pending orders must be excluded from the count.\n"),
        ("sec2", "pending-bulleted", "- Pending orders must be excluded from the count.\n"),
        ("sec2", "placeholder-values-plain", "Placeholder values must be rejected.\n"),
        ("sec2", "placeholder-values-bulleted", "- Placeholder values must be rejected.\n"),
        ("sec3", "pending-plain", "Pending orders must be excluded from the count.\n"),
        ("sec3", "pending-bulleted", "- Pending orders must be excluded from the count.\n"),
        (
            "sec3",
            "pending-with-top-level-sweep",
            _SWEEP_ONLY + "\nPending orders must be excluded from the count.\n",
        ),
        (
            "sec3",
            "pending-with-wrapped-sweep",
            _SWEEP_WRAPPED + "\n- Pending orders must be excluded from the count.\n",
        ),
        ("sec3", "placeholder-values-plain", "Placeholder values must be rejected.\n"),
        ("sec3", "placeholder-values-bulleted", "- Placeholder values must be rejected.\n"),
        ("sec4", "pending-plain", "Pending orders must be excluded from the count.\n"),
        ("sec4", "pending-bulleted", "- Pending orders must be excluded from the count.\n"),
        (
            "sec4",
            "pending-with-top-level-sweep",
            _SWEEP_ONLY + "\nPending orders must be excluded from the count.\n",
        ),
        (
            "sec4",
            "pending-with-wrapped-sweep",
            _SWEEP_WRAPPED + "\n- Pending orders must be excluded from the count.\n",
        ),
        ("sec4", "placeholder-values-plain", "Placeholder values must be rejected.\n"),
        ("sec4", "placeholder-values-bulleted", "- Placeholder values must be rejected.\n"),
    ],
)
def test_b3_genuine_pending_and_placeholder_value_prose_accepted_across_sections_2_to_4(
    tmp_path: Path,
    section_slot: str,
    label: str,
    prose_body: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_b3_prose_{section_slot}_{label}")
    sec2 = prose_body if section_slot == "sec2" else "Count only eligible items.\n"
    sec3 = (
        prose_body
        if section_slot == "sec3"
        else ("- Output excludes refunded items.\n" if section_slot == "sec2" else "<!-- opt -->\n")
    )
    sec4 = prose_body if section_slot == "sec4" else "<!-- optional -->\n"
    note_path = _write_note(
        vault,
        "prose_ok.md",
        status="active",
        sec2=sec2,
        sec3=sec3,
        sec4=sec4,
    )

    note = load_review_note_file(vault, note_path)
    assert note.has_general_rule is True
    assert note.has_minimum_checks is True
    validate_minimum_checks(note)
    validate_promotion_readiness(note)
    report = lint_vault(vault)
    assert report.ok is True, f"Unexpected violations for {section_slot}/{label}: {report}"


@pytest.mark.parametrize("section_slot", ["sec3", "sec4"])
def test_b3_sweep_profile_paired_with_substantive_check_passes(
    tmp_path: Path,
    section_slot: str,
) -> None:
    vault = init_vault(tmp_path / f"vault_b3_ok_{section_slot}")
    combined = _SWEEP_ONLY + "\n- Output must exclude refunded orders across all slices.\n"
    sec3 = combined if section_slot == "sec3" else "<!-- optional -->\n"
    sec4 = combined if section_slot == "sec4" else "<!-- optional -->\n"
    note_path = _write_note(vault, "ok_checks.md", status="active", sec3=sec3, sec4=sec4)

    note = load_review_note_file(vault, note_path)
    assert note.has_minimum_checks is True
    validate_promotion_readiness(note)
    assert lint_vault(vault).ok is True


# --- B4: Capitalized introductory cues must match trace entities consistently ---


@pytest.mark.parametrize(
    "sentence",
    [
        "Include customer Zephyr.\n",
        "Exclude customer Zephyr.\n",
        "include customer Zephyr.\n",
        "For account Northwind, apply custom billing.\n",
    ],
)
def test_b4_capitalized_and_lowercase_trace_entity_cues_consistent(
    tmp_path: Path,
    sentence: str,
) -> None:
    # Guidance Card -> hard error
    v_card = init_vault(tmp_path / f"card_{abs(hash(sentence))}")
    (v_card / "guidance" / "rule.md").write_text(
        "---\nid: card_ent\ntitle: Rule\ndomain: commerce\ntags: [x]\nstatus: draft\n---\n"
        f"{sentence}",
        encoding="utf-8",
    )
    r_card = lint_vault(v_card)
    assert r_card.ok is False
    assert any(v.guard == "parametric_rule" for v in r_card.violations)

    # Review Note Section 1 -> warning only
    v_s1 = init_vault(tmp_path / f"s1_{abs(hash(sentence))}")
    _write_note(v_s1, "s1.md", status="draft", sec1=sentence)
    r_s1 = lint_vault(v_s1)
    assert r_s1.ok is True
    assert any(
        w.guard == "parametric_rule" and w.severity is LintSeverity.WARNING for w in r_s1.warnings
    )

    # Review Note Sections 2-4 -> hard error
    for slot in ("sec2", "sec3", "sec4"):
        v_sx = init_vault(tmp_path / f"{slot}_{abs(hash(sentence))}")
        kwargs: dict[str, str] = {slot: sentence}
        _write_note(v_sx, f"{slot}.md", status="draft", **kwargs)
        r_sx = lint_vault(v_sx)
        assert r_sx.ok is False, f"Expected hard fail for {sentence!r} in {slot}"
        assert any(v.guard == "parametric_rule" for v in r_sx.violations)


# --- B5: Explicit file references must exist as regular files ---


def test_b5_active_review_note_fails_on_missing_explicit_refs_and_draft_warns(
    tmp_path: Path,
) -> None:
    # 1. Active with missing trace_html -> hard fail in lint, load_review_notes, promotion readiness
    v1 = init_vault(tmp_path / "v1")
    p1 = _write_note(
        v1,
        "active_missing_html.md",
        status="active",
        trace_html="state/traces/m.html",
    )
    r1 = lint_vault(v1)
    assert r1.ok is False
    assert any(v.guard == "schema_and_ids" and "trace_html" in v.message for v in r1.violations)
    with pytest.raises(ReviewNoteValidationError):
        load_review_notes(v1)
    parsed1 = parse_review_note(p1.read_text(encoding="utf-8"), source_label="inbox/a.md")
    with pytest.raises(ReviewNoteValidationError):
        validate_promotion_readiness(parsed1, vault_root=v1)

    # 2. Active with missing path-form source_retro -> hard fail
    v2 = init_vault(tmp_path / "v2")
    _write_note(v2, "active_missing_retro.md", status="active", source_retro="retros/missing.md")
    r2 = lint_vault(v2)
    assert r2.ok is False
    assert any(v.guard == "schema_and_ids" and "source_retro" in v.message for v in r2.violations)
    with pytest.raises(ReviewNoteValidationError):
        load_review_notes(v2)

    # 3. Draft with missing trace_html & source_retro -> lint passes with warnings, promotion fails
    v3 = init_vault(tmp_path / "v3")
    p3 = _write_note(
        v3,
        "draft_missing.md",
        status="draft",
        trace_html="state/traces/missing.html",
        source_retro="retros/missing.md",
    )
    r3 = lint_vault(v3)
    assert r3.ok is True
    assert len(r3.warnings) >= 2
    assert any("trace_html" in w.message for w in r3.warnings)
    assert any("source_retro" in w.message for w in r3.warnings)
    loaded3 = load_review_note_file(v3, p3)
    with pytest.raises(ReviewNoteValidationError):
        validate_promotion_readiness(loaded3)

    # 4. Active with omitted optionals OR bare Incident Retro ID -> passes with 0 warnings
    v4 = init_vault(tmp_path / "v4")
    _write_note(v4, "omitted.md", status="active", trace_html=None, source_retro=None)
    _write_note(v4, "bare_retro.md", status="active", trace_html=None, source_retro="retro_001")
    r4 = lint_vault(v4)
    assert r4.ok is True
    assert r4.warnings == ()
    assert len(load_review_notes(v4)) == 2

    # 5. Active with existing regular files -> passes with 0 warnings
    v5 = init_vault(tmp_path / "v5")
    (v5 / "state" / "traces").mkdir(parents=True, exist_ok=True)
    (v5 / "state" / "traces" / "ok.html").write_text("<html></html>\n", encoding="utf-8")
    (v5 / "retros" / "retro_001.md").write_text(
        "---\nid: retro_001\ntitle: Retro\ndomain: commerce\n---\nSanitized.\n",
        encoding="utf-8",
    )
    _write_note(
        v5,
        "existing.md",
        status="active",
        trace_html="state/traces/ok.html",
        source_retro="retros/retro_001.md",
    )
    r5 = lint_vault(v5)
    assert r5.ok is True
    assert r5.warnings == ()
    validate_promotion_readiness(load_review_notes(v5)[0])


@pytest.mark.parametrize(
    ("label", "trace_html", "source_retro"),
    [
        ("trace-html-only", "state/traces/missing.html", None),
        ("source-retro-path-only", None, "retros/missing.md"),
        ("both-explicit-refs", "state/traces/missing.html", "retros/missing.md"),
    ],
)
def test_b5_unbound_validate_promotion_readiness_fails_closed_on_explicit_file_refs(
    tmp_path: Path,
    label: str,
    trace_html: str | None,
    source_retro: str | None,
) -> None:
    vault = init_vault(tmp_path / f"v_unbound_{label}")
    note_path = _write_note(
        vault,
        "unbound.md",
        status="active",
        trace_html=trace_html,
        source_retro=source_retro,
    )
    note = parse_review_note(
        note_path.read_text(encoding="utf-8"),
        source_label="inbox/unbound.md",
        relative_path="inbox/unbound.md",
    )
    with pytest.raises(ReviewNoteValidationError, match="vault_root") as exc_info:
        validate_promotion_readiness(note)
    assert exc_info.value.code == "REVIEW_NOTE_VALIDATION"


def test_b5_unbound_validate_promotion_readiness_allows_omitted_or_bare_retro_id(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "v_unbound_ok")
    for filename, source_retro in (("omitted.md", None), ("bare_retro.md", "retro_blue")):
        note_path = _write_note(
            vault,
            filename,
            status="active",
            trace_html=None,
            source_retro=source_retro,
        )
        note = parse_review_note(
            note_path.read_text(encoding="utf-8"),
            source_label=f"inbox/{filename}",
            relative_path=f"inbox/{filename}",
        )
        validate_promotion_readiness(note)


# --- N1: Exact 1-based diagnostic line numbers across Sections 1-4 ---


def test_n1_seeded_review_note_exact_diagnostic_line_numbers(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault_n1")
    rendered = seed_review_note_markdown(
        trace_id="inv_n1",
        target_card_id="card_n1",
        title="Line number test",
        domain="commerce",
        tags=("revenue",),
        prompt_template="Compute revenue for {{region}}.",
        what_went_wrong="Observed query ended with LIMIT 17.",
        general_rule="Never hardcode LIMIT 17 in rules.",
        property_invariants="Check must not emit LIMIT 17.",
        dynamic_oracle="SELECT 1 LIMIT 17",
    )
    note_path = vault / "inbox" / "n1.md"
    note_path.write_text(rendered, encoding="utf-8")

    expected_lines = [
        idx for idx, line in enumerate(rendered.splitlines(), start=1) if "LIMIT 17" in line
    ]
    assert len(expected_lines) == 4

    report = lint_vault(vault)
    warn_lines = [w.line for w in report.warnings if "LIMIT" in w.message]
    err_lines = [v.line for v in report.violations if "LIMIT" in v.message]
    assert warn_lines == [expected_lines[0]]
    assert err_lines == expected_lines[1:]


# --- N2: 128-character invocation_id works with default slug in trace review ---


def test_n2_128_char_invocation_id_succeeds_with_default_slug(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = init_vault(tmp_path / "vault_n2")
    long_id = "i" * 128
    trace = InvocationTrace(
        invocation_id=long_id,
        user_prompt="Compute revenue",
        session_state_empty=True,
    )
    save_invocation_trace(vault, trace)

    exit_code = cli_main(["trace", "review", long_id, "--vault", str(vault)])
    assert exit_code == int(EvalExitCode.PASS), capsys.readouterr().err
    out = capsys.readouterr().out
    assert f"state/traces/{long_id}.html" in out

    notes = load_review_notes(vault)
    assert len(notes) == 1
    assert notes[0].frontmatter.trace_id == long_id
    assert notes[0].relative_path is not None
    slug_stem = Path(notes[0].relative_path).stem
    assert len(slug_stem) <= 128
    assert lint_vault(vault).ok is True


# --- N3: Distinct typed GuidevaultError subclasses & error codes ---


def test_n3_typed_error_subclasses_and_codes(tmp_path: Path) -> None:
    assert PathFenceViolationError("x").code == "PATH_FENCE_VIOLATION"
    assert ReviewNoteFormatError("x").code == "REVIEW_NOTE_FORMAT"
    assert ReviewNoteValidationError("x").code == "REVIEW_NOTE_VALIDATION"
    assert TraceNotFoundError("x").code == "TRACE_NOT_FOUND"
    assert TraceCorruptError("x").code == "TRACE_CORRUPT"
    assert TraceReviewOutputExistsError("x").code == "TRACE_REVIEW_OUTPUT_EXISTS"

    vault = init_vault(tmp_path / "vault_n3")
    trace = InvocationTrace(
        invocation_id="inv_exists",
        user_prompt="Check",
        session_state_empty=True,
    )
    save_invocation_trace(vault, trace)
    review_invocation_trace(vault, "inv_exists", slug="dup_slug")
    with pytest.raises(TraceReviewOutputExistsError) as exists_exc:
        review_invocation_trace(vault, "inv_exists", slug="dup_slug")
    assert exists_exc.value.code == "TRACE_REVIEW_OUTPUT_EXISTS"

    with pytest.raises(ReviewNoteFormatError) as fmt_exc:
        parse_review_note(
            "---\nnote_type: review_note\ntrace_id: i\ntarget_card_id: c\n"
            "title: T\ndomain: d\ntags: [a]\nstatus: draft\nprompt_template: p\n---\n"
            "## 1. What went wrong\nMissing rest.\n",
            source_label="inbox/bad.md",
        )
    assert fmt_exc.value.code == "REVIEW_NOTE_FORMAT"
