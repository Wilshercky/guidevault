"""Tests for Guidance Vault layout, strict models, SHA-256 spec_hash, and approval ledger."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from guidevault.errors import GuidevaultError, TamperOrUnapprovedError
from guidevault.models import (
    ApprovalAction,
    ApprovalRecord,
    GuidanceCard,
    GuidanceCardStatus,
    GuidancePriority,
    IncidentRetro,
    WorldFact,
)
from guidevault.vault import (
    APPROVALS_REL_PATH,
    VAULT_FOLDERS,
    VAULT_RULES_FILENAME,
    append_approval,
    compute_spec_hash,
    init_vault,
    latest_approvals,
    load_approvals,
    load_guidance_cards,
    load_incident_retros,
    load_verified_active_cards,
    load_world_facts,
    normalize_markdown_body,
)


def _write_card(
    vault: Path,
    filename: str,
    *,
    card_id: str = "card_net_revenue",
    title: str = "Exclude refunded orders",
    domain: str = "commerce",
    tags: list[str] | None = None,
    status: str = "draft",
    applies_to: str | list[str] | None = None,
    priority: str | None = None,
    source_retro: str | None = None,
    extra_lines: list[str] | None = None,
    body: str = "Always exclude refunded orders when aggregating net revenue.\n",
    line_ending: str = "\n",
) -> Path:
    tag_list = tags if tags is not None else ["revenue", "refunds"]
    fm_lines = [
        "---",
        f"id: {card_id}",
        f"title: {title}",
        f"domain: {domain}",
        "tags:",
        *[f"  - {tag}" for tag in tag_list],
        f"status: {status}",
    ]
    if applies_to is not None:
        if isinstance(applies_to, list):
            fm_lines.append("applies_to:")
            fm_lines.extend(f"  - {item}" for item in applies_to)
        else:
            fm_lines.append(f'applies_to: "{applies_to}"')
    if priority is not None:
        fm_lines.append(f"priority: {priority}")
    if source_retro is not None:
        fm_lines.append(f"source_retro: {source_retro}")
    if extra_lines:
        fm_lines.extend(extra_lines)
    fm_lines.append("---")
    content = line_ending.join(fm_lines) + line_ending + body.replace("\n", line_ending)
    target = vault / "guidance" / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content.encode("utf-8"))
    return target


def test_init_vault_creates_six_folders_rules_and_ledger(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")

    for folder in VAULT_FOLDERS:
        assert (vault / folder).is_dir()

    rules_file = vault / VAULT_RULES_FILENAME
    assert rules_file.is_file()
    rules_text = rules_file.read_text(encoding="utf-8")
    assert "GLOSSARY.md" in rules_text
    assert "inbox/" in rules_text
    assert "TAMPER_OR_UNAPPROVED" in rules_text

    ledger_file = vault / APPROVALS_REL_PATH
    assert ledger_file.is_file()
    assert load_approvals(vault) == ()


def test_strict_pydantic_models_freeze_and_forbid_extra() -> None:
    card = GuidanceCard(
        id="card_01",
        title="Net revenue rule",
        domain="commerce",
        tags=("revenue", "refunds"),
        status=GuidanceCardStatus.DRAFT,
        body="Exclude refunded orders.",
    )
    assert card.applies_to == "*"
    assert card.priority is GuidancePriority.RUNBOOK
    assert card.source_retro is None

    fact = WorldFact(
        id="fact_orders_schema",
        title="Orders table schema",
        domain="commerce",
        tags=("schema",),
        body="Columns: order_id, status, net_amount.",
    )
    retro = IncidentRetro(
        id="retro_001",
        title="Refunds included in net revenue",
        domain="commerce",
        tags=("revenue",),
        root_cause="Missing status filter.",
        body="Agent omitted status != 'refunded'.",
    )
    rec = ApprovalRecord(
        card_id="card_01",
        spec_hash=card.spec_hash,
        approved_by="reviewer_alice",
        approved_at_utc="2026-12-27T12:00:00Z",
        action=ApprovalAction.APPROVE,
        note="Verified parametric wording.",
    )
    assert fact.id == "fact_orders_schema"
    assert retro.id == "retro_001"
    assert rec.action is ApprovalAction.APPROVE

    with pytest.raises(ValidationError):
        GuidanceCard.model_validate(
            {
                "id": "card_01",
                "title": "Bad",
                "domain": "commerce",
                "tags": ["revenue"],
                "status": "draft",
                "body": "Body",
                "unknown_key": "nope",
            }
        )

    with pytest.raises(ValidationError):
        card.title = "Mutated"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        ApprovalRecord.model_validate(
            {
                "card_id": "card_01",
                "spec_hash": "not-a-sha256",
                "approved_by": "alice",
                "approved_at_utc": "2026-12-27T12:00:00Z",
                "action": "approve",
                "note": "",
            }
        )


def test_unknown_frontmatter_key_fails_validation(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "bad.md", extra_lines=["unexpected_field: 123"])
    with pytest.raises(GuidevaultError, match=r"unexpected_field|Extra inputs"):
        load_guidance_cards(vault)


def test_spec_hash_canonical_invariance_and_sensitivity() -> None:
    base = GuidanceCard(
        id="card_01",
        title="Original title",
        domain="commerce",
        tags=("revenue", "refunds"),
        status=GuidanceCardStatus.DRAFT,
        applies_to="*",
        priority=GuidancePriority.POLICY,
        source_retro=None,
        body="Line one.  \r\nLine two.\t\r\n\r\n",
    )
    activated_renamed = GuidanceCard(
        id="card_01",
        title="Edited human title",
        domain="commerce",
        tags=("revenue", "refunds"),
        status=GuidanceCardStatus.ACTIVE,
        applies_to="*",
        priority=GuidancePriority.POLICY,
        source_retro="retro_001",
        body="Line one.\nLine two.\n",
    )
    assert normalize_markdown_body(base.body) == "Line one.\nLine two."
    assert compute_spec_hash(base) == compute_spec_hash(activated_renamed)
    assert len(base.spec_hash) == 64

    mutated_body = activated_renamed.model_copy(update={"body": "Line one.\nLine three.\n"})
    mutated_domain = activated_renamed.model_copy(update={"domain": "finance"})
    mutated_tags = activated_renamed.model_copy(update={"tags": ("revenue",)})
    mutated_applies = activated_renamed.model_copy(update={"applies_to": "sql_agent"})
    mutated_priority = activated_renamed.model_copy(update={"priority": GuidancePriority.RUNBOOK})

    for mutated in (
        mutated_body,
        mutated_domain,
        mutated_tags,
        mutated_applies,
        mutated_priority,
    ):
        assert mutated.spec_hash != base.spec_hash


def test_approval_ledger_latest_record_authoritative_and_malformed_fails_closed(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "rule.md", card_id="card_01", status="active")
    card = load_guidance_cards(vault)[0]

    rec1 = append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_a",
        action=ApprovalAction.APPROVE,
        note="initial sign-off",
    )
    assert len(load_verified_active_cards(vault)) == 1

    rec2 = append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_b",
        action=ApprovalAction.REVOKE,
        note="superseded",
    )
    assert latest_approvals(load_approvals(vault))[card.id] == rec2
    assert rec1.action is ApprovalAction.APPROVE

    with pytest.raises(TamperOrUnapprovedError) as revoked_exc:
        load_verified_active_cards(vault)
    assert revoked_exc.value.code == "TAMPER_OR_UNAPPROVED"
    assert "TAMPER_OR_UNAPPROVED" in str(revoked_exc.value)

    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_a",
        action=ApprovalAction.APPROVE,
        note="re-approved",
    )
    assert len(load_verified_active_cards(vault)) == 1

    ledger_path = vault / APPROVALS_REL_PATH
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write("{not valid json\n")

    with pytest.raises(TamperOrUnapprovedError):
        load_approvals(vault)


def test_fail_closed_on_missing_or_tampered_active_card_while_ignoring_non_active(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "draft_rule.md", card_id="card_draft", status="draft")
    _write_card(vault, "paused_rule.md", card_id="card_paused", status="paused")
    _write_card(vault, "retired_rule.md", card_id="card_retired", status="retired")
    assert load_verified_active_cards(vault) == ()

    card_path = _write_card(vault, "active_rule.md", card_id="card_active", status="active")
    with pytest.raises(TamperOrUnapprovedError, match="TAMPER_OR_UNAPPROVED"):
        load_verified_active_cards(vault)

    card = next(c for c in load_guidance_cards(vault) if c.id == "card_active")
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="reviewer",
        action=ApprovalAction.APPROVE,
        note="approved",
    )
    verified = load_verified_active_cards(vault)
    assert [c.id for c in verified] == ["card_active"]

    # Tamper with active card body on disk -> fail closed loudly!
    card_path.write_text(
        card_path.read_text(encoding="utf-8") + "\nTampered unapproved line.\n",
        encoding="utf-8",
    )
    with pytest.raises(TamperOrUnapprovedError, match="TAMPER_OR_UNAPPROVED"):
        load_verified_active_cards(vault)


def test_inbox_never_loaded_at_runtime(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "active.md", card_id="card_ok", status="active")
    card = load_guidance_cards(vault)[0]
    append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="reviewer",
        action=ApprovalAction.APPROVE,
        note="ok",
    )
    # Write completely broken / unapproved / malformed content into inbox/
    (vault / "inbox" / "broken_draft.md").write_text(
        "---\nid: card_ok\nbad_yaml: [unclosed\n---\nNever load this at runtime.\n",
        encoding="utf-8",
    )

    verified = load_verified_active_cards(vault)
    assert [c.id for c in verified] == ["card_ok"]
    assert load_world_facts(vault) == ()
    assert load_incident_retros(vault) == ()


def test_world_fact_and_incident_retro_loaders(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    (vault / "world" / "orders.md").write_text(
        "---\nid: fact_orders\ntitle: Orders Schema\ndomain: commerce\ntags:\n  - orders\n---\n"
        "Orders table contains status and net_amount.\n",
        encoding="utf-8",
    )
    (vault / "retros" / "retro_001.md").write_text(
        "---\nid: retro_001\ntitle: Refund mismatch\ndomain: commerce\ntags:\n  - refunds\n"
        "root_cause: Missing status filter\n---\n"
        "Sanitized post-mortem details.\n",
        encoding="utf-8",
    )

    facts = load_world_facts(vault)
    retros = load_incident_retros(vault)
    assert len(facts) == 1
    assert facts[0].id == "fact_orders"
    assert len(retros) == 1
    assert retros[0].id == "retro_001"


def test_symlink_escaping_vault_fails_closed(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\nid: evil\ntitle: Outside\ndomain: commerce\ntags: [x]\nstatus: draft\n---\nBody\n",
        encoding="utf-8",
    )
    (vault / "guidance" / "escape.md").symlink_to(outside)

    with pytest.raises(GuidevaultError, match="Path fence"):
        load_guidance_cards(vault)


def test_b1_append_after_missing_trailing_lf_and_unicode_separators_round_trip(
    tmp_path: Path,
) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "rule.md", card_id="card_u", status="active")
    card = load_guidance_cards(vault)[0]

    # Write a valid first JSONL record WITHOUT trailing LF
    first_record = ApprovalRecord(
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_first",
        approved_at_utc="2026-12-27T12:00:00Z",
        action=ApprovalAction.APPROVE,
        note="initial without trailing newline",
    )
    ledger_path = vault / APPROVALS_REL_PATH
    ledger_path.write_bytes(first_record.model_dump_json().encode("utf-8"))

    # Appending next record must insert LF separator and preserve both records cleanly
    unicode_note = "line1\u2028line2\u2029end"
    second_record = append_approval(
        vault,
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="sme_second",
        action=ApprovalAction.APPROVE,
        note=unicode_note,
    )
    loaded = load_approvals(vault)
    assert len(loaded) == 2
    assert loaded[0] == first_record
    assert loaded[1] == second_record
    assert loaded[1].note == unicode_note

    # Literal U+2028 / U+2029 inside raw JSONL must also parse without line splitting
    raw_with_unicode = (
        '{"card_id":"card_u","spec_hash":"'
        + card.spec_hash
        + '","approved_by":"sme_raw","approved_at_utc":"2026-12-27T12:05:00Z",'
        + '"action":"approve","note":"raw\u2028sep\u2029ok"}\n'
    )
    ledger_path.write_text(raw_with_unicode, encoding="utf-8")
    raw_loaded = load_approvals(vault)
    assert len(raw_loaded) == 1
    assert raw_loaded[0].note == "raw\u2028sep\u2029ok"


def test_b1_append_fails_closed_when_existing_ledger_corrupt(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    _write_card(vault, "rule.md", card_id="card_c", status="draft")
    card = load_guidance_cards(vault)[0]
    ledger_path = vault / APPROVALS_REL_PATH
    ledger_path.write_text("{broken json", encoding="utf-8")

    with pytest.raises(TamperOrUnapprovedError):
        append_approval(
            vault,
            card_id=card.id,
            spec_hash=card.spec_hash,
            approved_by="sme",
            action=ApprovalAction.APPROVE,
            note="should fail",
        )
    assert ledger_path.read_text(encoding="utf-8") == "{broken json"


def test_b5_body_normalization_preserves_first_line_indentation(tmp_path: Path) -> None:
    vault = init_vault(tmp_path / "vault")
    indented_body = "    indented_code_line()\n    second_line()\n"
    unindented_body = "indented_code_line()\n    second_line()\n"

    _write_card(vault, "indented.md", card_id="card_indent", status="draft", body=indented_body)
    loaded = load_guidance_cards(vault)[0]
    assert loaded.body.startswith("    indented_code_line()")
    assert normalize_markdown_body(indented_body) == "    indented_code_line()\n    second_line()"
    assert normalize_markdown_body("    indented_code_line()  \r\n    second_line()\t\r\n\r\n") == (
        "    indented_code_line()\n    second_line()"
    )

    card_indented = GuidanceCard(
        id="card_indent",
        title="Indented",
        domain="commerce",
        tags=("code",),
        status=GuidanceCardStatus.DRAFT,
        body="    indented_code_line()  \r\n    second_line()\t\r\n\r\n",
    )
    card_indented_lf = card_indented.model_copy(update={"body": indented_body})
    card_unindented = card_indented.model_copy(update={"body": unindented_body})

    assert card_indented.spec_hash == card_indented_lf.spec_hash
    assert card_indented.spec_hash != card_unindented.spec_hash


def test_concurrent_append_approval_missing_trailing_lf_leaves_no_blank_lines(
    tmp_path: Path,
) -> None:
    import threading

    vault = init_vault(tmp_path / "vault_concurrent")
    _write_card(vault, "rule.md", card_id="card_conc", status="active")
    card = load_guidance_cards(vault)[0]

    # Seed valid initial record WITHOUT trailing LF.
    initial = ApprovalRecord(
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="seed_reviewer",
        approved_at_utc="2026-12-27T12:00:00Z",
        action=ApprovalAction.APPROVE,
        note="seed without trailing lf",
    )
    ledger_path = vault / APPROVALS_REL_PATH
    ledger_path.write_bytes(initial.model_dump_json().encode("utf-8"))

    num_writers = 4
    barrier = threading.Barrier(num_writers)
    errors: list[BaseException] = []

    def _worker(worker_idx: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            append_approval(
                vault,
                card_id=card.id,
                spec_hash=card.spec_hash,
                approved_by=f"reviewer_{worker_idx}",
                action=ApprovalAction.APPROVE,
                note=f"concurrent write {worker_idx}",
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    raw = ledger_path.read_bytes().decode("utf-8")
    assert "\n\n" not in raw
    assert raw.endswith("\n")

    records = load_approvals(vault)
    assert len(records) == 1 + num_writers
    assert records[0] == initial
    assert {r.approved_by for r in records[1:]} == {f"reviewer_{i}" for i in range(num_writers)}


def test_multiprocess_concurrent_append_approval_missing_trailing_lf(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys
    import time

    from guidevault.lint import lint_vault

    vault = init_vault(tmp_path / "vault_multiproc")
    _write_card(vault, "rule.md", card_id="card_mp", status="active")
    card = load_guidance_cards(vault)[0]

    initial = ApprovalRecord(
        card_id=card.id,
        spec_hash=card.spec_hash,
        approved_by="seed_reviewer",
        approved_at_utc="2026-12-27T12:00:00Z",
        action=ApprovalAction.APPROVE,
        note="seed without trailing lf",
    )
    ledger_path = vault / APPROVALS_REL_PATH
    ledger_path.write_bytes(initial.model_dump_json().encode("utf-8"))

    sync_dir = tmp_path / "sync"
    sync_dir.mkdir()
    go_file = sync_dir / "go"

    worker_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from guidevault.models import ApprovalAction\n"
        "from guidevault.vault import append_approval\n"
        "vault_dir, sync_dir, idx, card_id, spec_hash = sys.argv[1:6]\n"
        "ready_path = Path(sync_dir) / f'ready_{idx}'\n"
        "go_path = Path(sync_dir) / 'go'\n"
        "ready_path.write_text('ready', encoding='utf-8')\n"
        "deadline = time.monotonic() + 10.0\n"
        "while not go_path.exists():\n"
        "    if time.monotonic() > deadline:\n"
        "        raise TimeoutError('Timed out waiting for go signal')\n"
        "    time.sleep(0.002)\n"
        "append_approval(\n"
        "    Path(vault_dir),\n"
        "    card_id=card_id,\n"
        "    spec_hash=spec_hash,\n"
        "    approved_by=f'proc_{idx}',\n"
        "    action=ApprovalAction.APPROVE,\n"
        "    note=f'multiproc write {idx}',\n"
        ")\n"
    )

    num_procs = 4
    procs: list[subprocess.Popen[str]] = []
    try:
        for i in range(num_procs):
            proc = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-c",
                    worker_code,
                    str(vault),
                    str(sync_dir),
                    str(i),
                    card.id,
                    card.spec_hash,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(proc)

        deadline = time.monotonic() + 10.0
        while not all((sync_dir / f"ready_{i}").exists() for i in range(num_procs)):
            assert time.monotonic() < deadline, "Timed out waiting for worker processes to be ready"
            time.sleep(0.005)

        go_file.write_text("go", encoding="utf-8")

        for proc in procs:
            _, stderr = proc.communicate(timeout=15.0)
            assert proc.returncode == 0, stderr
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

    raw = ledger_path.read_bytes().decode("utf-8")
    assert "\n\n" not in raw
    assert raw.endswith("\n")

    records = load_approvals(vault)
    assert len(records) == 1 + num_procs
    assert records[0] == initial
    assert {r.approved_by for r in records[1:]} == {f"proc_{i}" for i in range(num_procs)}
    assert lint_vault(vault).ok is True
    assert sorted(p.name for p in (vault / "state").iterdir()) == ["approvals.jsonl"]
