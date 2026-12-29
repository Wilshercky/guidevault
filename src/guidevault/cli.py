"""CLI entry point for guidevault."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from guidevault import __version__
from guidevault.compiler import (
    compile_all_evalsets,
    compile_card_evalset,
    compile_review_note,
)
from guidevault.errors import GuidevaultError
from guidevault.evaluator import evaluate_vault_checks, parse_pack_options
from guidevault.lint import lint_vault
from guidevault.models import ApprovalAction, EvalExitCode, GuidanceCard, GuidancePriority
from guidevault.promote import promote_review_note
from guidevault.trace import review_invocation_trace, sanitize_trace_text
from guidevault.vault import (
    append_approval,
    ensure_within_vault,
    init_vault,
    latest_approvals,
    load_approvals,
    load_guidance_card_file,
    load_guidance_cards,
)


def _resolve_card(vault_root: Path, card_ref: str) -> GuidanceCard | None:
    """Resolve a Guidance Card by id or file path strictly inside <vault-root>/guidance/."""
    root_resolved = vault_root.resolve()
    guidance_root = root_resolved / "guidance"
    candidate = Path(card_ref)
    if candidate.is_absolute():
        if candidate.is_file() or candidate.is_symlink():
            ensure_within_vault(guidance_root, candidate)
            return load_guidance_card_file(root_resolved, candidate)
    else:
        rel_candidate = root_resolved / candidate
        if rel_candidate.is_file() or rel_candidate.is_symlink():
            ensure_within_vault(guidance_root, rel_candidate)
            return load_guidance_card_file(root_resolved, rel_candidate)

    for card in load_guidance_cards(root_resolved):
        if card.id == card_ref:
            return card
    return None


def _cmd_init(args: argparse.Namespace) -> int:
    vault_root = Path(args.vault)
    created = init_vault(vault_root, overwrite_rules=bool(args.overwrite_rules))
    print(f"Initialized Guidance Vault at {created}")
    return int(EvalExitCode.PASS)


def _cmd_approve_or_revoke(args: argparse.Namespace, *, action: ApprovalAction) -> int:
    vault_root = Path(args.vault).resolve()
    card_ref: str = args.card
    reviewer: str = args.by
    note: str = args.note
    extra_denylist: list[str] = list(getattr(args, "denylist", None) or [])

    try:
        card = _resolve_card(vault_root, card_ref)
        if card is not None:
            card_id = card.id
            spec_hash = card.spec_hash
        elif action is ApprovalAction.REVOKE:
            approvals = latest_approvals(load_approvals(vault_root))
            existing = approvals.get(card_ref)
            if existing is None:
                print(
                    f"Cannot revoke {card_ref!r}: card file and prior Approval Record not found.",
                    file=sys.stderr,
                )
                return int(EvalExitCode.ERROR)
            card_id = existing.card_id
            spec_hash = existing.spec_hash
        else:
            print(
                f"Cannot approve {card_ref!r}: Guidance Card not found in "
                f"{vault_root / 'guidance'}.",
                file=sys.stderr,
            )
            return int(EvalExitCode.ERROR)

        if action is ApprovalAction.APPROVE:
            report = lint_vault(
                vault_root,
                extra_denylist=extra_denylist,
                ignore_pending_approval_for=card_id,
            )
            if not report.ok:
                for violation in report.violations:
                    print(violation.format_diagnostic(), file=sys.stderr)
                print(
                    f"guidevault approve: REFUSED ({len(report.violations)} lint violation(s)); "
                    "state/approvals.jsonl not modified.",
                    file=sys.stderr,
                )
                return int(EvalExitCode.FAIL)

        record = append_approval(
            vault_root,
            card_id=card_id,
            spec_hash=spec_hash,
            approved_by=reviewer,
            action=action,
            note=note,
        )
    except (GuidevaultError, OSError, ValueError) as exc:
        print(f"guidevault {action} failed: {exc}", file=sys.stderr)
        return int(EvalExitCode.ERROR)

    print(
        f"Recorded {record.action} for {record.card_id} "
        f"(spec_hash={record.spec_hash}, by={record.approved_by}, at={record.approved_at_utc})"
    )
    return int(EvalExitCode.PASS)


def _cmd_lint(args: argparse.Namespace) -> int:
    vault_arg: str = args.vault_opt or args.vault_pos or "."
    extra_denylist: list[str] = list(args.denylist or [])
    report = lint_vault(Path(vault_arg), extra_denylist=extra_denylist)
    for warning in report.warnings:
        print(warning.format_diagnostic(), file=sys.stderr)
    if not report.ok:
        for violation in report.violations:
            print(violation.format_diagnostic(), file=sys.stderr)
        print(
            f"guidevault lint: FAIL ({len(report.violations)} violation(s))",
            file=sys.stderr,
        )
        return int(EvalExitCode.FAIL)

    if report.warnings:
        print(
            f"guidevault lint: PASS (0 violations, {len(report.warnings)} warning(s) "
            "across all 5 fail-closed guards)"
        )
    else:
        print("guidevault lint: PASS (0 violations across all 5 fail-closed guards)")
    return int(EvalExitCode.PASS)


def _cmd_trace_review(args: argparse.Namespace) -> int:
    vault_root = Path(args.vault)
    try:
        priority = GuidancePriority(args.priority)
        result = review_invocation_trace(
            vault_root,
            args.invocation_id,
            slug=args.slug,
            target_card_id=args.target_card_id,
            title=args.title,
            domain=args.domain,
            tags=list(args.tag or []),
            prompt_template=args.prompt_template,
            applies_to=args.applies_to,
            priority=priority,
            source_retro=args.source_retro,
            sweep_profile=args.sweep_profile,
            extra_denylist=list(args.denylist or []),
            overwrite=bool(args.overwrite),
        )
    except (GuidevaultError, OSError, ValueError) as exc:
        print(f"guidevault trace review failed: {exc}", file=sys.stderr)
        return int(EvalExitCode.ERROR)

    print(
        f"Generated Review Note {result.review_note_relpath} and static trace HTML "
        f"{result.trace_html_relpath}"
    )
    return int(EvalExitCode.PASS)


def _cmd_compile(args: argparse.Namespace) -> int:
    vault_root = Path(args.vault)
    note_arg: str | None = args.note_path
    card_arg: str | None = args.card
    compile_all: bool = bool(args.compile_all)
    dry_run: bool = bool(args.dry_run)
    sync_hash: bool = bool(args.sync_hash)

    selected_modes = sum(bool(x) for x in (note_arg, card_arg, compile_all))
    if selected_modes != 1:
        print(
            "guidevault compile requires exactly one target: <inbox/slug.md> --dry-run, "
            "--card <card_id>, or --all.",
            file=sys.stderr,
        )
        return int(EvalExitCode.ERROR)

    try:
        if note_arg is not None:
            art = compile_review_note(vault_root, note_arg, dry_run=dry_run)
            print(
                f"Dry-run compiled {art.card_id} "
                f"({len(art.checks.cases)} case(s), "
                f"{len(art.checks.property_invariants)} invariant(s), "
                f"oracle={'yes' if art.checks.dynamic_oracle else 'no'})"
            )
            return int(EvalExitCode.PASS)

        if card_arg is not None:
            art = compile_card_evalset(
                vault_root,
                card_arg,
                sync_hash=sync_hash,
                dry_run=dry_run,
            )
            verb = "Dry-run compiled" if dry_run else "Compiled"
            print(
                f"{verb} {art.card_id} -> {art.evalset_relpath} + {art.checks_relpath} "
                f"({len(art.checks.cases)} case(s))"
            )
            return int(EvalExitCode.PASS)

        arts = compile_all_evalsets(vault_root, sync_hash=sync_hash, dry_run=dry_run)
        verb = "Dry-run compiled" if dry_run else "Compiled"
        print(f"{verb} {len(arts)} evalset(s) in {vault_root}")
        return int(EvalExitCode.PASS)
    except (GuidevaultError, OSError, ValueError) as exc:
        print(f"guidevault compile failed: {exc}", file=sys.stderr)
        return int(EvalExitCode.ERROR)


def _cmd_promote(args: argparse.Namespace) -> int:
    vault_root = Path(args.vault)
    try:
        result = promote_review_note(
            vault_root,
            args.note_path,
            approved_by=args.by,
            note=args.note,
            replace_checks=bool(args.replace_checks),
            extra_denylist=list(args.denylist or []),
        )
    except (GuidevaultError, OSError, ValueError) as exc:
        print(f"guidevault promote failed: {exc}", file=sys.stderr)
        return int(EvalExitCode.ERROR)

    print(
        f"Promoted {result.card_id} (spec_hash={result.card_spec_hash[:12]}...) -> "
        f"{result.card_relpath}, {result.retro_relpath}, {result.evalset_relpath}, "
        f"{result.checks_relpath}; archived note to {result.processed_note_relpath}"
    )
    return int(EvalExitCode.PASS)


def _cmd_eval(args: argparse.Namespace) -> int:
    vault_root = Path(args.vault)
    try:
        pack_options = parse_pack_options(list(args.pack_option or []))
        card_ids: list[str] | None = list(args.card) if args.card else None
        if args.eval_all and card_ids:
            print("Specify either --card or --all, not both.", file=sys.stderr)
            return int(EvalExitCode.ERROR)
        report = evaluate_vault_checks(
            vault_root,
            card_ids=card_ids,
            traces_path=args.traces,
            app_spec=args.app,
            target_spec=args.target,
            pack_options=pack_options,
            output_path=args.output,
            run_id=args.run_id,
        )
    except (GuidevaultError, OSError, ValueError) as exc:
        print(f"guidevault eval failed: {sanitize_trace_text(str(exc))}", file=sys.stderr)
        return int(EvalExitCode.ERROR)

    for res in report.results:
        stream = sys.stdout if res.verdict.value == "PASS" else sys.stderr
        print(
            f"[{res.verdict}] {res.card_id} / {res.eval_id} / {res.check_id} ({res.kind}): "
            f"{res.message}",
            file=stream,
        )

    summary = (
        f"guidevault eval ({report.driver}): "
        f"{report.passed} passed, {report.failed} failed, {report.errored} errored "
        f"(exit={int(report.exit_code)})"
    )
    print(summary, file=sys.stdout if report.exit_code is EvalExitCode.PASS else sys.stderr)
    return int(report.exit_code)


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level guidevault CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="guidevault",
        description="Domain-agnostic Guidance Vault, ADK adapter, and SME eval companion.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the guidevault version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize the canonical 6-folder Guidance Vault layout.",
    )
    init_parser.add_argument(
        "vault",
        nargs="?",
        default=".",
        help="Target Guidance Vault root directory (default: current directory).",
    )
    init_parser.add_argument(
        "--overwrite-rules",
        action="store_true",
        help="Overwrite existing VAULT-RULES.md if present.",
    )

    approve_parser = subparsers.add_parser(
        "approve",
        help="Append an approve Approval Record for a Guidance Card.",
    )
    approve_parser.add_argument("card", help="Guidance Card id or file path.")
    approve_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    approve_parser.add_argument(
        "--by",
        required=True,
        help="Human reviewer identifier.",
    )
    approve_parser.add_argument(
        "--note",
        default="",
        help="Optional reviewer sign-off note.",
    )
    approve_parser.add_argument(
        "--denylist",
        action="append",
        default=[],
        help="Additional clean-room denylist term (repeatable).",
    )

    revoke_parser = subparsers.add_parser(
        "revoke",
        help="Append a revoke Approval Record for a Guidance Card.",
    )
    revoke_parser.add_argument("card", help="Guidance Card id or file path.")
    revoke_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    revoke_parser.add_argument(
        "--by",
        required=True,
        help="Human reviewer identifier.",
    )
    revoke_parser.add_argument(
        "--note",
        default="",
        help="Optional revocation note.",
    )

    lint_parser = subparsers.add_parser(
        "lint",
        help="Run all 5 fail-closed Guidance Vault lint guards.",
    )
    lint_parser.add_argument(
        "vault_pos",
        nargs="?",
        default=None,
        help="Guidance Vault root directory (default: current directory).",
    )
    lint_parser.add_argument(
        "--vault",
        dest="vault_opt",
        default=None,
        help="Guidance Vault root directory (overrides positional argument).",
    )
    lint_parser.add_argument(
        "--denylist",
        action="append",
        default=[],
        help="Additional clean-room denylist term (repeatable).",
    )

    trace_parser = subparsers.add_parser(
        "trace",
        help="Inspect persisted traces and seed Obsidian Review Notes.",
    )
    trace_subparsers = trace_parser.add_subparsers(dest="trace_command", metavar="SUBCOMMAND")
    trace_review_parser = trace_subparsers.add_parser(
        "review",
        help="Seed inbox/<slug>.md and static HTML state/traces/<invocation_id>.html.",
    )
    trace_review_parser.add_argument(
        "invocation_id",
        help="Persisted invocation_id to render and seed.",
    )
    trace_review_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    trace_review_parser.add_argument(
        "--slug",
        default=None,
        help="Output Review Note slug under inbox/<slug>.md.",
    )
    trace_review_parser.add_argument(
        "--target-card-id",
        default=None,
        help="Target Guidance Card id for the Review Note.",
    )
    trace_review_parser.add_argument(
        "--title",
        default=None,
        help="Human title for the Review Note.",
    )
    trace_review_parser.add_argument(
        "--domain",
        default=None,
        help="Domain identifier for the Review Note.",
    )
    trace_review_parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Review Note tag (repeatable).",
    )
    trace_review_parser.add_argument(
        "--prompt-template",
        default=None,
        help="Parametric prompt template using {{param}} placeholders.",
    )
    trace_review_parser.add_argument(
        "--applies-to",
        default="*",
        help="Agent name or glob pattern (default: '*').",
    )
    trace_review_parser.add_argument(
        "--priority",
        default="runbook",
        choices=("policy", "runbook"),
        help="Guidance Card priority tier (default: runbook).",
    )
    trace_review_parser.add_argument(
        "--source-retro",
        default=None,
        help="Optional vault-relative source Incident Retro path or id.",
    )
    trace_review_parser.add_argument(
        "--sweep-profile",
        default=None,
        help="Optional Sweep Profile name.",
    )
    trace_review_parser.add_argument(
        "--denylist",
        action="append",
        default=[],
        help="Additional clean-room redaction term (repeatable).",
    )
    trace_review_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing inbox/<slug>.md file.",
    )

    compile_parser = subparsers.add_parser(
        "compile",
        help="Compile Review Note (dry-run) or recompile evalsets/ without touching approvals.",
    )
    compile_parser.add_argument(
        "note_path",
        nargs="?",
        default=None,
        help="Vault-relative inbox/<slug>.md Review Note (requires --dry-run).",
    )
    compile_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    compile_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and compile in memory without writing files.",
    )
    compile_parser.add_argument(
        "--card",
        default=None,
        help="Recompile evalsets/<card_id>.{evalset,checks}.json for a promoted card.",
    )
    compile_parser.add_argument(
        "--all",
        dest="compile_all",
        action="store_true",
        help="Recompile all evalsets/*.checks.json files in the vault.",
    )
    compile_parser.add_argument(
        "--sync-hash",
        action="store_true",
        help="Update checks.json card_spec_hash to match the latest active Approval Record.",
    )

    promote_parser = subparsers.add_parser(
        "promote",
        help="Human-gated promotion of inbox/<slug>.md into guidance/, retros/ & evalsets/.",
    )
    promote_parser.add_argument(
        "note_path",
        help="Vault-relative inbox/<slug>.md Review Note path.",
    )
    promote_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    promote_parser.add_argument(
        "--by",
        required=True,
        help="Human reviewer identifier.",
    )
    promote_parser.add_argument(
        "--note",
        default="",
        help="Optional reviewer approval note.",
    )
    promote_parser.add_argument(
        "--replace-checks",
        action="store_true",
        help="Replace existing invariants/oracle instead of additive merge.",
    )
    promote_parser.add_argument(
        "--denylist",
        action="append",
        default=[],
        help="Additional clean-room denylist term (repeatable).",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate compiled evalsets/ via --traces, --app, or --target.",
    )
    eval_parser.add_argument(
        "--vault",
        default=".",
        help="Guidance Vault root directory (default: current directory).",
    )
    eval_parser.add_argument(
        "--card",
        action="append",
        default=[],
        help="Guidance Card id to evaluate (repeatable).",
    )
    eval_parser.add_argument(
        "--all",
        dest="eval_all",
        action="store_true",
        help="Evaluate all compiled evalsets/*.checks.json in the vault.",
    )
    eval_parser.add_argument(
        "--traces",
        default=None,
        help="Path to offline JSONL trace file for replay evaluation.",
    )
    eval_parser.add_argument(
        "--app",
        default=None,
        help="ADK App target '<pkg.mod:app>' evaluated via core ADK Runner.",
    )
    eval_parser.add_argument(
        "--target",
        default=None,
        help="Python callable target '<pkg.mod:fn>' evaluated with a core GuidanceRuntime.",
    )
    eval_parser.add_argument(
        "--pack-option",
        action="append",
        default=[],
        help="Domain Pack option in 'key=value' form (repeatable).",
    )
    eval_parser.add_argument(
        "--output",
        default=None,
        help="Vault-fenced path to write JSON evaluation report.",
    )
    eval_parser.add_argument(
        "--run-id",
        default=None,
        help="Run identifier; writes report to state/reports/<run_id>.json if --output omitted.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the guidevault CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version:
        print(f"guidevault {__version__}")
        return int(EvalExitCode.PASS)

    command: str | None = args.command
    if command is None:
        parser.print_help()
        return int(EvalExitCode.PASS)

    if command == "init":
        return _cmd_init(args)
    if command == "approve":
        return _cmd_approve_or_revoke(args, action=ApprovalAction.APPROVE)
    if command == "revoke":
        return _cmd_approve_or_revoke(args, action=ApprovalAction.REVOKE)
    if command == "lint":
        return _cmd_lint(args)
    if command == "trace":
        trace_cmd: str | None = getattr(args, "trace_command", None)
        if trace_cmd == "review":
            return _cmd_trace_review(args)
        print("Usage: guidevault trace review <invocation_id> [--vault <path>]", file=sys.stderr)
        return int(EvalExitCode.ERROR)
    if command == "compile":
        return _cmd_compile(args)
    if command == "promote":
        return _cmd_promote(args)
    if command == "eval":
        return _cmd_eval(args)

    print(f"Unknown guidevault command: {command!r}", file=sys.stderr)
    return int(EvalExitCode.ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
