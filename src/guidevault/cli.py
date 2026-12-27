"""Thin argparse CLI skeleton for guidevault."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from guidevault import __version__
from guidevault.models import EvalExitCode

_MILESTONE_REFERENCES: dict[str, str] = {
    "lint": "issue #1 (M1 / T4: Guidance Vault & lint guards)",
    "approve": "issue #1 (M1 / T4: Approval Record ledger)",
    "revoke": "issue #1 (M1 / T4: Approval Record revocation)",
    "trace": "issue #2 (M2 / T5: trace capture & Review Note seeder)",
    "compile": "issue #3 (M3 / T6: Review Note compiler)",
    "promote": "issue #3 (M3 / T6: human-gated Review Note promotion)",
    "eval": "issues #3 and #4 (M3 / T6 & M4 / T7: check & Domain Pack evaluator)",
}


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
    for command, milestone in _MILESTONE_REFERENCES.items():
        subparsers.add_parser(command, help=f"Scheduled in {milestone}.")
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

    milestone = _MILESTONE_REFERENCES[command]
    print(
        f"guidevault {command!r} is not implemented in the v0.1.0 bootstrap skeleton; "
        f"tracked in {milestone}.",
        file=sys.stderr,
    )
    return int(EvalExitCode.ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
