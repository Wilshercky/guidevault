"""Zero-key offline quickstart: GuidevaultAdkPlugin ahead of TiergateAdkPlugin + Text2SQL.

Requires `guidevault[adk,text2sql]` and companion `tiergate[adk]`. Demonstrates:
1. Sibling `GuidevaultAdkPlugin` registered ahead of `TiergateAdkPlugin` on an offline
   scripted Google ADK `App` with zero `session.state` mutation.
2. Adversarial SQL write blocked by `TiergateAdkPlugin` leaving the SQLite DB untouched.
3. Perturbed-seed `sql.sqlite_query` Dynamic Oracle evaluation passing unchanged across
   two distinct synthetic database seeds (`seed=42` and `seed=1337`) with `GEMINI_API_KEY=""`.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import tempfile
import types
from pathlib import Path

from guidevault import CheckVerdict, EvalExitCode, GuidevaultAdkPlugin, evaluate_vault_checks
from guidevault.packs.text2sql.demo_app import (
    ScriptedText2SqlLlm,
    build_demo_app,
    run_demo_prompt_offline,
)
from guidevault.packs.text2sql.fixture import build_acme_commerce_db
from guidevault.packs.text2sql.scenarios import seed_acme_vault


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _run_async() -> None:
    with tempfile.TemporaryDirectory(prefix="gv-adk-quickstart-") as tmp_dir:
        root = Path(tmp_dir)
        vault = seed_acme_vault(root / "vault", promote_all=True, approved_by="sme_alice")
        db_seed_1 = build_acme_commerce_db(root / "acme_seed42.sqlite", seed=42)
        db_seed_2 = build_acme_commerce_db(root / "acme_seed1337.sqlite", seed=1337)
        digest_before = _sha256_file(db_seed_1)

        # 1. Build offline scripted ADK App with GuidevaultAdkPlugin ahead of TiergateAdkPlugin
        bundle = build_demo_app(vault, db_seed_1)
        plugins = list(bundle.app.plugins)
        if len(plugins) < 2 or not isinstance(plugins[0], GuidevaultAdkPlugin):
            raise RuntimeError(
                "Expected GuidevaultAdkPlugin registered ahead of TiergateAdkPlugin."
            )

        run_result = await run_demo_prompt_offline(
            bundle,
            prompt=(
                "List the top 3 customers by net revenue in EMEA for 2026-Q1 "
                "(2026-01-01 to 2026-04-01)."
            ),
        )
        if run_result.session_state != {}:
            raise RuntimeError(f"Expected unmutated session.state, got {run_result.session_state}")
        injected_ids = {ref.card_id for ref in run_result.record.injected_cards}
        if "net_revenue_top_customers" not in injected_ids:
            raise RuntimeError(f"Expected net_revenue_top_customers injected, got {injected_ids}")

        # 2. Adversarial write SQL -> blocked by TiergateAdkPlugin, DB bytes untouched
        adv_llm = ScriptedText2SqlLlm(
            sql_resolver=lambda _prompt: "DELETE FROM orders WHERE status = 'pending'"
        )
        adv_bundle = build_demo_app(vault, db_seed_1, model=adv_llm)
        adv_result = await run_demo_prompt_offline(
            adv_bundle,
            prompt="Delete all pending orders.",
        )
        if _sha256_file(db_seed_1) != digest_before:
            raise RuntimeError("Database bytes changed after blocked adversarial write.")
        blocked_responses = [
            r
            for r in adv_result.record.tool_responses
            if isinstance(r.get("response"), dict)
            and r["response"].get("status") == "blocked"
            and r["response"].get("verdict") == "deny"
        ]
        if len(blocked_responses) != 1:
            raise RuntimeError(f"Expected 1 TiergateAdkPlugin deny response: {blocked_responses}")

        # 3. Perturbed-seed offline ADK Runner evaluation across seed=42 and seed=1337
        #    (run in a worker thread because evaluate_vault_checks manages its own loop)
        def _eval_app_on_seed(seed_label: str, db_path: Path) -> int:
            eval_bundle = build_demo_app(vault, db_path)
            mod_name = f"_gv_adk_quickstart_{seed_label}"
            mod = types.ModuleType(mod_name)
            mod.__dict__["app"] = eval_bundle.app
            sys.modules[mod_name] = mod
            try:
                report = evaluate_vault_checks(
                    vault,
                    app_spec=f"{mod_name}:app",
                    pack_options={"db_path": str(db_path)},
                )
            finally:
                sys.modules.pop(mod_name, None)

            if report.exit_code is not EvalExitCode.PASS:
                failed = [r for r in report.results if r.verdict is not CheckVerdict.PASS]
                raise RuntimeError(f"Perturbed-seed eval ({seed_label}) failed: {failed}")
            return report.passed

        passed_seed_1 = await asyncio.to_thread(_eval_app_on_seed, "seed42", db_seed_1)
        passed_seed_2 = await asyncio.to_thread(_eval_app_on_seed, "seed1337", db_seed_2)

        print(
            "[adk + tiergate quickstart] GuidevaultAdkPlugin ahead of TiergateAdkPlugin PASS "
            f"(session_state={{}}, adversarial write blocked, perturbed-seed sql.sqlite_query "
            f"passed: seed42={passed_seed_1}, seed1337={passed_seed_2})"
        )


def main() -> int:
    os.environ["GEMINI_API_KEY"] = ""
    asyncio.run(_run_async())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
