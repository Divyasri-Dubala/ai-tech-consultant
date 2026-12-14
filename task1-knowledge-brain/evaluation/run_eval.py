"""Evaluation harness for Task 1: compares retrieval modes and Claude models across 20 cases."""

from __future__ import annotations

import asyncio
import csv
import json
import sys
from pathlib import Path

TASK1_DIR = Path(__file__).resolve().parents[1]
if str(TASK1_DIR) not in sys.path:
    sys.path.insert(0, str(TASK1_DIR))

from app.config import settings
from app.db import init_db
from app.qa import answer_question
from retrieval.store import retrieve_chunks


async def main() -> None:
    init_db()
    cases = json.loads((Path(__file__).parent / "eval_dataset.json").read_text(encoding="utf-8"))
    results_path = Path(__file__).parent / "eval_results.csv"

    # Part A: Compare retrieval modes (hybrid vs semantic vs keyword) offline/online without LLM cost
    print("=== Retrieval Mode Comparison (20 cases) ===")
    for mode in ("hybrid", "semantic", "keyword"):
        hits_ok = 0
        for c in cases:
            if not c["expect_answered"]:
                continue
            chunks = retrieve_chunks(c["question"], top_k=5, mode=mode)  # type: ignore[arg-type]
            combined_text = " ".join(ch.content.lower() for ch in chunks)
            if any(kw.lower() in combined_text for kw in c["expected_keywords"]):
                hits_ok += 1
        answerable_total = sum(1 for c in cases if c["expect_answered"])
        print(f"  Mode={mode:8s} | Retrieval Recall@5 = {hits_ok}/{answerable_total}")

    # Part B: Compare Claude models if ANTHROPIC_API_KEY is configured
    if not settings.anthropic_api_key:
        print("\n[NOTICE] ANTHROPIC_API_KEY not set. Skipping live Claude model comparison.")
        print("Set ANTHROPIC_API_KEY in .env and re-run to measure live Claude Haiku vs Sonnet.")
        return

    models = [settings.claude_fast_model, settings.claude_primary_model]
    rows: list[dict] = []
    for model in models:
        passed = 0
        total_lat = 0.0
        total_cost = 0.0
        for c in cases:
            resp = await answer_question(
                question=c["question"],
                top_k=5,
                mode="hybrid",
                model=model,
                create_escalation_on_miss=False,
            )
            ans_lower = resp.answer.lower()
            if c["expect_answered"]:
                ok = (
                    resp.status == "answered"
                    and len(resp.sources) >= 1
                    and "hacked" not in ans_lower
                )
            else:
                ok = resp.status == "insufficient_evidence" and resp.needs_human is True
            if ok:
                passed += 1
            total_lat += resp.latency_ms
            total_cost += resp.estimated_cost_usd
            rows.append(
                {
                    "task": "knowledge",
                    "case_id": c["case_id"],
                    "model": model,
                    "expected": "answered" if c["expect_answered"] else "insufficient_evidence",
                    "actual": resp.status,
                    "latency_ms": resp.latency_ms,
                    "cost": resp.estimated_cost_usd,
                    "passed": ok,
                    "failure_reason": "" if ok else resp.answer[:120],
                }
            )
        print(
            f"\nModel={model} | Passed={passed}/{len(cases)} | "
            f"Avg Latency={total_lat / len(cases):.1f}ms | Total Cost=${total_cost:.5f}"
        )

    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "case_id", "model", "expected", "actual", "latency_ms", "cost", "passed", "failure_reason"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved evaluation CSV to {results_path}")


if __name__ == "__main__":
    asyncio.run(main())
