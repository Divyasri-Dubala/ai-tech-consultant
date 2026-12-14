"""Evaluation harness for Task 3: evaluates 20 scope extraction cases across Demo Mode & configured API models."""

from __future__ import annotations

import asyncio
import csv
import json
import sys
import time
from pathlib import Path

TASK3_DIR = Path(__file__).resolve().parents[1]
if str(TASK3_DIR) not in sys.path:
    sys.path.insert(0, str(TASK3_DIR))

from app.agents import run_transcript_analyst
from app.config import settings
from app.db import init_db


async def main() -> None:
    init_db()
    cases = json.loads((Path(__file__).parent / "eval_dataset.json").read_text(encoding="utf-8"))
    results_path = Path(__file__).parent / "eval_results.csv"

    models: list[str] = ["demo-local-agents"]
    if settings.gemini_api_key:
        models.append(settings.gemini_model)
    if settings.anthropic_api_key:
        models.extend([settings.claude_fast_model, settings.claude_primary_model])

    rows: list[dict] = []
    for model in models:
        passed = 0
        total_lat = 0.0
        total_cost = 0.0
        for c in cases:
            t0 = time.perf_counter()
            reqs, cost = await run_transcript_analyst(c["transcript_snippet"], model=model)
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            blob = " ".join(f"{r.title} {r.description}".lower() for r in reqs)
            kw_ok = any(kw in blob for kw in c["expected_keywords"])
            ok = len(reqs) >= c["expected_min_reqs"] and kw_ok
            if ok:
                passed += 1
            total_lat += lat
            total_cost += cost
            rows.append(
                {
                    "task": "scope",
                    "case_id": c["case_id"],
                    "model": model,
                    "expected": f">={c['expected_min_reqs']} reqs",
                    "actual": f"{len(reqs)} reqs",
                    "latency_ms": lat,
                    "cost": cost,
                    "passed": ok,
                    "failure_reason": "" if ok else blob[:100],
                }
            )
        print(
            f"Model={model} | Passed={passed}/{len(cases)} | "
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
