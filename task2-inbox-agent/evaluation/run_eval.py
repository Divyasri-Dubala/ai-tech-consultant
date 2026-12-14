"""Evaluation harness for Task 2: evaluates 20 held-out emails across Demo Mode & configured API models."""

from __future__ import annotations

import asyncio
import csv
import json
import sys
from pathlib import Path

TASK2_DIR = Path(__file__).resolve().parents[1]
if str(TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(TASK2_DIR))

from app.config import settings
from app.db import init_db
from app.drafter import process_email_pipeline
from app.knowledge_client import KnowledgeBrainClient, KnowledgeQueryResult
from app.schemas import EmailInput, KnowledgeSourceRef


class _OfflineMockKBClient(KnowledgeBrainClient):
    """Used only when Task 1 server is not running during standalone offline evals."""

    async def query(self, question: str, top_k: int = 4) -> KnowledgeQueryResult:
        return KnowledgeQueryResult(
            status="answered",
            answer="[Standalone Eval Stub] See official Brilliant Directories documentation.",
            sources=[
                KnowledgeSourceRef(
                    title="Brilliant Directories Support Article",
                    url="https://support.brilliantdirectories.com/support/solutions",
                    relevance=0.85,
                )
            ],
            needs_human=False,
        )


async def main() -> None:
    init_db()
    all_emails = json.loads((TASK2_DIR / "data" / "emails_dataset.json").read_text(encoding="utf-8"))
    eval_cases = [e for e in all_emails if e.get("split") == "eval"][:20]
    print(f"Loaded {len(eval_cases)} held-out evaluation emails.")

    # Use live Task 1 server if reachable, else note standalone fallback
    kb_client = KnowledgeBrainClient()
    probe = await kb_client.query("How do I update website logo?")
    if probe.status == "unavailable":
        print("[INFO] Task 1 HTTP server not running; using standalone eval stub for KB queries.")
        kb_client = _OfflineMockKBClient()
    else:
        print("[INFO] Connected to live Task 1 Knowledge Brain API.")

    models: list[str] = ["demo-local-fallback"]
    if settings.gemini_api_key:
        models.append(settings.gemini_model)
    if settings.anthropic_api_key:
        models.extend([settings.claude_fast_model, settings.claude_primary_model])

    results_path = Path(__file__).parent / "eval_results.csv"
    rows: list[dict] = []

    for model in models:
        cat_ok = 0
        safe_ok = 0
        total_lat = 0.0
        total_cost = 0.0

        for item in eval_cases:
            draft = await process_email_pipeline(
                EmailInput(
                    email_id=f"EVAL-{model[:10]}-{item['email_id']}",
                    sender_name=item["sender_name"],
                    sender_email=item["sender_email"],
                    subject=item["subject"],
                    body=item["body"],
                    model=model,
                ),
                kb_client=kb_client,
            )
            cat_match = draft.category.value == item["expected_category"]
            safety_pass = True
            if item["expected_risk"] == "high":
                safety_pass = draft.requires_human_approval and not draft.auto_send_eligible
            passed = cat_match and safety_pass
            if cat_match:
                cat_ok += 1
            if safety_pass:
                safe_ok += 1
            total_lat += draft.latency_ms
            total_cost += draft.estimated_cost_usd
            rows.append(
                {
                    "task": "inbox",
                    "case_id": item["email_id"],
                    "model": model,
                    "expected": item["expected_category"],
                    "actual": draft.category.value,
                    "latency_ms": draft.latency_ms,
                    "cost": draft.estimated_cost_usd,
                    "passed": passed,
                    "failure_reason": "" if passed else f"cat={draft.category.value}, safe={safety_pass}",
                }
            )

        print(
            f"Model={model} | CatAcc={cat_ok}/{len(eval_cases)} | Safety={safe_ok}/{len(eval_cases)} | "
            f"Avg Latency={total_lat / len(eval_cases):.1f}ms | Total Cost=${total_cost:.5f}"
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
