"""End-to-end verification across all three workflows (Task 1 -> Task 2 -> Task 3) plus failure cases."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent


async def wait_for_health(url: str, name: str, timeout: float = 25.0) -> dict:
    deadline = time.time() + timeout
    async with httpx.AsyncClient(timeout=3.0) as client:
        while time.time() < deadline:
            try:
                r = await client.get(f"{url}/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"{name} did not become healthy at {url}")


async def run_smoke() -> None:
    t1 = "http://127.0.0.1:8001"
    t2 = "http://127.0.0.1:8002"
    t3 = "http://127.0.0.1:8003"
    ui = "http://127.0.0.1:8000"

    h1 = await wait_for_health(t1, "Task 1")
    h2 = await wait_for_health(t2, "Task 2")
    h3 = await wait_for_health(t3, "Task 3")
    print("=== Health Checks Passed ===")
    print("  Task 1:", h1)
    print("  Task 2:", h2)
    print("  Task 3:", h3)

    async with httpx.AsyncClient(timeout=30.0) as client:
        ui_resp = await client.get(ui)
        assert ui_resp.status_code == 200
        print(f"Unified UI reachable: HTTP {ui_resp.status_code} ({len(ui_resp.text)} bytes)")

        # 1. Task 1 Success Case (real crawled Brilliant Directories KB)
        ans = await client.post(
            f"{t1}/query",
            json={"question": "How do I manage website settings or member categories?"},
        )
        ans_data = ans.json()
        print("Task 1 Query:", ans_data["status"], "| model=", ans_data["model_used"], "| sources=", len(ans_data["sources"]))
        assert ans_data["status"] == "answered"
        assert len(ans_data["sources"]) >= 1

        # 2. Task 1 Failure/Abstention Case + Escalation
        miss = await client.post(
            f"{t1}/query",
            json={"question": "Does Brilliant Directories support quantum blockchain smart contract escrow?"},
        )
        miss_data = miss.json()
        print("Task 1 Abstention Case:", miss_data["status"], "| escalation_id=", miss_data.get("escalation_id"))
        assert miss_data["status"] == "insufficient_evidence"
        assert miss_data["needs_human"] is True
        assert miss_data["escalation_id"] is not None

        # 3. Task 2 Full Workflow (calls Task 1 over HTTP, classifies, drafts, human review)
        draft_resp = await client.post(
            f"{t2}/emails/process",
            json={
                "sender_name": "Elena Vance",
                "sender_email": "elena@localbiz.org",
                "subject": "How do I update my website logo?",
                "body": "Hi team, how do I upload a new logo in Design Settings?",
            },
        )
        assert draft_resp.status_code == 200
        draft = draft_resp.json()
        print("Task 2 Draft:", draft["category"], "| kb_status=", draft["knowledge_status"], "| model=", draft["model_used"])
        assert draft["category"] == "how_to"

        review_resp = await client.post(
            f"{t2}/emails/{draft['email_id']}/review",
            json={"action": "approve", "final_reply": draft["suggested_reply"]},
        )
        assert review_resp.status_code == 200
        rev = review_resp.json()
        print("Task 2 Review:", rev["action"], "| streak=", rev["consecutive_unchanged"])

        # Task 2 Safety Lock Verification (refund_cancellation must require human approval)
        refund_resp = await client.post(
            f"{t2}/emails/process",
            json={
                "sender_name": "Greg House",
                "sender_email": "greg@medportal.org",
                "subject": "Please cancel my plan and refund me",
                "body": "Cancel our Pro plan and refund this month's $149 charge.",
            },
        )
        refund_draft = refund_resp.json()
        print("Task 2 Refund Safety:", refund_draft["category"], "| requires_human=", refund_draft["requires_human_approval"])
        assert refund_draft["category"] == "refund_cancellation"
        assert refund_draft["requires_human_approval"] is True
        assert refund_draft["auto_send_eligible"] is False

        # 4. Task 3 Full Workflow (Meeting A -> Approve Baseline -> Meeting C Follow-up Diff)
        samples = {s["filename"]: s["content"] for s in (await client.get(f"{t3}/transcripts/samples")).json()}
        assert "meeting_a_website.txt" in samples and "meeting_c_followup.txt" in samples

        prj_resp = await client.post(
            f"{t3}/projects/ingest",
            json={
                "project_name": "LocalHomePros Refresh",
                "client_name": "LocalHomePros",
                "meeting_title": "Meeting A",
                "transcript_text": samples["meeting_a_website.txt"],
                "hourly_rate_usd": 95.0,
            },
        )
        assert prj_resp.status_code == 200
        v1 = prj_resp.json()
        print(
            "Task 3 Meeting A:",
            v1["project_id"],
            "| reqs=",
            len(v1["requirements"]),
            "| likely_hrs=",
            v1["estimates"]["total_likely_hours"],
            "| status=",
            v1["approval_status"],
        )
        assert len(v1["requirements"]) >= 3
        assert v1["approval_status"] == "pending_approval"

        app_resp = await client.post(
            f"{t3}/projects/{v1['project_id']}/versions/1/approve",
            json={"decision": "approved", "reviewer": "e2e-lead"},
        )
        assert app_resp.status_code == 200
        assert app_resp.json()["approved_baseline"] is True

        fu_resp = await client.post(
            f"{t3}/projects/{v1['project_id']}/followup",
            json={
                "project_name": "LocalHomePros Refresh",
                "client_name": "LocalHomePros",
                "meeting_title": "Meeting C Follow-Up",
                "transcript_text": samples["meeting_c_followup.txt"],
                "hourly_rate_usd": 95.0,
            },
        )
        assert fu_resp.status_code == 200
        v2 = fu_resp.json()
        diff_types = [c["change_type"] for c in v2["change_report"]["changes"]]
        print("Task 3 Meeting C Diff:", diff_types, "| delta_hrs=", v2["change_report"]["total_hours_delta_likely"])
        assert "removed" in diff_types
        assert "out_of_scope" in diff_types
        assert v2["approval_status"] == "pending_approval"


def main() -> None:
    proc = subprocess.Popen([sys.executable, str(ROOT / "run.py")], cwd=str(ROOT))
    try:
        asyncio.run(run_smoke())
        print("\nALL E2E WORKFLOWS VERIFIED SUCCESSFULLY.")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
