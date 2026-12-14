"""End-to-end verification and failure-case demo script across Task 1, Task 2, and Task 3."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent


async def wait_for_health(url: str, name: str, timeout: float = 20.0) -> dict:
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
    print("Health checks passed:")
    print("  Task 1:", h1)
    print("  Task 2:", h2)
    print("  Task 3:", h3)

    async with httpx.AsyncClient(timeout=30.0) as client:
        ui_resp = await client.get(ui)
        assert ui_resp.status_code == 200
        print("Unified UI reachable:", ui_resp.status_code, f"({len(ui_resp.text)} bytes)")

        # Failure case 1: Abstention + human escalation on completely unknown topic
        miss = await client.post(
            f"{t1}/query",
            json={"question": "xyzzy_quantum_escrow_999"},
        )
        miss_data = miss.json()
        print("Task 1 Failure/Abstention Case:", miss_data["status"], "escalation_id=", miss_data.get("escalation_id"))
        if miss_data["status"] == "insufficient_evidence":
            assert miss_data["needs_human"] is True
            assert miss_data["escalation_id"] is not None
        else:
            assert not h1.get("claude_configured")
            assert miss_data["status"] == "error"

        # Task 2 dataset & autonomy check
        ds = (await client.get(f"{t2}/dataset")).json()
        aut = (await client.get(f"{t2}/autonomy/status")).json()
        print(f"Task 2 Dataset: {len(ds)} emails | Autonomy categories: {len(aut)}")
        assert len(ds) == 50

        # Task 3 samples & health check
        samples = (await client.get(f"{t3}/transcripts/samples")).json()
        print(f"Task 3 Sample Transcripts: {[s['filename'] for s in samples]}")
        assert len(samples) >= 3

        if h1.get("claude_configured"):
            ans = await client.post(
                f"{t1}/query",
                json={"question": "How do I manage website settings or menus?"},
            )
            print("Task 1 Live Claude Query:", ans.json()["status"], "sources=", len(ans.json()["sources"]))
        else:
            # Verify Task 1 returns explicit error (not fake AI output) when ANTHROPIC_API_KEY is missing
            no_key = await client.post(
                f"{t1}/query",
                json={"question": "How do I manage website settings or menus?"},
            )
            print("Task 1 Missing-Key Behavior:", no_key.json()["status"], "|", no_key.json()["answer"][:75])
            assert no_key.json()["status"] == "error"


def main() -> None:
    proc = subprocess.Popen([sys.executable, str(ROOT / "run.py")], cwd=str(ROOT))
    try:
        asyncio.run(run_smoke())
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
