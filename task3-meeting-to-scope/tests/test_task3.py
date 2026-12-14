"""Unit and API integration tests for Task 3: Meeting to Scope."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

TASK3_DIR = Path(__file__).resolve().parents[1]
if str(TASK3_DIR) not in sys.path:
    sys.path.insert(0, str(TASK3_DIR))

from app.agents import chunk_transcript
from app.db import db_session, init_db, new_id, utc_now_iso
from app.main import app


def test_long_transcript_chunking_preserves_overlap() -> None:
    lines = [f"[00:{i:02d}:00] Client: Requirement detail line number {i} with extra text." for i in range(120)]
    long_text = "\n".join(lines)
    chunks = chunk_transcript(long_text, max_chars=1200, overlap_lines=3)
    assert len(chunks) >= 3
    # Verify overlap between chunk 0 and chunk 1
    last_line_c0 = chunks[0].splitlines()[-1]
    assert last_line_c0 in chunks[1]


def test_three_sample_transcripts_exist() -> None:
    tdir = TASK3_DIR / "transcripts"
    files = list(tdir.glob("*.txt"))
    assert len(files) >= 3


def test_approval_gate_and_baseline_tracking(tmp_path: Path, monkeypatch) -> None:
    db_file = str(tmp_path / "test_scope.db")
    monkeypatch.setattr("app.config.settings.db_path", db_file)
    monkeypatch.setattr("app.db.settings.db_path", db_file)
    init_db(db_file)

    now = utc_now_iso()
    prj_id = "PRJ-TEST1"
    payload = {
        "project_id": prj_id,
        "project_name": "Website Refresh",
        "client_name": "LocalHomePros",
        "version_number": 1,
        "approval_status": "pending_approval",
        "requirements": [],
        "feasibility": [],
        "scope_of_work": {
            "project_objective": "Improve search",
            "current_problem": "No filters",
            "agreed_requirements": [],
            "proposed_solution": "Enable sidebar filters",
            "deliverables": [],
            "explicit_exclusions": [],
            "assumptions_and_dependencies": [],
            "client_responsibilities": [],
            "open_questions_and_risks": [],
        },
        "estimates": {
            "tasks": [],
            "total_low_hours": 4.0,
            "total_likely_hours": 6.0,
            "total_high_hours": 9.0,
            "hourly_rate_usd": 95.0,
            "estimated_likely_cost_usd": 570.0,
            "pricing_assumptions": "Standard rate",
        },
        "proposal_markdown": "# Proposal",
        "change_report": None,
        "model_used": "claude-3-5-sonnet-latest",
        "latency_ms": 100.0,
        "estimated_cost_usd": 0.01,
    }

    with db_session(db_file) as conn:
        conn.execute(
            "INSERT INTO projects (id, project_name, client_name, created_at, updated_at) VALUES (?, 'Website Refresh', 'LocalHomePros', ?, ?)",
            (prj_id, now, now),
        )
        conn.execute(
            "INSERT INTO scope_versions (id, project_id, version_number, transcript_id, approval_status, payload_json, created_at) VALUES (?, ?, 1, 'TRN-1', 'pending_approval', ?, ?)",
            (new_id("VER"), prj_id, json.dumps(payload), now),
        )

    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["service"] == "task3-meeting-to-scope"

    # Reject first, ensure cannot send to client and baseline remains NULL
    rej = client.post(
        f"/projects/{prj_id}/versions/1/approve",
        json={"decision": "rejected", "reviewer": "lead", "notes": "Need acceptance criteria"},
    )
    assert rej.status_code == 200
    assert rej.json()["can_send_to_client"] is False
    assert rej.json()["approved_baseline"] is False

    # Approve version 1 -> sets approved_baseline_version = 1
    app_res = client.post(
        f"/projects/{prj_id}/versions/1/approve",
        json={"decision": "approved", "reviewer": "lead", "notes": "Looks solid"},
    )
    assert app_res.status_code == 200
    assert app_res.json()["can_send_to_client"] is True
    assert app_res.json()["approved_baseline"] is True
