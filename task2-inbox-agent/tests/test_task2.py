"""Unit and integration tests for Task 2: Inbox Agent (including 20-streak autonomy rule)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TASK2_DIR = Path(__file__).resolve().parents[1]
if str(TASK2_DIR) not in sys.path:
    sys.path.insert(0, str(TASK2_DIR))

from app.db import db_session, init_db
from app.learning import (
    get_autonomy_statuses,
    record_review_decision,
    texts_match_unchanged,
    toggle_category_autonomy,
)
from app.main import app
from app.schemas import EmailCategory, ReviewDecisionRequest


def test_dataset_has_50_realistic_emails() -> None:
    dataset_path = TASK2_DIR / "data" / "emails_dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert len(data) == 50
    categories = {item["expected_category"] for item in data}
    assert len(categories) == 7


def test_20_consecutive_approval_rule_and_safeguards(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test_inbox.db")
    init_db(db_file)

    # Seed 21 how_to emails/drafts and test exact streak counting + reset + safety restriction
    for i in range(20):
        eid = f"EM-T{i:02d}"
        did = f"DRF-T{i:02d}"
        with db_session(db_file) as conn:
            conn.execute(
                "INSERT INTO emails (id, sender_name, sender_email, subject, body, created_at) VALUES (?, 'User', 'u@x.com', 'How to', 'Body', '2026-01-01')",
                (eid,),
            )
            conn.execute(
                """
                INSERT INTO drafts (id, email_id, category, urgency, risk_level, summary, suggested_reply,
                    knowledge_status, prompt_version, model_used, created_at)
                VALUES (?, ?, 'how_to', 'low', 'low', 'Summary', 'Step 1: Open Design Settings.', 'answered', 'inbox-draft-v1', 'claude-3-5-sonnet-latest', '2026-01-01')
                """,
                (did, eid),
            )
        res = record_review_decision(
            eid,
            ReviewDecisionRequest(action="approve", final_reply="Step 1: Open Design Settings.  "),
            db_path=db_file,
        )
        assert res.was_edited is False
        assert res.consecutive_unchanged == i + 1
        assert res.autonomy_eligible is (i + 1 >= 20)

    # Enabling autonomy succeeds after 20 unchanged approvals
    toggled = toggle_category_autonomy("how_to", True, db_path=db_file)
    assert toggled.autonomy_enabled is True

    # Safety-restricted category (refund_cancellation) can NEVER enable autonomy
    with pytest.raises(ValueError):
        toggle_category_autonomy("refund_cancellation", True, db_path=db_file)

    # An edit immediately resets streak and revokes autonomy
    with db_session(db_file) as conn:
        conn.execute(
            "INSERT INTO emails (id, sender_name, sender_email, subject, body, created_at) VALUES ('EM-EDIT', 'U', 'u@x.com', 'S', 'B', '2026-01-02')"
        )
        conn.execute(
            """
            INSERT INTO drafts (id, email_id, category, urgency, risk_level, summary, suggested_reply,
                knowledge_status, prompt_version, model_used, created_at)
            VALUES ('DRF-EDIT', 'EM-EDIT', 'how_to', 'low', 'low', 'S', 'Original draft', 'answered', 'inbox-draft-v1', 'claude-3-5-sonnet-latest', '2026-01-02')
            """
        )
    edit_res = record_review_decision(
        "EM-EDIT",
        ReviewDecisionRequest(action="edit_and_send", final_reply="Shortened reply.", correction_reason="Too wordy"),
        db_path=db_file,
    )
    assert edit_res.was_edited is True
    assert edit_res.consecutive_unchanged == 0
    assert edit_res.autonomy_eligible is False

    statuses = {s.category: s for s in get_autonomy_statuses(db_file)}
    assert statuses[EmailCategory.HOW_TO].autonomy_enabled is False


def test_texts_match_unchanged() -> None:
    assert texts_match_unchanged("Hello\r\nWorld  ", "Hello\nWorld")
    assert not texts_match_unchanged("Hello World", "Hello Customer")


def test_api_health_and_dataset(tmp_path: Path, monkeypatch) -> None:
    db_file = str(tmp_path / "test_api_inbox.db")
    monkeypatch.setattr("app.config.settings.db_path", db_file)
    monkeypatch.setattr("app.db.settings.db_path", db_file)
    init_db(db_file)

    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["service"] == "task2-inbox-agent"

    ds_res = client.get("/dataset")
    assert ds_res.status_code == 200
    assert len(ds_res.json()) == 50
