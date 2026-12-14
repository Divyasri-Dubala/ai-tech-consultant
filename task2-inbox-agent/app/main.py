"""FastAPI application for Task 2: Inbox Agent."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import db_session, init_db
from app.drafter import process_email_pipeline
from app.learning import (
    create_prompt_version,
    get_autonomy_statuses,
    record_review_decision,
    toggle_category_autonomy,
)
from app.schemas import (
    CategoryAutonomyStatus,
    DraftOutput,
    EmailInput,
    PromptVersionRecord,
    ReviewDecisionRequest,
    ReviewDecisionResponse,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AI Tech Consultant — Task 2: Inbox Agent API",
    description="Customer email classification, Knowledge Brain grounding, human review, and 20-streak autonomy.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    with db_session() as conn:
        emails_count = conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]
        drafts_count = conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
        fb_count = conn.execute("SELECT COUNT(*) FROM feedback_records").fetchone()[0]
    provider = settings.active_provider()
    return {
        "status": "ok",
        "service": "task2-inbox-agent",
        "emails_processed": emails_count,
        "drafts_generated": drafts_count,
        "feedback_records": fb_count,
        "knowledge_api_url": settings.knowledge_api_url,
        "active_provider": provider,
        "demo_mode": provider == "demo",
        "claude_configured": bool(settings.anthropic_api_key),
        "gemini_configured": bool(settings.gemini_api_key),
    }


@app.get("/dataset")
async def load_sample_dataset(split: str | None = None) -> list[dict]:
    path = Path(settings.dataset_path)
    if not path.exists():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))
    if split:
        items = [i for i in items if i.get("split") == split]
    return items


@app.post("/emails/process", response_model=DraftOutput)
async def process_email(email: EmailInput) -> DraftOutput:
    try:
        return await process_email_pipeline(email)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/emails")
async def list_emails(limit: int = 50) -> list[dict]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT e.*, d.id AS draft_id, d.category, d.urgency, d.risk_level,
                   d.summary, d.suggested_reply, d.sources_json, d.knowledge_status,
                   d.requires_human_approval, d.auto_send_eligible, d.status AS draft_status,
                   d.prompt_version, d.model_used
            FROM emails e
            LEFT JOIN drafts d ON d.email_id = e.id
            ORDER BY e.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        results = []
        for r in rows:
            item = dict(r)
            item["sources"] = json.loads(item.pop("sources_json") or "[]")
            results.append(item)
        return results


@app.post("/emails/{email_id}/review", response_model=ReviewDecisionResponse)
async def review_email(email_id: str, req: ReviewDecisionRequest) -> ReviewDecisionResponse:
    try:
        return record_review_decision(email_id, req)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/autonomy/status", response_model=list[CategoryAutonomyStatus])
async def autonomy_status() -> list[CategoryAutonomyStatus]:
    return get_autonomy_statuses()


@app.post("/autonomy/{category}/toggle", response_model=CategoryAutonomyStatus)
async def autonomy_toggle(category: str, enable: bool = True) -> CategoryAutonomyStatus:
    try:
        return toggle_category_autonomy(category, enable)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/feedback")
async def list_feedback(limit: int = 50) -> list[dict]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM feedback_records ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


@app.get("/prompts", response_model=list[PromptVersionRecord])
async def list_prompts() -> list[PromptVersionRecord]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM prompt_versions ORDER BY created_at DESC").fetchall()
    return [
        PromptVersionRecord(
            version=r["version"],
            system_instruction=r["system_instruction"],
            notes=r["notes"],
            is_active=bool(r["is_active"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]


@app.post("/prompts", response_model=PromptVersionRecord)
async def add_or_activate_prompt(
    version: str,
    system_instruction: str,
    notes: str = "",
    activate: bool = True,
) -> PromptVersionRecord:
    return create_prompt_version(version, system_instruction, notes, activate)
