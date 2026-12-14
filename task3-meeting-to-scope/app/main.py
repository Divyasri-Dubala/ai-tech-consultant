"""FastAPI application for Task 3: Meeting to Scope of Work."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agents import run_meeting_to_scope_pipeline
from app.config import settings
from app.db import db_session, init_db, new_id, utc_now_iso
from app.schemas import ApprovalRequest, ProjectVersionOutput, TranscriptSubmitRequest


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="AI Tech Consultant — Task 3: Meeting to Scope API",
    description="Multi-agent transcript analysis, Knowledge Brain feasibility checks, estimation, scope diffing, and human approval.",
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
        projects_count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        versions_count = conn.execute("SELECT COUNT(*) FROM scope_versions").fetchone()[0]
    provider = settings.active_provider()
    return {
        "status": "ok",
        "service": "task3-meeting-to-scope",
        "projects": projects_count,
        "scope_versions": versions_count,
        "knowledge_api_url": settings.knowledge_api_url,
        "active_provider": provider,
        "demo_mode": provider == "demo",
        "claude_configured": bool(settings.anthropic_api_key),
        "gemini_configured": bool(settings.gemini_api_key),
    }


@app.get("/transcripts/samples")
async def list_sample_transcripts() -> list[dict]:
    tdir = Path(settings.transcripts_dir)
    if not tdir.exists():
        return []
    out = []
    for path in sorted(tdir.glob("*.txt")):
        out.append({"filename": path.name, "content": path.read_text(encoding="utf-8")})
    return out


@app.post("/projects/ingest", response_model=ProjectVersionOutput)
async def create_project_from_transcript(req: TranscriptSubmitRequest) -> ProjectVersionOutput:
    try:
        return await run_meeting_to_scope_pipeline(
            project_id=req.project_id,
            project_name=req.project_name,
            client_name=req.client_name,
            meeting_title=req.meeting_title,
            meeting_date=req.meeting_date,
            transcript_text=req.transcript_text,
            hourly_rate_usd=req.hourly_rate_usd,
            model=req.model,
            is_followup=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/projects/{project_id}/followup", response_model=ProjectVersionOutput)
async def submit_followup_transcript(
    project_id: str, req: TranscriptSubmitRequest
) -> ProjectVersionOutput:
    try:
        return await run_meeting_to_scope_pipeline(
            project_id=project_id,
            project_name=req.project_name,
            client_name=req.client_name,
            meeting_title=req.meeting_title,
            meeting_date=req.meeting_date,
            transcript_text=req.transcript_text,
            hourly_rate_usd=req.hourly_rate_usd,
            model=req.model,
            is_followup=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/projects")
async def list_projects() -> list[dict]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        results = []
        for r in rows:
            versions = conn.execute(
                """
                SELECT version_number, approval_status, created_at, approved_at, reviewer, payload_json
                FROM scope_versions
                WHERE project_id = ?
                ORDER BY version_number DESC
                """,
                (r["id"],),
            ).fetchall()
            parsed_versions = []
            for v in versions:
                payload = json.loads(v["payload_json"])
                payload["approval_status"] = v["approval_status"]
                parsed_versions.append(payload)
            results.append(
                {
                    "id": r["id"],
                    "project_name": r["project_name"],
                    "client_name": r["client_name"],
                    "approved_baseline_version": r["approved_baseline_version"],
                    "versions": parsed_versions,
                }
            )
        return results


@app.post("/projects/{project_id}/versions/{version_number}/approve")
async def approve_scope_version(
    project_id: str,
    version_number: int,
    req: ApprovalRequest,
) -> dict:
    now = utc_now_iso()
    with db_session() as conn:
        ver = conn.execute(
            "SELECT * FROM scope_versions WHERE project_id = ? AND version_number = ?",
            (project_id, version_number),
        ).fetchone()
        if not ver:
            raise HTTPException(status_code=404, detail="Project or scope version not found")

        payload = json.loads(ver["payload_json"])
        payload["approval_status"] = req.decision

        conn.execute(
            """
            UPDATE scope_versions
            SET approval_status = ?, approved_at = ?, reviewer = ?, payload_json = ?
            WHERE id = ?
            """,
            (req.decision, now, req.reviewer, json.dumps(payload), ver["id"]),
        )
        if req.decision == "approved":
            conn.execute(
                "UPDATE projects SET approved_baseline_version = ?, updated_at = ? WHERE id = ?",
                (version_number, now, project_id),
            )
        conn.execute(
            """
            INSERT INTO approval_audit (id, project_id, version_number, decision, reviewer, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id("AUD"), project_id, version_number, req.decision, req.reviewer, req.notes, now),
        )

    return {
        "project_id": project_id,
        "version_number": version_number,
        "approval_status": req.decision,
        "reviewer": req.reviewer,
        "approved_baseline": req.decision == "approved",
        "can_send_to_client": req.decision == "approved",
    }
