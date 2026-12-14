"""FastAPI application for Task 1: Knowledge Brain."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import settings
from app.db import create_escalation, db_session, get_stats, init_db, new_id, utc_now_iso
from app.qa import answer_question
from app.schemas import (
    EscalationCreateRequest,
    EscalationRecord,
    EscalationResolveRequest,
    HealthResponse,
    IngestionRunRequest,
    IngestionStatusResponse,
    QueryRequest,
    QueryResponse,
)
from ingestion.crawler import run_ingestion_job
from ingestion.scheduler import start_scheduler, stop_scheduler
from retrieval.store import embed_texts


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    start_scheduler()
    yield
    stop_scheduler()


app = FastAPI(
    title="AI Tech Consultant — Task 1: Knowledge Brain API",
    description="Shared RAG Knowledge Brain built on Brilliant Directories Solution Center.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    stats = get_stats()
    provider = settings.active_provider()
    return HealthResponse(
        status="ok",
        active_articles=stats["active_articles"],
        active_chunks=stats["active_chunks"],
        open_escalations=stats["open_escalations"],
        active_provider=provider,
        demo_mode=(provider == "demo"),
        claude_configured=bool(settings.anthropic_api_key),
        gemini_configured=bool(settings.gemini_api_key),
    )


@app.post("/query", response_model=QueryResponse)
async def query_knowledge(req: QueryRequest) -> QueryResponse:
    return await answer_question(
        question=req.question,
        top_k=req.top_k,
        mode=req.mode,
        model=req.model,
        include_images=req.include_images,
        create_escalation_on_miss=req.create_escalation_on_miss,
    )


@app.post("/ingestion/run", response_model=IngestionStatusResponse)
async def trigger_ingestion(
    req: IngestionRunRequest,
    background_tasks: BackgroundTasks,
    sync: bool = True,
) -> IngestionStatusResponse:
    if sync:
        summary = await run_ingestion_job(
            max_pages=req.max_pages,
            force_reprocess=req.force_reprocess,
            process_images=req.process_images,
        )
        stats = get_stats()
        return IngestionStatusResponse(
            run_id=summary.run_id,
            status=summary.status,
            total_urls=summary.total_urls,
            added_count=summary.added_count,
            updated_count=summary.updated_count,
            removed_count=summary.removed_count,
            unchanged_count=summary.unchanged_count,
            failed_count=summary.failed_count,
            active_articles=stats["active_articles"],
            active_chunks=stats["active_chunks"],
            analyzed_images=stats["analyzed_images"],
            notes=summary.notes,
        )

    background_tasks.add_task(
        run_ingestion_job,
        req.max_pages,
        req.force_reprocess,
        req.process_images,
    )
    stats = get_stats()
    return IngestionStatusResponse(
        status="queued",
        active_articles=stats["active_articles"],
        active_chunks=stats["active_chunks"],
        analyzed_images=stats["analyzed_images"],
        notes="Ingestion job queued in background.",
    )


@app.get("/ingestion/status", response_model=IngestionStatusResponse)
async def ingestion_status() -> IngestionStatusResponse:
    stats = get_stats()
    run = stats["latest_run"]
    if not run:
        return IngestionStatusResponse(
            status="idle",
            active_articles=stats["active_articles"],
            active_chunks=stats["active_chunks"],
            analyzed_images=stats["analyzed_images"],
            notes="No ingestion runs recorded yet.",
        )
    return IngestionStatusResponse(
        run_id=run["id"],
        status=run["status"],
        started_at=run["started_at"],
        finished_at=run["finished_at"],
        total_urls=run["total_urls"],
        added_count=run["added_count"],
        updated_count=run["updated_count"],
        removed_count=run["removed_count"],
        unchanged_count=run["unchanged_count"],
        failed_count=run["failed_count"],
        active_articles=stats["active_articles"],
        active_chunks=stats["active_chunks"],
        analyzed_images=stats["analyzed_images"],
        notes=run["notes"],
    )


@app.get("/articles")
async def list_articles(limit: int = 50) -> list[dict]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT id, url, title, category, folder, is_active, updated_at
            FROM articles
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


@app.get("/images/{image_id}")
async def get_image_file(image_id: str):
    with db_session() as conn:
        row = conn.execute(
            "SELECT local_path FROM images WHERE id = ?", (image_id,)
        ).fetchone()
    if not row or not row["local_path"]:
        raise HTTPException(status_code=404, detail="Image not found")
    path = Path(row["local_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk")
    return FileResponse(path)


@app.get("/escalations", response_model=list[EscalationRecord])
async def list_escalations(status: str | None = None) -> list[EscalationRecord]:
    with db_session() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM escalations WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM escalations ORDER BY created_at DESC"
            ).fetchall()
    return [
        EscalationRecord(
            id=r["id"],
            question=r["question"],
            reason=r["reason"],
            status=r["status"],
            expert_answer=r["expert_answer"],
            expert_evidence=r["expert_evidence"],
            reviewer=r["reviewer"],
            is_universal=bool(r["is_universal"]),
            expires_at=r["expires_at"],
            created_at=r["created_at"],
            resolved_at=r["resolved_at"],
        )
        for r in rows
    ]


@app.post("/escalations", response_model=EscalationRecord)
async def create_escalation_endpoint(req: EscalationCreateRequest) -> EscalationRecord:
    row = create_escalation(
        question=req.question,
        reason=req.reason,
        retrieved_context=req.retrieved_context,
    )
    return EscalationRecord(
        id=row["id"],
        question=row["question"],
        reason=row["reason"],
        status=row["status"],
        created_at=row["created_at"],
    )


@app.post("/escalations/{escalation_id}/resolve", response_model=EscalationRecord)
async def resolve_escalation(
    escalation_id: str,
    req: EscalationResolveRequest,
) -> EscalationRecord:
    now = utc_now_iso()
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM escalations WHERE id = ?", (escalation_id,)
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Escalation not found")

        conn.execute(
            """
            UPDATE escalations
            SET status = 'resolved', expert_answer = ?, expert_evidence = ?,
                reviewer = ?, is_universal = ?, expires_at = ?, resolved_at = ?
            WHERE id = ?
            """,
            (
                req.expert_answer,
                req.expert_evidence,
                req.reviewer,
                1 if req.is_universal else 0,
                req.expires_at,
                now,
                escalation_id,
            ),
        )

        # Feed approved universal expert answers back into searchable memory
        if req.is_universal:
            ek_id = new_id("EK")
            text_for_embed = f"Question: {row['question']}\nAnswer: {req.expert_answer}\n{req.expert_evidence}"
            vecs = embed_texts([text_for_embed])
            emb_json = json.dumps(vecs[0] if vecs else [])
            conn.execute(
                """
                INSERT INTO expert_knowledge (
                    id, escalation_id, question, answer, evidence, version, embedding_json, is_active, created_at
                )
                VALUES (?, ?, ?, ?, ?, 1, ?, 1, ?)
                """,
                (
                    ek_id,
                    escalation_id,
                    row["question"],
                    req.expert_answer,
                    req.expert_evidence,
                    emb_json,
                    now,
                ),
            )

        updated = conn.execute(
            "SELECT * FROM escalations WHERE id = ?", (escalation_id,)
        ).fetchone()

    return EscalationRecord(
        id=updated["id"],
        question=updated["question"],
        reason=updated["reason"],
        status=updated["status"],
        expert_answer=updated["expert_answer"],
        expert_evidence=updated["expert_evidence"],
        reviewer=updated["reviewer"],
        is_universal=bool(updated["is_universal"]),
        expires_at=updated["expires_at"],
        created_at=updated["created_at"],
        resolved_at=updated["resolved_at"],
    )
