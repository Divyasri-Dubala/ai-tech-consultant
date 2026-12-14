"""Typed Pydantic request and response contracts for Task 1 API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    article_id: str
    title: str
    url: str
    section_heading: str
    chunk_id: str
    relevance: float = Field(ge=0.0, le=1.0)
    snippet: str


class ImageEvidence(BaseModel):
    image_id: str
    article_url: str
    image_url: str
    local_path: str | None = None
    caption: str
    alt_text: str = ""
    nearby_text: str = ""
    uncertain: bool = False


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    model: str | None = None
    include_images: bool = True
    create_escalation_on_miss: bool = True


class QueryResponse(BaseModel):
    answer: str
    status: Literal["answered", "insufficient_evidence", "error"]
    sources: list[SourceCitation] = Field(default_factory=list)
    images: list[ImageEvidence] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human: bool
    escalation_id: str | None = None
    retrieval_mode: str = "hybrid"
    model_used: str = ""
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    prompt_version: str = "kb-qa-v1"


class IngestionRunRequest(BaseModel):
    max_pages: int | None = Field(default=None, ge=1, le=2000)
    force_reprocess: bool = False
    process_images: bool = True


class IngestionStatusResponse(BaseModel):
    run_id: str | None = None
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    total_urls: int = 0
    added_count: int = 0
    updated_count: int = 0
    removed_count: int = 0
    unchanged_count: int = 0
    failed_count: int = 0
    active_articles: int = 0
    active_chunks: int = 0
    analyzed_images: int = 0
    notes: str = ""


class EscalationCreateRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    reason: str = Field(default="Insufficient evidence in Knowledge Brain")
    retrieved_context: list[dict[str, str]] = Field(default_factory=list)


class EscalationResolveRequest(BaseModel):
    expert_answer: str = Field(min_length=5, max_length=4000)
    expert_evidence: str = Field(default="")
    reviewer: str = Field(default="human-expert")
    is_universal: bool = True
    expires_at: str | None = None


class EscalationRecord(BaseModel):
    id: str
    question: str
    reason: str
    status: Literal["open", "resolved"]
    expert_answer: str | None = None
    expert_evidence: str | None = None
    reviewer: str | None = None
    is_universal: bool = True
    expires_at: str | None = None
    created_at: str
    resolved_at: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str = "task1-knowledge-brain"
    active_articles: int
    active_chunks: int
    open_escalations: int
    active_provider: str = "demo"
    demo_mode: bool = True
    claude_configured: bool
    gemini_configured: bool = False
