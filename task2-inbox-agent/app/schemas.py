"""Strict typed Pydantic schemas for Task 2: Inbox Agent."""

from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class EmailCategory(str, Enum):
    HOW_TO = "how_to"
    TROUBLESHOOTING = "troubleshooting"
    PROJECT_REQUEST = "project_request"
    REFUND_CANCELLATION = "refund_cancellation"
    COMPLAINT = "complaint"
    QUOTE_REQUEST = "quote_request"
    FOLLOW_UP = "follow_up"


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


class EmailInput(BaseModel):
    email_id: str | None = None
    sender_name: str = Field(min_length=1, max_length=120)
    sender_email: str = Field(min_length=3, max_length=200)
    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=3, max_length=8000)
    thread_context: str = ""
    model: str | None = None


class ClassificationResult(BaseModel):
    category: EmailCategory
    urgency: Literal["low", "normal", "high", "urgent"]
    risk_level: RiskLevel
    summary: str
    knowledge_query: str
    requires_product_knowledge: bool


class KnowledgeSourceRef(BaseModel):
    title: str
    url: str
    relevance: float


class DraftOutput(BaseModel):
    email_id: str
    draft_id: str
    category: EmailCategory
    urgency: str
    risk_level: RiskLevel
    summary: str
    suggested_reply: str
    sources: list[KnowledgeSourceRef] = Field(default_factory=list)
    knowledge_status: Literal["answered", "insufficient_evidence", "unavailable", "not_required"]
    requires_human_approval: bool
    auto_send_eligible: bool
    suggested_next_action: str
    prompt_version: str
    model_used: str
    latency_ms: float
    estimated_cost_usd: float


class ReviewDecisionRequest(BaseModel):
    action: Literal["approve", "edit_and_send", "reject", "escalate"]
    final_reply: str | None = None
    reviewer: str = "support-agent"
    correction_reason: str = ""
    idempotency_key: str | None = None


class ReviewDecisionResponse(BaseModel):
    email_id: str
    draft_id: str
    action: str
    was_edited: bool
    sent: bool
    simulated_delivery: bool = True
    consecutive_unchanged: int
    autonomy_eligible: bool
    autonomy_locked_reason: str | None = None
    feedback_id: str


class CategoryAutonomyStatus(BaseModel):
    category: EmailCategory
    consecutive_unchanged: int
    threshold: int
    autonomy_eligible: bool
    autonomy_enabled: bool
    safety_restricted: bool
    locked_reason: str | None = None
    total_approved: int
    total_edited: int
    total_rejected: int


class PromptVersionRecord(BaseModel):
    version: str
    system_instruction: str
    notes: str
    is_active: bool
    created_at: str
