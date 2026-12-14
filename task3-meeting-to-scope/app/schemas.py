"""Typed Pydantic contracts for Task 3: Meeting to Scope of Work."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class TranscriptSubmitRequest(BaseModel):
    project_id: str | None = None
    project_name: str = Field(min_length=2, max_length=200)
    client_name: str = Field(min_length=2, max_length=150)
    meeting_title: str = Field(default="Discovery Meeting", max_length=200)
    meeting_date: str = Field(default="2026-12-14")
    transcript_text: str = Field(min_length=30)
    hourly_rate_usd: float = Field(default=95.0, gt=0.0)
    model: str | None = None


class ExtractedRequirement(BaseModel):
    req_id: str
    title: str
    description: str
    source_quote: str
    speaker: str = "Client"
    status: Literal["confirmed", "unclear", "disputed"] = "confirmed"
    priority: Literal["must_have", "should_have", "optional"] = "must_have"
    explicit_or_inferred: Literal["explicit", "inferred"] = "explicit"


class FeasibilityAssessment(BaseModel):
    req_id: str
    classification: Literal[
        "existing_configuration",
        "existing_feature_with_limitation",
        "potential_custom_development",
        "needs_clarification",
    ]
    explanation: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    knowledge_status: str = "answered"


class DeliverableItem(BaseModel):
    req_id: str
    name: str
    acceptance_criteria: str
    dependencies: list[str] = Field(default_factory=list)


class ScopeOfWork(BaseModel):
    project_objective: str
    current_problem: str
    agreed_requirements: list[str]
    proposed_solution: str
    deliverables: list[DeliverableItem]
    explicit_exclusions: list[str]
    assumptions_and_dependencies: list[str]
    client_responsibilities: list[str]
    open_questions_and_risks: list[str]


class TaskEstimate(BaseModel):
    task_id: str
    req_id: str
    task_name: str
    category: str
    low_hours: float = Field(ge=0.0)
    likely_hours: float = Field(ge=0.0)
    high_hours: float = Field(ge=0.0)
    reasoning: str
    assumptions: str


class EstimateSummary(BaseModel):
    tasks: list[TaskEstimate]
    total_low_hours: float
    total_likely_hours: float
    total_high_hours: float
    hourly_rate_usd: float
    estimated_likely_cost_usd: float
    pricing_assumptions: str


class ScopeDiffItem(BaseModel):
    change_type: Literal["added", "modified", "removed", "out_of_scope"]
    req_id: str
    title: str
    detail: str
    hours_delta_likely: float = 0.0
    requires_extra_quote: bool = False


class ChangeReport(BaseModel):
    baseline_version: int
    new_version: int
    summary: str
    changes: list[ScopeDiffItem]
    total_hours_delta_likely: float


class ProjectVersionOutput(BaseModel):
    project_id: str
    project_name: str
    client_name: str
    version_number: int
    approval_status: Literal["pending_approval", "approved", "rejected"]
    requirements: list[ExtractedRequirement]
    feasibility: list[FeasibilityAssessment]
    scope_of_work: ScopeOfWork
    estimates: EstimateSummary
    proposal_markdown: str
    change_report: ChangeReport | None = None
    model_used: str
    latency_ms: float
    estimated_cost_usd: float


class ApprovalRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    reviewer: str = "senior-consultant"
    notes: str = ""
