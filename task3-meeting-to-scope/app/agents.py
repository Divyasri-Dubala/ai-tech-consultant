"""Five clearly separated AI agent roles + long-transcript chunking + baseline scope diff engine."""

from __future__ import annotations

import json
import time

from app.ai_provider import (
    demo_build_estimates,
    demo_build_proposal,
    demo_build_scope,
    demo_classify_feasibility,
    demo_compare_baseline,
    demo_extract_requirements,
    generate_text,
    resolve_provider,
)
from app.config import settings
from app.db import db_session, new_id, utc_now_iso
from app.knowledge_client import KnowledgeBrainClient
from app.schemas import (
    ChangeReport,
    DeliverableItem,
    EstimateSummary,
    ExtractedRequirement,
    FeasibilityAssessment,
    ProjectVersionOutput,
    ScopeDiffItem,
    ScopeOfWork,
    TaskEstimate,
)

MODEL_PRICING_USD_PER_M = {
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "gemini-2.0-flash": (0.0, 0.0),
    "demo-local-agents": (0.0, 0.0),
}


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    if model.startswith("demo") or model.startswith("gemini"):
        return 0.0
    in_r, out_r = MODEL_PRICING_USD_PER_M.get(model, (3.00, 15.00))
    return round((in_tok * in_r + out_tok * out_r) / 1_000_000.0, 6)


def _parse_json(raw: str) -> dict | list:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    return json.loads(cleaned.strip())


def chunk_transcript(transcript_text: str, max_chars: int = 5500, overlap_lines: int = 4) -> list[str]:
    """Split long meeting transcripts into overlapping speaker-preserving segments."""
    lines = [line.rstrip() for line in transcript_text.splitlines() if line.strip()]
    if len(transcript_text) <= max_chars:
        return ["\n".join(lines)]

    segments: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for line in lines:
        if buf and buf_len + len(line) + 1 > max_chars:
            segments.append("\n".join(buf))
            buf = buf[-overlap_lines:] if overlap_lines > 0 else []
            buf_len = sum(len(x) + 1 for x in buf)
        buf.append(line)
        buf_len += len(line) + 1
    if buf:
        segments.append("\n".join(buf))
    return segments


async def _call_llm_json(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str,
    max_tokens: int = 1800,
) -> tuple[dict | list, float]:
    res = await generate_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        provider=provider,
        model=model,
        max_tokens=max_tokens,
    )
    cost = _estimate_cost(res.model_used, res.input_tokens, res.output_tokens)
    return _parse_json(res.text), cost


# ---------------------------------------------------------------------------
# Agent 1: Transcript Analyst
# ---------------------------------------------------------------------------
async def run_transcript_analyst(
    transcript_text: str,
    model: str | None = None,
) -> tuple[list[ExtractedRequirement], float]:
    """Extract structured requirements from segmented transcripts and merge without duplicates."""
    provider = resolve_provider(model)
    segments = chunk_transcript(transcript_text)
    if provider == "demo":
        all_reqs: list[ExtractedRequirement] = []
        seen_titles: set[str] = set()
        counter = 1
        for seg in segments:
            for item in demo_extract_requirements(seg):
                norm = item.title.lower()
                if norm not in seen_titles:
                    seen_titles.add(norm)
                    item.req_id = f"REQ-{counter:03d}"
                    all_reqs.append(item)
                    counter += 1
        return all_reqs, 0.0

    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model)
    total_cost = 0.0
    raw_reqs: list[dict] = []

    sys_prompt = (
        "You are Agent 1: Transcript Analyst for a software consulting firm.\n"
        "Extract concrete client requirements, constraints, and implied needs from the transcript segment.\n"
        "Preserve the exact speaker quote as evidence and distinguish explicit client asks from agent-inferred items.\n"
        "Output ONLY valid JSON object:\n"
        '{"requirements": [{"title": "...", "description": "...", "source_quote": "...", '
        '"speaker": "...", "status": "confirmed|unclear|disputed", '
        '"priority": "must_have|should_have|optional", "explicit_or_inferred": "explicit|inferred"}]}'
    )

    for idx, seg in enumerate(segments):
        data, cost = await _call_llm_json(
            sys_prompt,
            f"Segment {idx + 1}/{len(segments)}:\n\n{seg}",
            provider=provider,
            model=chosen_model,
            max_tokens=1600,
        )
        total_cost += cost
        if isinstance(data, dict):
            raw_reqs.extend(data.get("requirements", []))

    seen_titles_llm: set[str] = set()
    requirements: list[ExtractedRequirement] = []
    counter = 1
    for item in raw_reqs:
        title = str(item.get("title", "")).strip()
        norm = title.lower()
        if not title or norm in seen_titles_llm:
            continue
        seen_titles_llm.add(norm)
        requirements.append(
            ExtractedRequirement(
                req_id=f"REQ-{counter:03d}",
                title=title,
                description=str(item.get("description", title)).strip(),
                source_quote=str(item.get("source_quote", ""))[:300],
                speaker=str(item.get("speaker", "Client")),
                status=item.get("status", "confirmed")
                if item.get("status") in {"confirmed", "unclear", "disputed"}
                else "confirmed",
                priority=item.get("priority", "must_have")
                if item.get("priority") in {"must_have", "should_have", "optional"}
                else "must_have",
                explicit_or_inferred=item.get("explicit_or_inferred", "explicit")
                if item.get("explicit_or_inferred") in {"explicit", "inferred"}
                else "explicit",
            )
        )
        counter += 1

    return requirements, total_cost


# ---------------------------------------------------------------------------
# Agent 2: Product Feasibility Agent (calls Task 1 Knowledge Brain API)
# ---------------------------------------------------------------------------
async def run_feasibility_agent(
    requirements: list[ExtractedRequirement],
    kb_client: KnowledgeBrainClient,
    model: str | None = None,
) -> tuple[list[FeasibilityAssessment], float]:
    """Query Task 1 Knowledge Brain for every requirement and classify existing vs custom work."""
    provider = resolve_provider(model)
    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_fast_model)
    total_cost = 0.0
    assessments: list[FeasibilityAssessment] = []

    sys_prompt = (
        "You are Agent 2: Product Feasibility Agent.\n"
        "Given a client requirement and Knowledge Brain evidence from Brilliant Directories documentation, "
        "classify whether the product already supports it.\n"
        "Output ONLY valid JSON:\n"
        '{"classification": "existing_configuration|existing_feature_with_limitation|potential_custom_development|needs_clarification", '
        '"explanation": "Concise 1-2 sentence rationale citing evidence or noting missing docs."}'
    )

    for req in requirements:
        kb_res = await kb_client.check_capability(
            f"Does the platform support: {req.title}. {req.description}"
        )
        if provider == "demo":
            assessments.append(demo_classify_feasibility(req, kb_res))
            continue

        if kb_res.status == "unavailable":
            assessments.append(
                FeasibilityAssessment(
                    req_id=req.req_id,
                    classification="needs_clarification",
                    explanation=f"Knowledge Brain API unavailable ({kb_res.error_message}); cannot verify built-in support.",
                    sources=[],
                    knowledge_status="unavailable",
                )
            )
            continue

        if kb_res.status == "insufficient_evidence":
            assessments.append(
                FeasibilityAssessment(
                    req_id=req.req_id,
                    classification="needs_clarification",
                    explanation="No sufficient documentation found in Knowledge Brain; verify with product specialist before quoting custom build.",
                    sources=kb_res.sources,
                    knowledge_status="insufficient_evidence",
                )
            )
            continue

        user_prompt = (
            f"Requirement ({req.req_id}): {req.title}\n"
            f"Description: {req.description}\n\n"
            f"Knowledge Brain Answer:\n{kb_res.answer}\n"
            f"Sources: {json.dumps(kb_res.sources)}"
        )
        data, cost = await _call_llm_json(
            sys_prompt, user_prompt, provider=provider, model=chosen_model, max_tokens=400
        )
        total_cost += cost
        cls = (
            data.get("classification", "needs_clarification")
            if isinstance(data, dict)
            else "needs_clarification"
        )
        if cls not in {
            "existing_configuration",
            "existing_feature_with_limitation",
            "potential_custom_development",
            "needs_clarification",
        }:
            cls = "needs_clarification"
        assessments.append(
            FeasibilityAssessment(
                req_id=req.req_id,
                classification=cls,  # type: ignore[arg-type]
                explanation=str(data.get("explanation", "")) if isinstance(data, dict) else "",
                sources=kb_res.sources,
                knowledge_status=kb_res.status,
            )
        )

    return assessments, total_cost


# ---------------------------------------------------------------------------
# Agent 3: Scope Agent
# ---------------------------------------------------------------------------
async def run_scope_agent(
    project_name: str,
    client_name: str,
    requirements: list[ExtractedRequirement],
    feasibility: list[FeasibilityAssessment],
    model: str | None = None,
) -> tuple[ScopeOfWork, float]:
    provider = resolve_provider(model)
    if provider == "demo":
        return demo_build_scope(project_name, client_name, requirements, feasibility), 0.0

    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model)
    sys_prompt = (
        "You are Agent 3: Scope Agent.\n"
        "Convert extracted requirements and Knowledge Brain feasibility results into a clear, testable Scope of Work.\n"
        "Do NOT turn unclear items into confirmed commitments; put uncertain items in open_questions_and_risks.\n"
        "Output ONLY valid JSON matching:\n"
        "{\n"
        '  "project_objective": "...",\n'
        '  "current_problem": "...",\n'
        '  "agreed_requirements": ["REQ-001: ..."],\n'
        '  "proposed_solution": "...",\n'
        '  "deliverables": [{"req_id": "REQ-001", "name": "...", "acceptance_criteria": "...", "dependencies": ["..."]}],\n'
        '  "explicit_exclusions": ["..."],\n'
        '  "assumptions_and_dependencies": ["..."],\n'
        '  "client_responsibilities": ["..."],\n'
        '  "open_questions_and_risks": ["..."]\n'
        "}"
    )
    payload = {
        "project_name": project_name,
        "client_name": client_name,
        "requirements": [r.model_dump() for r in requirements],
        "feasibility": [f.model_dump() for f in feasibility],
    }
    data, cost = await _call_llm_json(
        sys_prompt, json.dumps(payload, indent=2), provider=provider, model=chosen_model, max_tokens=2000
    )
    assert isinstance(data, dict)
    deliverables = [
        DeliverableItem(
            req_id=str(d.get("req_id", "REQ-001")),
            name=str(d.get("name", "Deliverable")),
            acceptance_criteria=str(d.get("acceptance_criteria", "Client sign-off on staging")),
            dependencies=[str(x) for x in d.get("dependencies", [])],
        )
        for d in data.get("deliverables", [])
    ]
    scope = ScopeOfWork(
        project_objective=str(data.get("project_objective", "")),
        current_problem=str(data.get("current_problem", "")),
        agreed_requirements=[str(x) for x in data.get("agreed_requirements", [])],
        proposed_solution=str(data.get("proposed_solution", "")),
        deliverables=deliverables,
        explicit_exclusions=[str(x) for x in data.get("explicit_exclusions", [])],
        assumptions_and_dependencies=[str(x) for x in data.get("assumptions_and_dependencies", [])],
        client_responsibilities=[str(x) for x in data.get("client_responsibilities", [])],
        open_questions_and_risks=[str(x) for x in data.get("open_questions_and_risks", [])],
    )
    return scope, cost


# ---------------------------------------------------------------------------
# Agent 4: Estimation Agent
# ---------------------------------------------------------------------------
async def run_estimation_agent(
    requirements: list[ExtractedRequirement],
    feasibility: list[FeasibilityAssessment],
    scope: ScopeOfWork,
    hourly_rate_usd: float,
    model: str | None = None,
) -> tuple[EstimateSummary, float]:
    provider = resolve_provider(model)
    if provider == "demo":
        return demo_build_estimates(requirements, feasibility, hourly_rate_usd), 0.0

    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model)
    sys_prompt = (
        "You are Agent 4: Estimation Agent.\n"
        "Break deliverables into engineering tasks with low, likely, and high hour estimates.\n"
        "Note: 'existing_configuration' items should take far fewer hours (0.5-3h config & QA) than custom builds.\n"
        "Output ONLY valid JSON:\n"
        '{"tasks": [{"task_id": "TSK-01", "req_id": "REQ-001", "task_name": "...", '
        '"category": "configuration|backend|frontend|integration|qa_deployment", '
        '"low_hours": 1.0, "likely_hours": 2.0, "high_hours": 3.5, '
        '"reasoning": "...", "assumptions": "..."}], '
        '"pricing_assumptions": "..."}'
    )
    payload = {
        "requirements": [r.model_dump() for r in requirements],
        "feasibility": [f.model_dump() for f in feasibility],
        "deliverables": [d.model_dump() for d in scope.deliverables],
    }
    data, cost = await _call_llm_json(
        sys_prompt, json.dumps(payload, indent=2), provider=provider, model=chosen_model, max_tokens=2000
    )
    assert isinstance(data, dict)
    tasks: list[TaskEstimate] = []
    for idx, t in enumerate(data.get("tasks", []), start=1):
        low = max(0.5, float(t.get("low_hours", 1.0)))
        likely = max(low, float(t.get("likely_hours", low * 1.5)))
        high = max(likely, float(t.get("high_hours", likely * 1.5)))
        tasks.append(
            TaskEstimate(
                task_id=str(t.get("task_id", f"TSK-{idx:02d}")),
                req_id=str(t.get("req_id", "REQ-001")),
                task_name=str(t.get("task_name", "Implementation task")),
                category=str(t.get("category", "backend")),
                low_hours=round(low, 1),
                likely_hours=round(likely, 1),
                high_hours=round(high, 1),
                reasoning=str(t.get("reasoning", "")),
                assumptions=str(t.get("assumptions", "")),
            )
        )

    tot_low = round(sum(t.low_hours for t in tasks), 1)
    tot_likely = round(sum(t.likely_hours for t in tasks), 1)
    tot_high = round(sum(t.high_hours for t in tasks), 1)
    est_cost = round(tot_likely * hourly_rate_usd, 2)

    return (
        EstimateSummary(
            tasks=tasks,
            total_low_hours=tot_low,
            total_likely_hours=tot_likely,
            total_high_hours=tot_high,
            hourly_rate_usd=hourly_rate_usd,
            estimated_likely_cost_usd=est_cost,
            pricing_assumptions=str(
                data.get(
                    "pricing_assumptions",
                    f"Estimate only at ${hourly_rate_usd}/hr USD; excludes taxes and third-party API fees. Requires human approval.",
                )
            ),
        ),
        cost,
    )


# ---------------------------------------------------------------------------
# Agent 5: Proposal & Consistency Review Agent
# ---------------------------------------------------------------------------
async def run_proposal_agent(
    project_name: str,
    client_name: str,
    scope: ScopeOfWork,
    estimates: EstimateSummary,
    feasibility: list[FeasibilityAssessment],
    change_report: ChangeReport | None,
    model: str | None = None,
) -> tuple[str, float]:
    provider = resolve_provider(model)
    if provider == "demo":
        return demo_build_proposal(project_name, client_name, scope, estimates, change_report), 0.0

    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model)
    sys_prompt = (
        "You are Agent 5: Proposal and Review Agent.\n"
        "Write a clear, client-ready Markdown proposal combining the Scope of Work and Hour Estimates.\n"
        "Consistency rules:\n"
        "- Never promise integrations or features marked 'needs_clarification' as confirmed.\n"
        "- Include Executive Summary, Scope & Deliverables, Exclusions, Estimate Table, Client Responsibilities, Open Questions, and Approval Notice.\n"
        "- If a Change Report is provided, include a dedicated 'Scope Changes Since Approved Baseline' section.\n"
        "Output ONLY valid JSON: {\"proposal_markdown\": \"...\"}"
    )
    payload = {
        "project_name": project_name,
        "client_name": client_name,
        "scope_of_work": scope.model_dump(),
        "estimates": estimates.model_dump(),
        "feasibility": [f.model_dump() for f in feasibility],
        "change_report": change_report.model_dump() if change_report else None,
    }
    data, cost = await _call_llm_json(
        sys_prompt, json.dumps(payload, indent=2), provider=provider, model=chosen_model, max_tokens=2200
    )
    assert isinstance(data, dict)
    return str(data.get("proposal_markdown", "")).strip(), cost


# ---------------------------------------------------------------------------
# Scope Diff Engine (Follow-up vs Approved Baseline)
# ---------------------------------------------------------------------------
async def compare_against_baseline(
    baseline_payload: dict,
    new_requirements: list[ExtractedRequirement],
    new_estimates: EstimateSummary,
    baseline_version: int,
    new_version: int,
    model: str | None = None,
) -> tuple[ChangeReport, float]:
    """Compare follow-up meeting requirements against the approved baseline scope."""
    provider = resolve_provider(model)
    if provider == "demo":
        return demo_compare_baseline(baseline_payload, new_requirements, baseline_version, new_version), 0.0

    chosen_model = model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model)
    sys_prompt = (
        "You are the Scope Change & Diff Reviewer.\n"
        "Compare the APPROVED BASELINE requirements and estimates against the FOLLOW-UP requirements.\n"
        "Classify every difference as: added, modified, removed, or out_of_scope (new requests outside original baseline that need extra quote).\n"
        "Output ONLY valid JSON:\n"
        "{\n"
        '  "summary": "2-sentence executive summary of scope changes",\n'
        '  "changes": [\n'
        '    {"change_type": "added|modified|removed|out_of_scope", "req_id": "REQ-...", '
        '"title": "...", "detail": "...", "hours_delta_likely": 0.0, "requires_extra_quote": true|false}\n'
        "  ]\n"
        "}"
    )
    payload = {
        "baseline_requirements": baseline_payload.get("requirements", []),
        "baseline_estimates": baseline_payload.get("estimates", {}),
        "followup_requirements": [r.model_dump() for r in new_requirements],
        "followup_estimates": new_estimates.model_dump(),
    }
    data, cost = await _call_llm_json(
        sys_prompt, json.dumps(payload, indent=2), provider=provider, model=chosen_model, max_tokens=1600
    )
    assert isinstance(data, dict)
    changes = [
        ScopeDiffItem(
            change_type=c["change_type"]
            if c.get("change_type") in {"added", "modified", "removed", "out_of_scope"}
            else "modified",
            req_id=str(c.get("req_id", "REQ-000")),
            title=str(c.get("title", "Scope item")),
            detail=str(c.get("detail", "")),
            hours_delta_likely=float(c.get("hours_delta_likely", 0.0)),
            requires_extra_quote=bool(c.get("requires_extra_quote", False)),
        )
        for c in data.get("changes", [])
    ]
    total_delta = round(sum(c.hours_delta_likely for c in changes), 1)
    return (
        ChangeReport(
            baseline_version=baseline_version,
            new_version=new_version,
            summary=str(data.get("summary", "")),
            changes=changes,
            total_hours_delta_likely=total_delta,
        ),
        cost,
    )


# ---------------------------------------------------------------------------
# Orchestrator: End-to-End Multi-Agent Pipeline
# ---------------------------------------------------------------------------
async def run_meeting_to_scope_pipeline(
    project_id: str | None,
    project_name: str,
    client_name: str,
    meeting_title: str,
    meeting_date: str,
    transcript_text: str,
    hourly_rate_usd: float = 95.0,
    model: str | None = None,
    is_followup: bool = False,
    kb_client: KnowledgeBrainClient | None = None,
    db_path: str | None = None,
) -> ProjectVersionOutput:
    t0 = time.perf_counter()
    provider = resolve_provider(model)
    selected_model = (
        "demo-local-agents"
        if provider == "demo"
        else (model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model))
    )
    fast_model = (
        "demo-local-agents"
        if provider == "demo"
        else (model or (settings.gemini_model if provider == "gemini" else settings.claude_fast_model))
    )
    kb = kb_client or KnowledgeBrainClient()
    now = utc_now_iso()
    total_cost = 0.0

    # Resolve or create project
    with db_session(db_path) as conn:
        if project_id:
            proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj:
                raise ValueError(f"Project {project_id} not found")
            project_name = proj["project_name"]
            client_name = proj["client_name"]
            approved_ver = proj["approved_baseline_version"]
            latest_ver_row = conn.execute(
                "SELECT MAX(version_number) AS max_v FROM scope_versions WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            next_version = int(latest_ver_row["max_v"] or 0) + 1
        else:
            project_id = new_id("PRJ")
            approved_ver = None
            next_version = 1
            conn.execute(
                """
                INSERT INTO projects (id, project_name, client_name, approved_baseline_version, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?)
                """,
                (project_id, project_name, client_name, now, now),
            )

        transcript_id = new_id("TRN")
        conn.execute(
            """
            INSERT INTO transcripts (id, project_id, meeting_title, meeting_date, transcript_text, is_followup, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (transcript_id, project_id, meeting_title, meeting_date, transcript_text, 1 if is_followup else 0, now),
        )

    # Run Agent 1 -> Agent 2 -> Agent 3 -> Agent 4
    requirements, c1 = await run_transcript_analyst(transcript_text, model=selected_model)
    total_cost += c1

    feasibility, c2 = await run_feasibility_agent(requirements, kb_client=kb, model=fast_model)
    total_cost += c2

    scope, c3 = await run_scope_agent(
        project_name, client_name, requirements, feasibility, model=selected_model
    )
    total_cost += c3

    estimates, c4 = await run_estimation_agent(
        requirements, feasibility, scope, hourly_rate_usd=hourly_rate_usd, model=selected_model
    )
    total_cost += c4

    # Follow-up comparison against APPROVED baseline (if any) or latest version with warning
    change_report: ChangeReport | None = None
    if is_followup:
        with db_session(db_path) as conn:
            base_ver = approved_ver
            if base_ver is not None:
                base_row = conn.execute(
                    "SELECT version_number, payload_json FROM scope_versions WHERE project_id = ? AND version_number = ?",
                    (project_id, base_ver),
                ).fetchone()
            else:
                base_row = conn.execute(
                    "SELECT version_number, payload_json FROM scope_versions WHERE project_id = ? ORDER BY version_number ASC LIMIT 1",
                    (project_id,),
                ).fetchone()
        if base_row:
            baseline_payload = json.loads(base_row["payload_json"])
            change_report, c_diff = await compare_against_baseline(
                baseline_payload=baseline_payload,
                new_requirements=requirements,
                new_estimates=estimates,
                baseline_version=int(base_row["version_number"]),
                new_version=next_version,
                model=selected_model,
            )
            total_cost += c_diff

    # Agent 5: Proposal & Consistency Review
    proposal_md, c5 = await run_proposal_agent(
        project_name, client_name, scope, estimates, feasibility, change_report, model=selected_model
    )
    total_cost += c5

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    output = ProjectVersionOutput(
        project_id=project_id,
        project_name=project_name,
        client_name=client_name,
        version_number=next_version,
        approval_status="pending_approval",
        requirements=requirements,
        feasibility=feasibility,
        scope_of_work=scope,
        estimates=estimates,
        proposal_markdown=proposal_md,
        change_report=change_report,
        model_used=selected_model,
        latency_ms=latency_ms,
        estimated_cost_usd=round(total_cost, 6),
    )

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO scope_versions (id, project_id, version_number, transcript_id, approval_status, payload_json, created_at)
            VALUES (?, ?, ?, ?, 'pending_approval', ?, ?)
            """,
            (
                new_id("VER"),
                project_id,
                next_version,
                transcript_id,
                output.model_dump_json(),
                now,
            ),
        )
        conn.execute(
            "UPDATE projects SET updated_at = ? WHERE id = ?",
            (now, project_id),
        )

    return output
