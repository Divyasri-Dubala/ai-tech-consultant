"""AI provider abstraction and functional Demo Mode engines for Task 3: Meeting to Scope."""

from __future__ import annotations

import re
from dataclasses import dataclass

import anthropic
import httpx

from app.config import settings
from app.knowledge_client import FeasibilityKBResult
from app.schemas import (
    ChangeReport,
    DeliverableItem,
    EstimateSummary,
    ExtractedRequirement,
    FeasibilityAssessment,
    ScopeDiffItem,
    ScopeOfWork,
    TaskEstimate,
)


@dataclass
class ProviderTextResult:
    text: str
    provider: str
    model_used: str
    input_tokens: int = 0
    output_tokens: int = 0


def resolve_provider(requested_model: str | None = None) -> str:
    if requested_model:
        low = requested_model.lower()
        if low.startswith("demo"):
            return "demo"
        if low.startswith("gemini") and settings.gemini_api_key and not settings.demo_mode:
            return "gemini"
        if low.startswith("claude") and settings.anthropic_api_key and not settings.demo_mode:
            return "claude"
    return settings.active_provider()


async def generate_text(
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str | None = None,
    max_tokens: int = 1800,
) -> ProviderTextResult:
    if provider == "gemini":
        chosen = model or settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
        }
        async with httpx.AsyncClient(timeout=35.0) as client:
            resp = await client.post(url, params={"key": settings.gemini_api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        usage = data.get("usageMetadata", {})
        return ProviderTextResult(
            text=text,
            provider="gemini",
            model_used=chosen,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
        )

    chosen = model or settings.claude_primary_model
    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    msg = await client.messages.create(
        model=chosen,
        max_tokens=max_tokens,
        temperature=0.0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    return ProviderTextResult(
        text=text,
        provider="claude",
        model_used=chosen,
        input_tokens=int(getattr(msg.usage, "input_tokens", 0)),
        output_tokens=int(getattr(msg.usage, "output_tokens", 0)),
    )


_ACTION_TRIGGERS = [
    "need",
    "want",
    "must",
    "add",
    "fix",
    "swap",
    "remove",
    "modify",
    "integrate",
    "trigger",
    "send",
    "support",
    "budget",
    "filter",
    "logo",
    "dark mode",
    "mobile",
    "stripe",
    "paypal",
    "slack",
    "webhook",
    "email",
    "invoice",
    "launch",
    "checkbox",
    "assistant",
    "allow",
    "enable",
    "export",
    "rating",
    "review",
    "seo",
    "sitemap",
    "currency",
    "hubspot",
    "login",
    "upload",
    "faster",
    "ai",
]


def _make_short_title(sentence: str) -> str:
    cleaned = re.sub(r"^(yes!|first,|second,|actually,|good news:|we also had vendors ask for)\s*", "", sentence.strip(), flags=re.I)
    words = cleaned.split()
    return " ".join(words[:9]).rstrip(".,;:")


def demo_extract_requirements(transcript_text: str) -> list[ExtractedRequirement]:
    """Deterministic speaker-turn & clause requirement extractor for Demo Mode."""
    reqs: list[ExtractedRequirement] = []
    seen_norm: set[str] = set()
    counter = 1

    for raw_line in transcript_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Parse optional `[00:01:02] Speaker: text`
        m = re.match(r"^(?:\[[^\]]+\]\s*)?([A-Za-z][A-Za-z .'-]{1,30}):\s*(.+)$", line)
        if m:
            speaker = m.group(1).strip()
            utterance = m.group(2).strip()
        else:
            speaker = "Client"
            utterance = line

        # Skip consultant discovery questions unless confirming a scope removal/change
        if speaker.lower() in {"maya", "consultant"} and "?" in utterance:
            continue
        if speaker.lower() in {"maya", "consultant"} and "outside our original" not in utterance.lower():
            continue

        # Split compound utterances on sentence boundaries for clean granular requirements
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", utterance) if len(s.strip()) > 12]
        for sent in sentences:
            low = sent.lower()
            # Handle compound "remove X and add Y" in single-sentence snippets
            sub_clauses = [sent]
            if "remove " in low and " and add " in low:
                sub_clauses = [c.strip() for c in re.split(r"\s+and\s+(?=add\b)", sent, flags=re.I) if c.strip()]

            for clause in sub_clauses:
                c_low = clause.lower()
                if not any(tok in c_low for tok in _ACTION_TRIGGERS):
                    continue
                if c_low.endswith("?") and "can we add" not in c_low and "can you" not in c_low:
                    continue

                title = _make_short_title(clause)
                norm = re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()
                if not norm or norm in seen_norm:
                    continue
                seen_norm.add(norm)

                status = "unclear" if any(w in c_low for w in ["maybe", "later", "stuff", "way faster"]) else "confirmed"
                priority = (
                    "must_have"
                    if any(w in c_low for w in ["must", "need", "before", "live by"])
                    else "should_have"
                )
                reqs.append(
                    ExtractedRequirement(
                        req_id=f"REQ-{counter:03d}",
                        title=title,
                        description=clause,
                        source_quote=clause[:280],
                        speaker=speaker,
                        status=status,  # type: ignore[arg-type]
                        priority=priority,  # type: ignore[arg-type]
                        explicit_or_inferred="explicit",
                    )
                )
                counter += 1

    # Fallback: ensure at least 1 requirement if transcript was concise
    if not reqs and transcript_text.strip():
        snippet = transcript_text.strip()[:200]
        reqs.append(
            ExtractedRequirement(
                req_id="REQ-001",
                title=_make_short_title(snippet),
                description=snippet,
                source_quote=snippet,
                speaker="Client",
                status="unclear",
                priority="should_have",
                explicit_or_inferred="explicit",
            )
        )
    return reqs


def demo_classify_feasibility(
    req: ExtractedRequirement,
    kb_res: FeasibilityKBResult,
) -> FeasibilityAssessment:
    """Map Task 1 Knowledge Brain response + requirement text to feasibility category."""
    if kb_res.status == "unavailable":
        return FeasibilityAssessment(
            req_id=req.req_id,
            classification="needs_clarification",
            explanation=f"Knowledge Brain API unavailable ({kb_res.error_message}); cannot verify built-in support.",
            sources=[],
            knowledge_status="unavailable",
        )

    low = f"{req.title} {req.description}".lower()
    if any(w in low for w in ["ai-powered", "natural language", "slack", "sticky bottom drawer", "custom branded", "ai "]):
        return FeasibilityAssessment(
            req_id=req.req_id,
            classification="potential_custom_development",
            explanation="[Demo Mode] Feature exceeds standard out-of-the-box settings and requires custom development or webhook integration.",
            sources=kb_res.sources,
            knowledge_status=kb_res.status,
        )

    if kb_res.status == "answered" and kb_res.sources:
        if any(w in low for w in ["logo", "menu", "category", "sub-category", "stripe", "filter", "setting"]):
            return FeasibilityAssessment(
                req_id=req.req_id,
                classification="existing_configuration",
                explanation="[Demo Mode] Task 1 Knowledge Brain returned matching documentation indicating built-in configuration support.",
                sources=kb_res.sources,
                knowledge_status="answered",
            )
        return FeasibilityAssessment(
            req_id=req.req_id,
            classification="existing_feature_with_limitation",
            explanation="[Demo Mode] Related documentation found in Task 1 Knowledge Brain; minor customization or layout styling likely needed.",
            sources=kb_res.sources,
            knowledge_status="answered",
        )

    return FeasibilityAssessment(
        req_id=req.req_id,
        classification="needs_clarification",
        explanation="[Demo Mode] Task 1 Knowledge Brain lacked sufficient coverage in indexed articles; verify with product specialist before finalizing quote.",
        sources=kb_res.sources,
        knowledge_status=kb_res.status,
    )


def demo_build_scope(
    project_name: str,
    client_name: str,
    requirements: list[ExtractedRequirement],
    feasibility: list[FeasibilityAssessment],
) -> ScopeOfWork:
    feas_map = {f.req_id: f for f in feasibility}
    deliverables: list[DeliverableItem] = []
    agreed: list[str] = []
    exclusions: list[str] = [
        "Third-party subscription or API usage fees (e.g., Stripe, PayPal, Slack, or LLM APIs).",
        "Major features not explicitly listed in Agreed Deliverables require a separate change order.",
    ]
    open_qs: list[str] = []

    for r in requirements:
        f = feas_map.get(r.req_id)
        low = r.description.lower()
        if "remove " in low:
            exclusions.append(f"Removed per client instruction ({r.req_id}): {r.title}")
            continue
        agreed.append(f"{r.req_id}: {r.description}")
        if r.status == "unclear" or (f and f.classification == "needs_clarification"):
            open_qs.append(f"{r.req_id} ({r.title}): Clarify exact acceptance criteria and confirm built-in support.")
        deliverables.append(
            DeliverableItem(
                req_id=r.req_id,
                name=r.title,
                acceptance_criteria=f"Verified on staging environment by {client_name}: {r.description[:140]}",
                dependencies=[f.classification] if f else ["client_signoff"],
            )
        )

    return ScopeOfWork(
        project_objective=f"[Demo Mode] Deliver agreed platform improvements for {project_name} ({client_name}) maximizing built-in settings first.",
        current_problem="Client requested improvements to site search, UX, workflows, or integrations discussed in discovery.",
        agreed_requirements=agreed,
        proposed_solution="Apply native Knowledge Brain-verified configuration where available and scoped custom code only for verified gaps.",
        deliverables=deliverables,
        explicit_exclusions=exclusions,
        assumptions_and_dependencies=[
            "Client provides timely admin access, branding assets, and third-party API credentials.",
            "Final commercial commitment requires human reviewer approval.",
        ],
        client_responsibilities=[
            "Provide required credentials, test accounts, and branding assets within 3 business days.",
            "Review and sign off on staging deliverables.",
        ],
        open_questions_and_risks=open_qs or ["Confirm final staging sign-off window with client."],
    )


def demo_build_estimates(
    requirements: list[ExtractedRequirement],
    feasibility: list[FeasibilityAssessment],
    hourly_rate_usd: float,
) -> EstimateSummary:
    feas_map = {f.req_id: f for f in feasibility}
    tasks: list[TaskEstimate] = []
    idx = 1
    for r in requirements:
        if "remove " in r.description.lower():
            continue
        f = feas_map.get(r.req_id)
        cls = f.classification if f else "needs_clarification"
        if cls == "existing_configuration":
            low_h, lik_h, high_h = 1.0, 2.0, 3.0
            cat = "configuration"
            reason = "Supported via built-in platform settings per Task 1 KB; includes QA."
        elif cls == "existing_feature_with_limitation":
            low_h, lik_h, high_h = 3.0, 4.5, 7.0
            cat = "frontend"
            reason = "Extends existing feature with targeted CSS/JS or template adjustments."
        elif cls == "potential_custom_development":
            low_h, lik_h, high_h = 6.0, 10.0, 16.0
            cat = "backend"
            reason = "Custom development/integration beyond standard configuration."
        else:
            low_h, lik_h, high_h = 2.0, 4.0, 7.0
            cat = "integration"
            reason = "Includes technical discovery to confirm feasibility before implementation."

        tasks.append(
            TaskEstimate(
                task_id=f"TSK-{idx:02d}",
                req_id=r.req_id,
                task_name=r.title,
                category=cat,
                low_hours=low_h,
                likely_hours=lik_h,
                high_hours=high_h,
                reasoning=reason,
                assumptions="Pending human technical review.",
            )
        )
        idx += 1

    tot_low = round(sum(t.low_hours for t in tasks), 1)
    tot_likely = round(sum(t.likely_hours for t in tasks), 1)
    tot_high = round(sum(t.high_hours for t in tasks), 1)
    return EstimateSummary(
        tasks=tasks,
        total_low_hours=tot_low,
        total_likely_hours=tot_likely,
        total_high_hours=tot_high,
        hourly_rate_usd=hourly_rate_usd,
        estimated_likely_cost_usd=round(tot_likely * hourly_rate_usd, 2),
        pricing_assumptions=f"[Demo Mode] Estimate at ${hourly_rate_usd}/hr USD; excludes taxes & third-party API fees. Not valid until human-approved.",
    )


def demo_build_proposal(
    project_name: str,
    client_name: str,
    scope: ScopeOfWork,
    estimates: EstimateSummary,
    change_report: ChangeReport | None,
) -> str:
    deliv_lines = "\n".join(f"- **{d.req_id} {d.name}**: {d.acceptance_criteria}" for d in scope.deliverables)
    est_lines = "\n".join(
        f"| {t.task_id} | {t.task_name} | {t.low_hours}h | {t.likely_hours}h | {t.high_hours}h |"
        for t in estimates.tasks
    )
    change_section = ""
    if change_report:
        c_lines = "\n".join(
            f"- **[{c.change_type.upper()}] {c.req_id} {c.title}**: {c.detail} (Delta: {c.hours_delta_likely:+.1f}h"
            + (" — EXTRA QUOTE REQUIRED" if c.requires_extra_quote else "")
            + ")"
            for c in change_report.changes
        )
        change_section = (
            f"\n## Scope Changes Since Approved Baseline (v{change_report.baseline_version} -> v{change_report.new_version})\n"
            f"{change_report.summary}\n\n{c_lines}\n"
            f"**Net Hours Delta (Likely):** {change_report.total_hours_delta_likely:+.1f}h\n"
        )

    return (
        f"# Proposal: {project_name}\n"
        f"**Prepared for:** {client_name}\n"
        f"**Mode:** `[DEMO MODE — Local Structured Synthesis + Task 1 Knowledge Brain]`\n\n"
        f"## Executive Summary\n{scope.project_objective}\n\n"
        f"## Scope & Deliverables\n{deliv_lines}\n"
        f"{change_section}\n"
        f"## Effort & Cost Estimate\n"
        f"| Task | Deliverable | Low | Likely | High |\n|---|---|---|---|---|\n{est_lines}\n\n"
        f"**Total Likely Effort:** {estimates.total_likely_hours}h "
        f"(Range: {estimates.total_low_hours}h – {estimates.total_high_hours}h) · "
        f"**Estimated Cost:** ${estimates.estimated_likely_cost_usd:,.2f} USD (@ ${estimates.hourly_rate_usd}/hr)\n\n"
        f"## Open Questions & Risks\n"
        + "\n".join(f"- {q}" for q in scope.open_questions_and_risks)
        + "\n\n## Approval Gate\n**STATUS: PENDING HUMAN APPROVAL** — Do not send to client until reviewed and approved."
    )


def _tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", text.lower())
        if len(t) > 2 and t not in {"the", "and", "for", "with", "that", "this", "want", "need", "add", "client"}
    }


def demo_compare_baseline(
    baseline_payload: dict,
    new_requirements: list[ExtractedRequirement],
    baseline_version: int,
    new_version: int,
) -> ChangeReport:
    """Compare follow-up requirements against approved baseline (detecting added, modified, removed, out_of_scope)."""
    base_reqs = baseline_payload.get("requirements", [])
    changes: list[ScopeDiffItem] = []
    matched_base_ids: set[str] = set()

    for r in new_requirements:
        low = f"{r.title} {r.description}".lower()
        r_tok = _tokens(low)

        # Detect explicit removal
        if "remove " in low or "don't need" in low:
            best_b = None
            best_sim = 0.0
            for b in base_reqs:
                b_tok = _tokens(f"{b['title']} {b['description']}")
                sim = len(r_tok & b_tok) / max(1, len(r_tok | b_tok))
                if sim > best_sim:
                    best_sim = sim
                    best_b = b
            target_id = best_b["req_id"] if best_b and best_sim > 0.1 else r.req_id
            if best_b:
                matched_base_ids.add(best_b["req_id"])
            changes.append(
                ScopeDiffItem(
                    change_type="removed",
                    req_id=target_id,
                    title=r.title,
                    detail=f"Client requested removal: {r.description}",
                    hours_delta_likely=-3.0,
                    requires_extra_quote=False,
                )
            )
            continue

        # Detect explicit out-of-scope addition
        if any(w in low for w in ["outside our original", "wasn't in our first call", "ai-powered", "natural language search assistant"]):
            changes.append(
                ScopeDiffItem(
                    change_type="out_of_scope",
                    req_id=r.req_id,
                    title=r.title,
                    detail=f"New request outside approved baseline v{baseline_version}: {r.description}",
                    hours_delta_likely=12.0,
                    requires_extra_quote=True,
                )
            )
            continue

        # Match against baseline requirements
        best_b = None
        best_sim = 0.0
        for b in base_reqs:
            b_tok = _tokens(f"{b['title']} {b['description']}")
            sim = len(r_tok & b_tok) / max(1, len(r_tok | b_tok))
            if sim > best_sim:
                best_sim = sim
                best_b = b

        if best_b and best_sim >= 0.2:
            matched_base_ids.add(best_b["req_id"])
            if "modify" in low or "instead of" in low or "january 5" in low or "moved" in low:
                changes.append(
                    ScopeDiffItem(
                        change_type="modified",
                        req_id=best_b["req_id"],
                        title=r.title,
                        detail=f"Modified from baseline ({best_b['title']}): {r.description}",
                        hours_delta_likely=4.0,
                        requires_extra_quote=False,
                    )
                )
        else:
            changes.append(
                ScopeDiffItem(
                    change_type="added",
                    req_id=r.req_id,
                    title=r.title,
                    detail=f"New requirement added in follow-up: {r.description}",
                    hours_delta_likely=4.5,
                    requires_extra_quote=True,
                )
            )

    delta_total = round(sum(c.hours_delta_likely for c in changes), 1)
    return ChangeReport(
        baseline_version=baseline_version,
        new_version=new_version,
        summary=(
            f"[Demo Mode] Compared follow-up against approved baseline v{baseline_version}: "
            f"detected {len(changes)} scope change(s) with net {delta_total:+.1f}h likely impact."
        ),
        changes=changes,
        total_hours_delta_likely=delta_total,
    )
