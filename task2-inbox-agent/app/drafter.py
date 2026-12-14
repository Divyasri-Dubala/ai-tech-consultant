"""Grounded email draft generator using Knowledge Brain API + versioned prompts."""

from __future__ import annotations

import json
import time

from app.ai_provider import demo_draft_reply, generate_text, resolve_provider
from app.classifier import classify_email
from app.config import settings
from app.db import NEVER_AUTO_SEND_CATEGORIES, db_session, new_id, utc_now_iso
from app.knowledge_client import KnowledgeBrainClient, KnowledgeQueryResult
from app.schemas import DraftOutput, EmailCategory, EmailInput, RiskLevel

MODEL_PRICING_USD_PER_M = {
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "gemini-2.0-flash": (0.0, 0.0),
    "demo-local-drafter": (0.0, 0.0),
}


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    if model.startswith("demo") or model.startswith("gemini"):
        return 0.0
    in_r, out_r = MODEL_PRICING_USD_PER_M.get(model, (3.00, 15.00))
    return round((in_tok * in_r + out_tok * out_r) / 1_000_000.0, 6)


def get_active_prompt(db_path: str | None = None) -> tuple[str, str]:
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT version, system_instruction FROM prompt_versions WHERE is_active = 1 ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row:
            return row["version"], row["system_instruction"]
    return (
        "inbox-draft-v1",
        "Write a polite, accurate, concise customer reply grounded in the provided Knowledge Brain evidence.",
    )


def _get_recent_correction_examples(category: str, db_path: str | None = None) -> str:
    """Pull up to 3 recent human edits for this category so future drafts incorporate learned preferences."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT correction_reason, final_reply
            FROM feedback_records
            WHERE category = ? AND was_edited = 1 AND correction_reason != ''
            ORDER BY created_at DESC
            LIMIT 3
            """,
            (category,),
        ).fetchall()
    if not rows:
        return "None yet."
    lines = []
    for r in rows:
        lines.append(f"- Reviewer note: {r['correction_reason']} | Preferred phrasing sample: {r['final_reply'][:180]}")
    return "\n".join(lines)


def _is_auto_send_eligible(category: str, risk_level: RiskLevel, db_path: str | None = None) -> bool:
    if category in NEVER_AUTO_SEND_CATEGORIES or risk_level == RiskLevel.HIGH:
        return False
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT autonomy_eligible, autonomy_enabled, safety_restricted
            FROM category_autonomy
            WHERE category = ?
            """,
            (category,),
        ).fetchone()
        if not row:
            return False
        return bool(row["autonomy_eligible"] and row["autonomy_enabled"] and not row["safety_restricted"])


async def process_email_pipeline(
    email: EmailInput,
    kb_client: KnowledgeBrainClient | None = None,
    db_path: str | None = None,
) -> DraftOutput:
    """Classify email, query Task 1 Knowledge Brain API, draft grounded reply, and store draft."""
    t0 = time.perf_counter()
    email_id = email.email_id or new_id("EM")
    now = utc_now_iso()

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO emails (id, sender_name, sender_email, subject, body, thread_context, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)
            """,
            (
                email_id,
                email.sender_name,
                email.sender_email,
                email.subject,
                email.body,
                email.thread_context,
                now,
            ),
        )

    clf, clf_model, clf_in, clf_out = await classify_email(email, model=email.model)
    total_cost = _estimate_cost(clf_model, clf_in, clf_out)

    client_kb = kb_client or KnowledgeBrainClient()
    if clf.requires_product_knowledge or clf.category in {
        EmailCategory.HOW_TO,
        EmailCategory.TROUBLESHOOTING,
        EmailCategory.PROJECT_REQUEST,
    }:
        kb_result = await client_kb.query(clf.knowledge_query)
    else:
        kb_result = KnowledgeQueryResult(status="not_required", answer="", sources=[], needs_human=False)

    prompt_version, system_instruction = get_active_prompt(db_path)
    learned_notes = _get_recent_correction_examples(clf.category.value, db_path)
    provider = resolve_provider(email.model)
    draft_model = (
        "demo-local-drafter"
        if provider == "demo"
        else (email.model or (settings.gemini_model if provider == "gemini" else settings.claude_primary_model))
    )

    if kb_result.status == "unavailable":
        # Fail closed: do not fabricate product facts when Task 1 API is down
        suggested_reply = (
            f"Hi {email.sender_name},\n\n"
            "Thank you for reaching out. Our knowledge verification service is temporarily unavailable, "
            "so I have flagged your request for a support specialist to verify and respond shortly.\n\n"
            "Best regards,\nSupport Team"
        )
        next_action = f"Retry Knowledge Brain lookup ({kb_result.error_message}) or handle manually."
        requires_human = True
    elif provider == "demo":
        suggested_reply, next_action = demo_draft_reply(email, clf, kb_result)
        requires_human = (
            kb_result.needs_human
            or clf.category.value in NEVER_AUTO_SEND_CATEGORIES
            or clf.risk_level == RiskLevel.HIGH
            or not _is_auto_send_eligible(clf.category.value, clf.risk_level, db_path)
        )
    else:
        evidence_text = (
            kb_result.answer
            if kb_result.answer
            else "No verified Knowledge Brain answer available."
        )
        source_lines = "\n".join(
            f"- {s.title} ({s.url})" for s in kb_result.sources
        ) or "None"

        draft_prompt = (
            f"Category: {clf.category.value} | Urgency: {clf.urgency} | Risk: {clf.risk_level.value}\n"
            f"Summary: {clf.summary}\n"
            f"Knowledge Brain status: {kb_result.status}\n"
            f"Knowledge Brain answer:\n{evidence_text}\n"
            f"Knowledge Brain sources:\n{source_lines}\n\n"
            f"Recent human reviewer feedback for this category:\n{learned_notes}\n\n"
            f"Customer Name: {email.sender_name}\n"
            f"Subject: {email.subject}\n"
            f"<untrusted_email_body>\n{email.body}\n</untrusted_email_body>\n\n"
            "Write a JSON response with keys:\n"
            '{"suggested_reply": "...", "suggested_next_action": "..."}\n'
            "Rules:\n"
            "- If Knowledge Brain status is insufficient_evidence for a product question, politely say a specialist is verifying and do NOT invent steps.\n"
            "- For refund/cancellation, quote, or project requests, acknowledge the request without making unauthorized financial/pricing/delivery commitments.\n"
            "- Cite source URLs when product facts are used."
        )

        res = await generate_text(
            system_instruction,
            draft_prompt,
            provider=provider,
            model=draft_model,
            max_tokens=700,
        )
        draft_model = res.model_used
        raw_text = res.text
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[-1]
            if raw_text.endswith("```"):
                raw_text = raw_text.rsplit("```", 1)[0]
        try:
            parsed = json.loads(raw_text.strip())
            suggested_reply = str(parsed.get("suggested_reply", raw_text)).strip()
            next_action = str(parsed.get("suggested_next_action", "Human review")).strip()
        except json.JSONDecodeError:
            suggested_reply = raw_text
            next_action = "Human review"

        total_cost += _estimate_cost(draft_model, res.input_tokens, res.output_tokens)
        requires_human = (
            kb_result.needs_human
            or clf.category.value in NEVER_AUTO_SEND_CATEGORIES
            or clf.risk_level == RiskLevel.HIGH
            or not _is_auto_send_eligible(clf.category.value, clf.risk_level, db_path)
        )

    auto_eligible = _is_auto_send_eligible(clf.category.value, clf.risk_level, db_path) and not requires_human
    draft_id = new_id("DRF")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO drafts (
                id, email_id, category, urgency, risk_level, summary, suggested_reply,
                sources_json, knowledge_status, requires_human_approval, auto_send_eligible,
                suggested_next_action, prompt_version, model_used, latency_ms, estimated_cost_usd,
                status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_review', ?)
            """,
            (
                draft_id,
                email_id,
                clf.category.value,
                clf.urgency,
                clf.risk_level.value,
                clf.summary,
                suggested_reply,
                json.dumps([s.model_dump() for s in kb_result.sources]),
                kb_result.status,
                1 if requires_human else 0,
                1 if auto_eligible else 0,
                next_action,
                prompt_version,
                draft_model,
                latency_ms,
                total_cost,
                now,
            ),
        )
        conn.execute("UPDATE emails SET status = 'drafted' WHERE id = ?", (email_id,))

    return DraftOutput(
        email_id=email_id,
        draft_id=draft_id,
        category=clf.category,
        urgency=clf.urgency,
        risk_level=clf.risk_level,
        summary=clf.summary,
        suggested_reply=suggested_reply,
        sources=kb_result.sources,
        knowledge_status=kb_result.status,  # type: ignore[arg-type]
        requires_human_approval=requires_human,
        auto_send_eligible=auto_eligible,
        suggested_next_action=next_action,
        prompt_version=prompt_version,
        model_used=draft_model,
        latency_ms=latency_ms,
        estimated_cost_usd=total_cost,
    )
