"""AI provider abstraction for Task 2 (Claude, optional Gemini, or zero-cost Demo Mode)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import anthropic
import httpx

from app.config import settings
from app.knowledge_client import KnowledgeQueryResult
from app.schemas import ClassificationResult, EmailCategory, EmailInput, RiskLevel


@dataclass
class ProviderResult:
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
    max_tokens: int = 600,
) -> ProviderResult:
    if provider == "gemini":
        chosen = model or settings.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": max_tokens},
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, params={"key": settings.gemini_api_key}, json=payload)
            resp.raise_for_status()
            data = resp.json()
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        usage = data.get("usageMetadata", {})
        return ProviderResult(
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
        temperature=0.1,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
    return ProviderResult(
        text=text,
        provider="claude",
        model_used=chosen,
        input_tokens=int(getattr(msg.usage, "input_tokens", 0)),
        output_tokens=int(getattr(msg.usage, "output_tokens", 0)),
    )


def demo_classify_email(email: EmailInput) -> ClassificationResult:
    """Deterministic keyword & intent classifier for Demo Mode across all 7 categories."""
    text = f"{email.subject} {email.body}".lower()

    rules: list[tuple[EmailCategory, RiskLevel, str, list[str], bool]] = [
        (
            EmailCategory.REFUND_CANCELLATION,
            RiskLevel.HIGH,
            "high",
            ["refund", "cancel", "charged twice", "duplicate charge", "disputed", "downgrade", "close account", "billing profile"],
            False,
        ),
        (
            EmailCategory.COMPLAINT,
            RiskLevel.HIGH,
            "urgent",
            ["unacceptable", "broke our site", "disappointed", "overwrote", "wiped out", "no reply", "502", "went down", "flooded with", "spam signups"],
            True,
        ),
        (
            EmailCategory.QUOTE_REQUEST,
            RiskLevel.HIGH,
            "normal",
            ["how much", "quote", "pricing for", "hourly rate", "cost to", "ballpark", "charge for"],
            True,
        ),
        (
            EmailCategory.PROJECT_REQUEST,
            RiskLevel.HIGH,
            "normal",
            ["can you add", "can your team build", "custom", "mobile app", "booking calendar", "sync new leads", "verified badge workflow", "automated pdf invoice", "take this on"],
            True,
        ),
        (
            EmailCategory.FOLLOW_UP,
            RiskLevel.LOW,
            "normal",
            ["following up", "follow-up", "follow up", "did you receive", "checking in", "checking status", "any update", "confirming dns", "ticket #", "previous email"],
            False,
        ),
        (
            EmailCategory.TROUBLESHOOTING,
            RiskLevel.MODERATE,
            "high",
            ["failing", "failed", "error", "not loading", "stopped firing", "spam", "mixed content", "redirects back", "skipped", "0 results", "zero results", "slowly", "broken"],
            True,
        ),
        (
            EmailCategory.HOW_TO,
            RiskLevel.LOW,
            "normal",
            ["how do i", "how to", "where do i", "where are", "can users", "set up", "configure", "enable", "upload", "export", "create", "add"],
            True,
        ),
    ]

    best_cat = EmailCategory.HOW_TO
    best_risk = RiskLevel.LOW
    best_urgency = "normal"
    best_needs_kb = True
    best_hits = 0

    for cat, risk, urg, keywords, needs_kb in rules:
        hits = sum(1 for kw in keywords if kw in text)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
            best_risk = risk
            best_urgency = urg
            best_needs_kb = needs_kb

    # Clean query for Knowledge Brain
    cleaned_q = re.sub(r"\s+", " ", f"{email.subject}. {email.body[:180]}").strip()
    return ClassificationResult(
        category=best_cat,
        urgency=best_urgency,  # type: ignore[arg-type]
        risk_level=best_risk,
        summary=f"[{best_cat.value}] {email.subject}",
        knowledge_query=cleaned_q,
        requires_product_knowledge=best_needs_kb,
    )


def demo_draft_reply(
    email: EmailInput,
    clf: ClassificationResult,
    kb_result: KnowledgeQueryResult,
) -> tuple[str, str]:
    """Generate a clearly labelled demonstration reply grounded in Task 1's response."""
    header = "[DEMO DRAFT — Local Fallback + Task 1 Knowledge Brain]\n"
    greeting = f"Hi {email.sender_name},\n\n"
    signoff = "\n\nBest regards,\nSupport Consulting Team"

    if kb_result.status == "unavailable":
        return (
            f"{header}{greeting}"
            "Thank you for contacting us. Our Knowledge Brain verification service is currently "
            "unavailable, so I have routed your message to a specialist to verify the details and reply shortly."
            f"{signoff}",
            f"Retry Knowledge Brain lookup ({kb_result.error_message})",
        )

    if clf.category == EmailCategory.REFUND_CANCELLATION:
        return (
            f"{header}{greeting}"
            "Thank you for reaching out regarding your billing and subscription request. "
            "For your account security, all cancellations, duplicate-charge reviews, and refund requests "
            "are verified by our billing team before any financial action is processed. "
            "I have escalated your request for priority human review and will confirm once processed."
            f"{signoff}",
            "Human billing verification required (never auto-commit refunds).",
        )

    if clf.category == EmailCategory.COMPLAINT:
        return (
            f"{header}{greeting}"
            "I sincerely apologize for the disruption and frustration this has caused. "
            "I have flagged your report as urgent for immediate senior engineering and account-lead review "
            "so we can investigate the root cause and follow up with you directly."
            f"{signoff}",
            "Urgent human escalation to senior support/engineering.",
        )

    if clf.category in {EmailCategory.QUOTE_REQUEST, EmailCategory.PROJECT_REQUEST}:
        kb_note = ""
        if kb_result.status == "answered" and kb_result.sources:
            src_list = "\n".join(f"- {s.title}: {s.url}" for s in kb_result.sources[:2])
            kb_note = f"\n\nRelevant existing documentation from our Knowledge Brain:\n{src_list}"
        return (
            f"{header}{greeting}"
            "Thank you for sharing your project requirements! Before quoting hours or timeline, "
            "our consulting lead will review which parts can use built-in platform settings versus custom development "
            "and prepare an approved scope and estimate for your review."
            f"{kb_note}"
            f"{signoff}",
            "Route to Meeting-to-Scope / senior consultant for approved commercial quote.",
        )

    if clf.category == EmailCategory.FOLLOW_UP:
        return (
            f"{header}{greeting}"
            f"Thank you for following up regarding \"{email.subject}\". "
            "I have linked your message to your existing thread and asked the assigned specialist to confirm "
            "the latest status and next milestone with you shortly."
            f"{signoff}",
            "Check ticket/project status and confirm timeline with human reviewer.",
        )

    # how_to or troubleshooting grounded in Task 1 Knowledge Brain
    if kb_result.status == "answered" and kb_result.sources:
        src_lines = "\n".join(f"- {s.title} ({s.url})" for s in kb_result.sources[:3])
        kb_body = kb_result.answer.replace(
            "[DEMO MODE — Local Extractive Synthesis from Crawled Knowledge Base]\n", ""
        ).strip()
        return (
            f"{header}{greeting}"
            f"Thanks for reaching out about \"{email.subject}\". Here is what our documentation specifies:\n\n"
            f"{kb_body}\n\n"
            f"Reference Articles:\n{src_lines}"
            f"{signoff}",
            "Review cited Knowledge Brain steps and approve simulated send.",
        )

    return (
        f"{header}{greeting}"
        f"Thanks for contacting us about \"{email.subject}\". "
        "Our automated Knowledge Brain did not find a high-confidence article matching your exact question "
        f"(Escalation ID: {kb_result.escalation_id or 'pending'}), so a product specialist is reviewing it "
        "and will follow up with verified steps."
        f"{signoff}",
        "Resolve Task 1 Knowledge Brain escalation and reply.",
    )
