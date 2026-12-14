"""AI provider abstraction for Task 1 supporting Claude, optional Gemini, and zero-cost Demo Mode."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import anthropic
import httpx

from app.config import settings
from retrieval.store import RetrievedChunk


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


async def generate_with_gemini(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    max_tokens: int = 900,
) -> ProviderTextResult:
    chosen = model or settings.gemini_model
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_tokens},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, params={"key": settings.gemini_api_key}, json=payload)
        resp.raise_for_status()
        data = resp.json()
    candidates = data.get("candidates", [])
    text = ""
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
    usage = data.get("usageMetadata", {})
    return ProviderTextResult(
        text=text.strip(),
        provider="gemini",
        model_used=chosen,
        input_tokens=int(usage.get("promptTokenCount", 0)),
        output_tokens=int(usage.get("candidatesTokenCount", 0)),
    )


async def generate_with_claude(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    max_tokens: int = 900,
) -> ProviderTextResult:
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


def synthesize_demo_kb_answer(question: str, chunks: list[RetrievedChunk]) -> dict:
    """
    Deterministic extractive synthesis from real retrieved Knowledge Brain chunks.
    Never fabricates facts or pretends to be Claude.
    """
    stopwords = {
        "how", "what", "when", "where", "does", "can", "the", "and", "for", "with",
        "this", "that", "from", "into", "your", "our", "are", "was", "were", "will",
        "brilliant", "directories", "directory", "website", "site", "platform",
        "support", "article", "feature", "features", "help", "option", "using",
    }
    q_tokens = {
        t
        for t in re.findall(r"[a-z0-9]+", question.lower())
        if len(t) > 2 and t not in stopwords
    }

    if not chunks:
        return {
            "sufficient_evidence": False,
            "answer": "[DEMO MODE — Local Extractive Synthesis] No matching articles were found in the Knowledge Brain.",
            "cited_chunk_ids": [],
            "confidence": 0.0,
        }

    top = chunks[0]
    top_tokens = set(re.findall(r"[a-z0-9]+", top.content.lower()))
    overlap = len(q_tokens & top_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0

    # Strict abstention gate on specific (non-boilerplate) terms so unsupported questions escalate
    if top.score < 0.22 or (q_tokens and overlap < 0.34):
        return {
            "sufficient_evidence": False,
            "answer": (
                "[DEMO MODE — Local Extractive Synthesis] Insufficient evidence in the currently "
                "indexed articles to answer reliably. Escalating to a human expert."
            ),
            "cited_chunk_ids": [],
            "confidence": round(min(0.4, top.score), 2),
        }

    # Select top 1-2 relevant chunks that genuinely share topic overlap or high score
    selected: list[RetrievedChunk] = [top]
    for c in chunks[1:3]:
        c_tokens = set(re.findall(r"[a-z0-9]+", c.content.lower()))
        c_overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
        if c.score >= 0.35 or c_overlap >= 0.35:
            selected.append(c)

    excerpts: list[str] = []
    for c in selected:
        # Strip repetitive Title/Section prefix lines for clean readable summary
        body_lines = [
            ln.strip()
            for ln in c.content.splitlines()
            if ln.strip() and not ln.startswith("Title:") and not ln.startswith("Section:")
        ]
        snippet = " ".join(body_lines)[:420].strip()
        excerpts.append(f"- From '{c.article_title}' ({c.section_heading}): {snippet}")

    answer_text = (
        "[DEMO MODE — Local Extractive Synthesis from Crawled Knowledge Base]\n"
        "Based on the retrieved Brilliant Directories documentation:\n\n"
        + "\n".join(excerpts)
        + "\n\n(Note: Running in zero-cost Demo Mode without paid LLM API calls; verify cited source links below.)"
    )
    return {
        "sufficient_evidence": True,
        "answer": answer_text,
        "cited_chunk_ids": [c.chunk_id for c in selected],
        "confidence": round(min(0.95, max(0.35, top.score)), 2),
    }
