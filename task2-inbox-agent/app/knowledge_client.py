"""Typed HTTP client for calling Task 1: Knowledge Brain API (no duplicated RAG logic)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx

from app.config import settings
from app.schemas import KnowledgeSourceRef


@dataclass
class KnowledgeQueryResult:
    status: str  # answered | insufficient_evidence | unavailable
    answer: str
    sources: list[KnowledgeSourceRef] = field(default_factory=list)
    needs_human: bool = True
    escalation_id: str | None = None
    error_message: str | None = None


class KnowledgeBrainClient:
    """Async client calling Task 1 Knowledge Brain over HTTP with retries and timeout handling."""

    def __init__(self, base_url: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or settings.knowledge_api_url).rstrip("/")
        self.timeout = timeout

    async def query(self, question: str, top_k: int = 4) -> KnowledgeQueryResult:
        url = f"{self.base_url}/query"
        payload = {
            "question": question,
            "top_k": top_k,
            "mode": "hybrid",
            "include_images": True,
            "create_escalation_on_miss": True,
        }

        last_err: str = ""
        for attempt in range(1, 3):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    sources = [
                        KnowledgeSourceRef(
                            title=s["title"],
                            url=s["url"],
                            relevance=float(s["relevance"]),
                        )
                        for s in data.get("sources", [])
                    ]
                    status = data.get("status", "insufficient_evidence")
                    if status == "error":
                        status = "unavailable"
                    return KnowledgeQueryResult(
                        status=status,
                        answer=data.get("answer", ""),
                        sources=sources,
                        needs_human=bool(data.get("needs_human", True)),
                        escalation_id=data.get("escalation_id"),
                    )
            except Exception as exc:
                last_err = str(exc)
                if attempt < 2:
                    await asyncio.sleep(0.4)

        return KnowledgeQueryResult(
            status="unavailable",
            answer="",
            sources=[],
            needs_human=True,
            error_message=f"Knowledge Brain unavailable: {last_err}",
        )
