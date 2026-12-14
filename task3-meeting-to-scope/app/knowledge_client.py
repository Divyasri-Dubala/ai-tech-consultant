"""Typed HTTP client calling Task 1 Knowledge Brain API for product feasibility checks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx

from app.config import settings


@dataclass
class FeasibilityKBResult:
    status: str  # answered | insufficient_evidence | unavailable
    answer: str
    sources: list[dict[str, str]] = field(default_factory=list)
    error_message: str | None = None


class KnowledgeBrainClient:
    """Calls Task 1 Knowledge Brain over HTTP; never duplicates Task 1 retrieval logic."""

    def __init__(self, base_url: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or settings.knowledge_api_url).rstrip("/")
        self.timeout = timeout

    async def check_capability(self, query: str, top_k: int = 4) -> FeasibilityKBResult:
        url = f"{self.base_url}/query"
        payload = {
            "question": query,
            "top_k": top_k,
            "mode": "hybrid",
            "include_images": False,
            "create_escalation_on_miss": False,
        }
        last_err = ""
        for attempt in range(1, 3):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    sources = [
                        {
                            "title": str(s.get("title", "")),
                            "url": str(s.get("url", "")),
                            "relevance": str(s.get("relevance", "")),
                        }
                        for s in data.get("sources", [])
                    ]
                    st = data.get("status", "insufficient_evidence")
                    if st == "error":
                        st = "unavailable"
                    return FeasibilityKBResult(
                        status=st,
                        answer=data.get("answer", ""),
                        sources=sources,
                    )
            except Exception as exc:
                last_err = str(exc)
                if attempt < 2:
                    await asyncio.sleep(0.4)

        return FeasibilityKBResult(
            status="unavailable",
            answer="",
            sources=[],
            error_message=f"Knowledge Brain unavailable: {last_err}",
        )
