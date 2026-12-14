"""Screenshot downloading and Claude Vision description extraction."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from pathlib import Path

import anthropic
import httpx

from app.config import settings


@dataclass
class VisionResult:
    local_path: str | None
    image_hash: str
    description: str
    uncertain: bool


SUPPORTED_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _detect_media_type(url: str, content_type: str | None) -> str | None:
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        if ct in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
            return ct
    lower = url.lower().split("?", 1)[0]
    for ext, mime in SUPPORTED_MEDIA_TYPES.items():
        if lower.endswith(ext):
            return mime
    return "image/png"


async def download_and_analyze_image(
    image_url: str,
    article_title: str,
    section_heading: str,
    nearby_text: str,
    alt_text: str,
    enable_vision: bool = True,
) -> VisionResult:
    """Download screenshot locally and extract visible UI/setting details with Claude Vision."""
    headers = {"User-Agent": "AI-Tech-Consultant-KnowledgeBrain/1.0"}
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
            resp = await client.get(image_url)
            resp.raise_for_status()
            img_bytes = resp.content
            content_type = resp.headers.get("content-type")
    except Exception as exc:
        return VisionResult(
            local_path=None,
            image_hash="",
            description=f"[Image unavailable: {exc}]",
            uncertain=True,
        )

    if len(img_bytes) < 512:
        return VisionResult(
            local_path=None,
            image_hash="",
            description="[Skipped tiny non-informative image]",
            uncertain=True,
        )

    img_hash = hashlib.sha256(img_bytes).hexdigest()[:16]
    media_type = _detect_media_type(image_url, content_type)
    ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
    }.get(media_type or "image/png", ".png")

    local_file = Path(settings.images_dir) / f"{img_hash}{ext}"
    if not local_file.exists():
        local_file.write_bytes(img_bytes)

    provider = settings.active_provider()
    if not enable_vision or provider == "demo":
        fallback = (
            alt_text
            or (f"[Demo Mode — Context near screenshot] {nearby_text[:220]}" if nearby_text else "")
            or "Screenshot stored locally (multimodal vision API skipped in Demo Mode)."
        )
        return VisionResult(
            local_path=str(local_file),
            image_hash=img_hash,
            description=fallback,
            uncertain=True,
        )

    # Cap large images at 4.5MB for Claude Vision
    if len(img_bytes) > 4_500_000:
        return VisionResult(
            local_path=str(local_file),
            image_hash=img_hash,
            description=alt_text or "Image exceeds 4.5MB vision payload limit.",
            uncertain=True,
        )

    b64_data = base64.standard_b64encode(img_bytes).decode("ascii")
    prompt = (
        f"Article: {article_title}\n"
        f"Section: {section_heading}\n"
        f"Surrounding text: {nearby_text[:400]}\n"
        f"Alt text: {alt_text}\n\n"
        "Describe ONLY what is clearly visible in this help-center screenshot: "
        "menu paths, setting names, button labels, field values, toggle states, or error messages. "
        "If any text or label is blurry or unreadable, explicitly state 'UNCERTAIN:' rather than guessing. "
        "Keep it concise (2-4 sentences)."
    )

    try:
        client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        msg = await client.messages.create(
            model=settings.claude_fast_model,
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type or "image/png",
                                "data": b64_data,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", "") == "text"
        ).strip()
        uncertain = "UNCERTAIN" in text.upper()
        return VisionResult(
            local_path=str(local_file),
            image_hash=img_hash,
            description=text,
            uncertain=uncertain,
        )
    except Exception as exc:
        return VisionResult(
            local_path=str(local_file),
            image_hash=img_hash,
            description=f"[Vision extraction failed: {exc}] {alt_text}".strip(),
            uncertain=True,
        )
