"""Heading-aware document chunker preserving tables, prerequisites, and image references."""

from __future__ import annotations

from dataclasses import dataclass, field

from ingestion.parser import ParsedArticle


@dataclass
class ArticleChunk:
    chunk_id: str
    article_id: str
    article_title: str
    article_url: str
    section_heading: str
    chunk_index: int
    content: str
    image_ids: list[str] = field(default_factory=list)


def chunk_article(
    article_id: str,
    parsed: ParsedArticle,
    url_to_image_id: dict[str, str],
    image_descriptions: dict[str, str],
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[ArticleChunk]:
    """Split a parsed article by section boundaries while keeping tables & image context attached."""
    chunks: list[ArticleChunk] = []
    chunk_counter = 0

    for section in parsed.sections:
        sec_text = section.text.strip()
        # Append image descriptions into searchable section text so screenshots are retrievable!
        sec_image_ids: list[str] = []
        img_notes: list[str] = []
        for img_url in section.image_urls:
            img_id = url_to_image_id.get(img_url)
            if img_id:
                sec_image_ids.append(img_id)
                desc = image_descriptions.get(img_id, "").strip()
                if desc:
                    img_notes.append(f"[Screenshot {img_id}: {desc}]")

        combined = sec_text
        if img_notes:
            combined = f"{sec_text}\n\n" + "\n".join(img_notes)
        combined = combined.strip()
        if not combined:
            continue

        # If section fits in max_chars, keep it intact (preserves prerequisites + tables together)
        if len(combined) <= max_chars:
            chunks.append(
                ArticleChunk(
                    chunk_id=f"{article_id}-c{chunk_counter:03d}",
                    article_id=article_id,
                    article_title=parsed.title,
                    article_url=parsed.url,
                    section_heading=section.heading,
                    chunk_index=chunk_counter,
                    content=f"Title: {parsed.title}\nSection: {section.heading}\n\n{combined}",
                    image_ids=sec_image_ids,
                )
            )
            chunk_counter += 1
            continue

        # Split long sections on paragraph/line boundaries with limited overlap
        paragraphs = [p.strip() for p in combined.split("\n") if p.strip()]
        buf: list[str] = []
        buf_len = 0

        for para in paragraphs:
            if buf and buf_len + len(para) + 1 > max_chars:
                chunk_body = "\n".join(buf)
                chunks.append(
                    ArticleChunk(
                        chunk_id=f"{article_id}-c{chunk_counter:03d}",
                        article_id=article_id,
                        article_title=parsed.title,
                        article_url=parsed.url,
                        section_heading=section.heading,
                        chunk_index=chunk_counter,
                        content=f"Title: {parsed.title}\nSection: {section.heading}\n\n{chunk_body}",
                        image_ids=sec_image_ids,
                    )
                )
                chunk_counter += 1
                # Keep small overlap from the tail of the previous buffer
                overlap_tail = chunk_body[-overlap_chars:].strip()
                buf = [overlap_tail] if overlap_tail else []
                buf_len = len(overlap_tail)

            buf.append(para)
            buf_len += len(para) + 1

        if buf:
            chunk_body = "\n".join(buf)
            chunks.append(
                ArticleChunk(
                    chunk_id=f"{article_id}-c{chunk_counter:03d}",
                    article_id=article_id,
                    article_title=parsed.title,
                    article_url=parsed.url,
                    section_heading=section.heading,
                    chunk_index=chunk_counter,
                    content=f"Title: {parsed.title}\nSection: {section.heading}\n\n{chunk_body}",
                    image_ids=sec_image_ids,
                )
            )
            chunk_counter += 1

    return chunks
