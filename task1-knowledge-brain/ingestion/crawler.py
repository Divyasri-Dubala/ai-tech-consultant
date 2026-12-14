"""Polite, resumable, idempotent crawler for Brilliant Directories Solution Center."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass

import httpx

from app.config import settings
from app.db import db_session, new_id, utc_now_iso
from ingestion.parser import parse_article_html
from ingestion.sitemap import SitemapEntry, diff_against_manifest, fetch_sitemap_entries
from multimodal.vision import download_and_analyze_image
from retrieval.chunker import chunk_article
from retrieval.store import embed_texts


@dataclass
class CrawlSummary:
    run_id: str
    status: str
    total_urls: int
    added_count: int
    updated_count: int
    removed_count: int
    unchanged_count: int
    failed_count: int
    notes: str = ""


async def _fetch_with_retry(
    client: httpx.AsyncClient,
    url: str,
    max_attempts: int = 3,
) -> str:
    delay = 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.get(url)
            if resp.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            return resp.text
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            # Never retry 404/403/410 permanent client errors
            if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in {400, 401, 403, 404, 410}:
                raise
            if attempt == max_attempts:
                raise
            await asyncio.sleep(delay)
            delay *= 2.0
    raise RuntimeError(f"Unreachable retry loop for {url}")


async def _process_single_entry(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    entry: SitemapEntry,
    is_new: bool,
    process_images: bool,
    db_path: str | None = None,
) -> str:
    """Fetch, parse, analyze images, chunk, embed, and checkpoint one page."""
    async with semaphore:
        await asyncio.sleep(settings.crawl_delay_seconds)
        now = utc_now_iso()
        try:
            html = await _fetch_with_retry(client, entry.url)
        except Exception as exc:
            with db_session(db_path) as conn:
                conn.execute(
                    """
                    UPDATE manifest
                    SET status = 'failed', attempts = attempts + 1, last_error = ?, updated_at = ?
                    WHERE url = ?
                    """,
                    (str(exc)[:500], now, entry.url),
                )
            return "failed"

    parsed = parse_article_html(html, entry.url)

    # Check content hash idempotency
    with db_session(db_path) as conn:
        existing_article = conn.execute(
            "SELECT id, content_hash FROM articles WHERE url = ?", (entry.url,)
        ).fetchone()
        if existing_article and existing_article["content_hash"] == parsed.content_hash:
            conn.execute(
                """
                UPDATE manifest
                SET status = 'ingested', content_hash = ?, last_error = NULL, updated_at = ?
                WHERE url = ?
                """,
                (parsed.content_hash, now, entry.url),
            )
            return "unchanged"

        article_id = (
            existing_article["id"]
            if existing_article
            else f"ART-{hashlib.sha1(entry.url.encode('utf-8')).hexdigest()[:10]}"
        )

    # Analyze relevant images (limit to 4 per article to keep ingestion fast & respectful)
    url_to_image_id: dict[str, str] = {}
    image_descriptions: dict[str, str] = {}
    image_records: list[tuple] = []

    for idx, img in enumerate(parsed.images[:4]):
        img_id = f"{article_id}-img{idx:02d}"
        url_to_image_id[img.image_url] = img_id
        if process_images:
            vision = await download_and_analyze_image(
                image_url=img.image_url,
                article_title=parsed.title,
                section_heading=img.section_heading,
                nearby_text=img.nearby_text,
                alt_text=img.alt_text,
                enable_vision=settings.enable_vision,
            )
            image_descriptions[img_id] = vision.description
            image_records.append(
                (
                    img_id,
                    article_id,
                    parsed.url,
                    img.image_url,
                    vision.local_path,
                    img.alt_text,
                    img.nearby_text,
                    vision.description,
                    1 if vision.uncertain else 0,
                    vision.image_hash,
                    1,
                    now,
                )
            )
        else:
            desc = img.alt_text or img.nearby_text[:200]
            image_descriptions[img_id] = desc
            image_records.append(
                (
                    img_id,
                    article_id,
                    parsed.url,
                    img.image_url,
                    None,
                    img.alt_text,
                    img.nearby_text,
                    desc,
                    1,
                    "",
                    1,
                    now,
                )
            )

    chunks = chunk_article(
        article_id=article_id,
        parsed=parsed,
        url_to_image_id=url_to_image_id,
        image_descriptions=image_descriptions,
    )
    embeddings = embed_texts([c.content for c in chunks])

    sections_payload = [
        {"heading": s.heading, "text": s.text, "image_urls": s.image_urls}
        for s in parsed.sections
    ]

    with db_session(db_path) as conn:
        if existing_article:
            conn.execute(
                """
                UPDATE articles
                SET title = ?, category = ?, folder = ?, content_hash = ?,
                    content_text = ?, sections_json = ?, lastmod = ?,
                    is_active = 1, updated_at = ?
                WHERE id = ?
                """,
                (
                    parsed.title,
                    parsed.category,
                    parsed.folder,
                    parsed.content_hash,
                    parsed.content_text,
                    json.dumps(sections_payload),
                    entry.lastmod,
                    now,
                    article_id,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE article_id = ?", (article_id,))
            conn.execute("DELETE FROM images WHERE article_id = ?", (article_id,))
        else:
            conn.execute(
                """
                INSERT INTO articles (
                    id, url, title, category, folder, content_hash,
                    content_text, sections_json, lastmod, is_active, ingested_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    article_id,
                    parsed.url,
                    parsed.title,
                    parsed.category,
                    parsed.folder,
                    parsed.content_hash,
                    parsed.content_text,
                    json.dumps(sections_payload),
                    entry.lastmod,
                    now,
                    now,
                ),
            )

        for rec in image_records:
            conn.execute(
                """
                INSERT INTO images (
                    id, article_id, article_url, image_url, local_path,
                    alt_text, nearby_text, vision_description, uncertain,
                    image_hash, is_active, analyzed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rec,
            )

        for c, emb in zip(chunks, embeddings):
            conn.execute(
                """
                INSERT INTO chunks (
                    id, article_id, article_title, article_url, section_heading,
                    chunk_index, content, image_ids_json, embedding_json, is_active
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    c.chunk_id,
                    c.article_id,
                    c.article_title,
                    c.article_url,
                    c.section_heading,
                    c.chunk_index,
                    c.content,
                    json.dumps(c.image_ids),
                    json.dumps(emb),
                ),
            )

        conn.execute(
            """
            UPDATE manifest
            SET status = 'ingested', content_hash = ?, attempts = attempts + 1,
                last_error = NULL, updated_at = ?
            WHERE url = ?
            """,
            (parsed.content_hash, now, entry.url),
        )

    return "added" if is_new else "updated"


async def run_ingestion_job(
    max_pages: int | None = None,
    force_reprocess: bool = False,
    process_images: bool = True,
    db_path: str | None = None,
) -> CrawlSummary:
    """Execute a resumable, incremental sitemap crawl and indexing run."""
    run_id = new_id("ING")
    started_at = utc_now_iso()
    limit = max_pages or settings.crawl_max_pages

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO ingestion_runs (id, started_at, status)
            VALUES (?, ?, 'running')
            """,
            (run_id, started_at),
        )

    try:
        entries = await fetch_sitemap_entries(settings.sitemap_url)
        diff = diff_against_manifest(entries, force_reprocess=force_reprocess, db_path=db_path)

        to_process: list[tuple[SitemapEntry, bool]] = [
            *((e, True) for e in diff.new_urls),
            *((e, False) for e in diff.changed_urls),
        ][:limit]

        semaphore = asyncio.Semaphore(settings.crawl_concurrency)
        headers = {"User-Agent": "AI-Tech-Consultant-KnowledgeBrain/1.0"}
        added = 0
        updated = 0
        unchanged = len(diff.unchanged_urls)
        failed = 0

        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=headers) as client:
            tasks = [
                _process_single_entry(
                    client=client,
                    semaphore=semaphore,
                    entry=entry,
                    is_new=is_new,
                    process_images=process_images,
                    db_path=db_path,
                )
                for entry, is_new in to_process
            ]
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        for outcome in outcomes:
            if isinstance(outcome, Exception) or outcome == "failed":
                failed += 1
            elif outcome == "added":
                added += 1
            elif outcome == "updated":
                updated += 1
            elif outcome == "unchanged":
                unchanged += 1

        finished_at = utc_now_iso()
        notes = (
            f"Processed {len(to_process)} of {len(diff.new_urls) + len(diff.changed_urls)} "
            f"pending/changed URLs (limit={limit})."
        )
        with db_session(db_path) as conn:
            conn.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = ?, status = 'completed', total_urls = ?,
                    added_count = ?, updated_count = ?, removed_count = ?,
                    unchanged_count = ?, failed_count = ?, notes = ?
                WHERE id = ?
                """,
                (
                    finished_at,
                    diff.total_urls,
                    added,
                    updated,
                    len(diff.removed_urls),
                    unchanged,
                    failed,
                    notes,
                    run_id,
                ),
            )

        return CrawlSummary(
            run_id=run_id,
            status="completed",
            total_urls=diff.total_urls,
            added_count=added,
            updated_count=updated,
            removed_count=len(diff.removed_urls),
            unchanged_count=unchanged,
            failed_count=failed,
            notes=notes,
        )
    except Exception as exc:
        finished_at = utc_now_iso()
        with db_session(db_path) as conn:
            conn.execute(
                """
                UPDATE ingestion_runs
                SET finished_at = ?, status = 'failed', notes = ?
                WHERE id = ?
                """,
                (finished_at, str(exc)[:500], run_id),
            )
        raise
