"""Sitemap parser and manifest diffing for Brilliant Directories Solution Center."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from app.db import db_session, utc_now_iso


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    lastmod: str | None = None


@dataclass
class ManifestDiff:
    new_urls: list[SitemapEntry]
    changed_urls: list[SitemapEntry]
    unchanged_urls: list[SitemapEntry]
    removed_urls: list[str]
    total_urls: int


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_sitemap_xml(xml_text: str) -> tuple[list[SitemapEntry], list[str]]:
    """Parse sitemap XML, returning (article_entries, nested_sitemap_urls)."""
    root = ET.fromstring(xml_text)
    root_tag = _strip_ns(root.tag)
    entries: list[SitemapEntry] = []
    nested_sitemaps: list[str] = []

    if root_tag == "sitemapindex":
        for sm in root:
            if _strip_ns(sm.tag) != "sitemap":
                continue
            for child in sm:
                if _strip_ns(child.tag) == "loc" and child.text:
                    nested_sitemaps.append(child.text.strip())
    elif root_tag == "urlset":
        for url_el in root:
            if _strip_ns(url_el.tag) != "url":
                continue
            loc = None
            lastmod = None
            for child in url_el:
                name = _strip_ns(child.tag)
                if name == "loc" and child.text:
                    loc = child.text.strip()
                elif name == "lastmod" and child.text:
                    lastmod = child.text.strip()
            if loc and _is_valid_url(loc):
                entries.append(SitemapEntry(url=loc, lastmod=lastmod))

    return entries, nested_sitemaps


def _is_valid_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


async def fetch_sitemap_entries(
    sitemap_url: str,
    timeout: float = 20.0,
) -> list[SitemapEntry]:
    """Download and parse sitemap (including nested sitemapindex if present), deduplicated."""
    seen: dict[str, SitemapEntry] = {}
    headers = {"User-Agent": "AI-Tech-Consultant-KnowledgeBrain/1.0 (Capstone Educational Crawler)"}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
        resp = await client.get(sitemap_url)
        resp.raise_for_status()
        entries, nested = parse_sitemap_xml(resp.text)
        for e in entries:
            seen[e.url] = e

        for sub_url in nested:
            sub_resp = await client.get(sub_url)
            sub_resp.raise_for_status()
            sub_entries, _ = parse_sitemap_xml(sub_resp.text)
            for e in sub_entries:
                seen[e.url] = e

    # Prioritize article pages first so bounded crawls get real help articles
    all_entries = list(seen.values())
    all_entries.sort(
        key=lambda e: (0 if "/articles/" in e.url else 1, e.url)
    )
    return all_entries


def diff_against_manifest(
    entries: list[SitemapEntry],
    force_reprocess: bool = False,
    db_path: str | None = None,
) -> ManifestDiff:
    """Compare sitemap entries with stored manifest to identify new, changed, unchanged, removed."""
    now = utc_now_iso()
    sitemap_map = {e.url: e for e in entries}

    with db_session(db_path) as conn:
        rows = conn.execute("SELECT url, lastmod, status FROM manifest").fetchall()
        existing = {row["url"]: dict(row) for row in rows}

        new_urls: list[SitemapEntry] = []
        changed_urls: list[SitemapEntry] = []
        unchanged_urls: list[SitemapEntry] = []
        removed_urls: list[str] = []

        for url, entry in sitemap_map.items():
            prev = existing.get(url)
            if prev is None:
                new_urls.append(entry)
                conn.execute(
                    """
                    INSERT INTO manifest (url, lastmod, status, last_checked_at, updated_at)
                    VALUES (?, ?, 'new', ?, ?)
                    """,
                    (url, entry.lastmod, now, now),
                )
            else:
                lastmod_changed = (
                    entry.lastmod is not None
                    and prev["lastmod"] is not None
                    and entry.lastmod != prev["lastmod"]
                )
                needs_retry = prev["status"] in {"new", "changed", "failed", "removed"}
                if force_reprocess or lastmod_changed or needs_retry:
                    changed_urls.append(entry)
                    conn.execute(
                        """
                        UPDATE manifest
                        SET lastmod = ?, status = 'changed', last_checked_at = ?, updated_at = ?
                        WHERE url = ?
                        """,
                        (entry.lastmod, now, now, url),
                    )
                else:
                    unchanged_urls.append(entry)
                    conn.execute(
                        "UPDATE manifest SET last_checked_at = ? WHERE url = ?",
                        (now, url),
                    )

        for prev_url, prev_row in existing.items():
            if prev_url not in sitemap_map and prev_row["status"] != "removed":
                removed_urls.append(prev_url)
                conn.execute(
                    """
                    UPDATE manifest
                    SET status = 'removed', last_checked_at = ?, updated_at = ?
                    WHERE url = ?
                    """,
                    (now, now, prev_url),
                )
                conn.execute(
                    "UPDATE articles SET is_active = 0, updated_at = ? WHERE url = ?",
                    (now, prev_url),
                )
                conn.execute(
                    """
                    UPDATE chunks SET is_active = 0
                    WHERE article_url = ?
                    """,
                    (prev_url,),
                )
                conn.execute(
                    """
                    UPDATE images SET is_active = 0
                    WHERE article_url = ?
                    """,
                    (prev_url,),
                )

    return ManifestDiff(
        new_urls=new_urls,
        changed_urls=changed_urls,
        unchanged_urls=unchanged_urls,
        removed_urls=removed_urls,
        total_urls=len(entries),
    )
