"""Unit and API integration tests for Task 1: Knowledge Brain."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

TASK1_DIR = Path(__file__).resolve().parents[1]
if str(TASK1_DIR) not in sys.path:
    sys.path.insert(0, str(TASK1_DIR))

from app.db import db_session, init_db
from app.main import app
from ingestion.parser import parse_article_html
from ingestion.sitemap import SitemapEntry, diff_against_manifest, parse_sitemap_xml
from retrieval.chunker import chunk_article
from retrieval.store import retrieve_chunks


def test_parse_sitemap_and_manifest_diff(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test_kb.db")
    init_db(db_file)

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://support.brilliantdirectories.com/support/solutions/articles/1</loc><lastmod>2026-01-01</lastmod></url>
      <url><loc>https://support.brilliantdirectories.com/support/solutions/articles/2</loc><lastmod>2026-01-02</lastmod></url>
    </urlset>"""
    entries, nested = parse_sitemap_xml(xml)
    assert len(entries) == 2
    assert nested == []

    diff1 = diff_against_manifest(entries, db_path=db_file)
    assert len(diff1.new_urls) == 2
    assert len(diff1.removed_urls) == 0

    # Simulate article 1 ingested, article 2 removed on next day
    with db_session(db_file) as conn:
        conn.execute("UPDATE manifest SET status = 'ingested' WHERE url LIKE '%/1'")
    entries_day2 = [SitemapEntry(url=entries[0].url, lastmod="2026-01-01")]
    diff2 = diff_against_manifest(entries_day2, db_path=db_file)
    assert len(diff2.unchanged_urls) == 1
    assert len(diff2.removed_urls) == 1


def test_parse_html_and_chunk_with_images() -> None:
    html = """
    <html><body>
      <div class="breadcrumb"><a href="/a">Settings</a><a href="/b">Design</a></div>
      <h1 class="heading">How to Upload Website Logo</h1>
      <div class="article-body">
        <h2>Logo Settings</h2>
        <p>Go to Settings -> Design Settings -> General.</p>
        <img src="https://example.com/logo-screen.png" alt="Logo Upload Tab" />
        <table><tr><th>Plan</th><th>Max Size</th></tr><tr><td>Standard</td><td>2MB</td></tr></table>
      </div>
    </body></html>
    """
    parsed = parse_article_html(html, "https://support.brilliantdirectories.com/support/solutions/articles/99")
    assert parsed.title == "How to Upload Website Logo"
    assert len(parsed.images) == 1
    chunks = chunk_article(
        article_id="ART-test",
        parsed=parsed,
        url_to_image_id={"https://example.com/logo-screen.png": "ART-test-img00"},
        image_descriptions={"ART-test-img00": "Shows Upload Logo button under Header Tab."},
    )
    assert len(chunks) >= 1
    assert "Upload Logo button" in chunks[0].content
    assert "Standard | 2MB" in chunks[0].content


def test_escalation_flow_and_retrieval(tmp_path: Path, monkeypatch) -> None:
    db_file = str(tmp_path / "test_api.db")
    monkeypatch.setenv("FASTEMBED_LOCAL_ONLY", "1")
    monkeypatch.setattr("app.config.settings.db_path", db_file)
    monkeypatch.setattr("app.db.settings.db_path", db_file)
    init_db(db_file)

    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    # Query empty DB -> should abstain and create escalation
    q_res = client.post("/query", json={"question": "Does BD support cryptocurrency escrow?"})
    assert q_res.status_code == 200
    data = q_res.json()
    assert data["status"] == "insufficient_evidence"
    assert data["needs_human"] is True
    assert data["escalation_id"] is not None

    # Resolve escalation and verify expert answer becomes retrievable
    esc_id = data["escalation_id"]
    r_res = client.post(
        f"/escalations/{esc_id}/resolve",
        json={
            "expert_answer": "Native cryptocurrency escrow is not built-in; requires custom Stripe/Coinbase webhook integration.",
            "expert_evidence": "Verified with engineering team.",
            "reviewer": "senior-consultant",
            "is_universal": True,
        },
    )
    assert r_res.status_code == 200
    assert r_res.json()["status"] == "resolved"

    hits = retrieve_chunks("cryptocurrency escrow integration", top_k=3, mode="keyword", db_path=db_file)
    assert len(hits) >= 1
    assert "cryptocurrency escrow" in hits[0].content.lower()
