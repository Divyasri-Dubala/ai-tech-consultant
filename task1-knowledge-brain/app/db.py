"""SQLite persistence layer for Knowledge Brain (manifest, articles, chunks, images, escalations)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from app.config import settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path or settings.db_path, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session(db_path: str | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> None:
    """Initialize all SQLite tables for Task 1."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS manifest (
                url TEXT PRIMARY KEY,
                lastmod TEXT,
                status TEXT NOT NULL DEFAULT 'new',
                content_hash TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                last_checked_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS articles (
                id TEXT PRIMARY KEY,
                url TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT '',
                folder TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                content_text TEXT NOT NULL,
                sections_json TEXT NOT NULL,
                lastmod TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                ingested_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                article_id TEXT NOT NULL,
                article_title TEXT NOT NULL,
                article_url TEXT NOT NULL,
                section_heading TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                image_ids_json TEXT NOT NULL DEFAULT '[]',
                embedding_json TEXT NOT NULL DEFAULT '[]',
                is_active INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (article_id) REFERENCES articles(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                article_id TEXT NOT NULL,
                article_url TEXT NOT NULL,
                image_url TEXT NOT NULL,
                local_path TEXT,
                alt_text TEXT NOT NULL DEFAULT '',
                nearby_text TEXT NOT NULL DEFAULT '',
                vision_description TEXT NOT NULL DEFAULT '',
                uncertain INTEGER NOT NULL DEFAULT 0,
                image_hash TEXT NOT NULL DEFAULT '',
                is_active INTEGER NOT NULL DEFAULT 1,
                analyzed_at TEXT,
                FOREIGN KEY (article_id) REFERENCES articles(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS escalations (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                retrieved_context_json TEXT NOT NULL DEFAULT '[]',
                reason TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open',
                expert_answer TEXT,
                expert_evidence TEXT,
                reviewer TEXT,
                is_universal INTEGER NOT NULL DEFAULT 1,
                expires_at TEXT,
                created_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS expert_knowledge (
                id TEXT PRIMARY KEY,
                escalation_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                evidence TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL DEFAULT 1,
                embedding_json TEXT NOT NULL DEFAULT '[]',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (escalation_id) REFERENCES escalations(id)
            );

            CREATE TABLE IF NOT EXISTS ingestion_runs (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                total_urls INTEGER NOT NULL DEFAULT 0,
                added_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                removed_count INTEGER NOT NULL DEFAULT 0,
                unchanged_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_active ON chunks(is_active);
            CREATE INDEX IF NOT EXISTS idx_articles_active ON articles(is_active);
            CREATE INDEX IF NOT EXISTS idx_images_article ON images(article_id, is_active);
            CREATE INDEX IF NOT EXISTS idx_escalations_status ON escalations(status);
            """
        )


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def get_stats(db_path: str | None = None) -> dict[str, Any]:
    with db_session(db_path) as conn:
        active_articles = conn.execute(
            "SELECT COUNT(*) FROM articles WHERE is_active = 1"
        ).fetchone()[0]
        active_chunks = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE is_active = 1"
        ).fetchone()[0]
        analyzed_images = conn.execute(
            "SELECT COUNT(*) FROM images WHERE is_active = 1 AND vision_description != ''"
        ).fetchone()[0]
        open_escalations = conn.execute(
            "SELECT COUNT(*) FROM escalations WHERE status = 'open'"
        ).fetchone()[0]
        latest_run = conn.execute(
            "SELECT * FROM ingestion_runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return {
            "active_articles": active_articles,
            "active_chunks": active_chunks,
            "analyzed_images": analyzed_images,
            "open_escalations": open_escalations,
            "latest_run": dict(latest_run) if latest_run else None,
        }


def create_escalation(
    question: str,
    reason: str,
    retrieved_context: list[dict[str, str]] | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    esc_id = new_id("ESC")
    now = utc_now_iso()
    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO escalations (id, question, retrieved_context_json, reason, status, created_at)
            VALUES (?, ?, ?, ?, 'open', ?)
            """,
            (esc_id, question, json.dumps(retrieved_context or []), reason, now),
        )
        row = conn.execute("SELECT * FROM escalations WHERE id = ?", (esc_id,)).fetchone()
        return dict(row)
