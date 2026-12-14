"""Hybrid retrieval store (dense vector embeddings + BM25 keyword search + RRF)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.db import db_session

_EMBEDDER = None
_EMBEDDER_FAILED = False


def _get_embedder():
    global _EMBEDDER, _EMBEDDER_FAILED
    if _EMBEDDER_FAILED:
        return None
    if _EMBEDDER is None:
        try:
            import os
            from fastembed import TextEmbedding

            # Avoid long network retry sleeps when running offline or in unit tests
            local_only = os.getenv("FASTEMBED_LOCAL_ONLY", "0") == "1"
            _EMBEDDER = TextEmbedding(
                model_name=settings.embedding_model_name,
                local_files_only=local_only,
            )
        except Exception:
            _EMBEDDER_FAILED = True
            return None
    return _EMBEDDER


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute normalized dense embeddings using fastembed (or empty vectors if unavailable)."""
    if not texts:
        return []
    embedder = _get_embedder()
    if embedder is None:
        return [[] for _ in texts]
    vectors = list(embedder.embed(texts))
    return [np.asarray(v, dtype=float).tolist() for v in vectors]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class RetrievedChunk:
    chunk_id: str
    article_id: str
    article_title: str
    article_url: str
    section_heading: str
    content: str
    image_ids: list[str]
    score: float
    is_expert_knowledge: bool = False


def retrieve_chunks(
    query: str,
    top_k: int = 5,
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
    db_path: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top_k relevant chunks from active articles and approved expert knowledge."""
    with db_session(db_path) as conn:
        chunk_rows = conn.execute(
            """
            SELECT c.id, c.article_id, c.article_title, c.article_url,
                   c.section_heading, c.content, c.image_ids_json, c.embedding_json
            FROM chunks c
            JOIN articles a ON a.id = c.article_id
            WHERE c.is_active = 1 AND a.is_active = 1
            """
        ).fetchall()

        expert_rows = conn.execute(
            """
            SELECT id, escalation_id, question, answer, evidence, version, embedding_json
            FROM expert_knowledge
            WHERE is_active = 1
            """
        ).fetchall()

    candidates: list[dict] = []
    for r in chunk_rows:
        candidates.append(
            {
                "chunk_id": r["id"],
                "article_id": r["article_id"],
                "article_title": r["article_title"],
                "article_url": r["article_url"],
                "section_heading": r["section_heading"],
                "content": r["content"],
                "image_ids": json.loads(r["image_ids_json"] or "[]"),
                "embedding": json.loads(r["embedding_json"] or "[]"),
                "is_expert_knowledge": False,
            }
        )

    for e in expert_rows:
        expert_text = (
            f"Human Expert Verified Answer (v{e['version']})\n"
            f"Question: {e['question']}\n"
            f"Answer: {e['answer']}\n"
            f"Evidence: {e['evidence']}"
        )
        candidates.append(
            {
                "chunk_id": e["id"],
                "article_id": e["escalation_id"],
                "article_title": f"Expert Knowledge: {e['question'][:60]}",
                "article_url": f"internal://expert-knowledge/{e['id']}",
                "section_heading": "Human Expert Resolution",
                "content": expert_text,
                "image_ids": [],
                "embedding": json.loads(e["embedding_json"] or "[]"),
                "is_expert_knowledge": True,
            }
        )

    if not candidates:
        return []

    n = len(candidates)
    query_tokens = _tokenize(query)

    # Keyword BM25 + token-overlap fallback (handles small N=1..3 corpora where BM25 IDF <= 0)
    bm25_scores = np.zeros(n, dtype=float)
    if mode in {"keyword", "hybrid"} and query_tokens:
        q_set = set(query_tokens)
        corpus = [_tokenize(c["content"]) for c in candidates]
        overlap_scores = np.asarray(
            [len(q_set & set(doc)) / max(1, len(q_set)) for doc in corpus],
            dtype=float,
        )
        bm25 = BM25Okapi(corpus)
        raw_bm25 = np.asarray(bm25.get_scores(query_tokens), dtype=float)
        raw_bm25 = np.maximum(0.0, raw_bm25)
        max_b = float(np.max(raw_bm25)) if n else 0.0
        if max_b > 0:
            bm25_scores = 0.75 * (raw_bm25 / max_b) + 0.25 * overlap_scores
        else:
            bm25_scores = overlap_scores

    # Semantic cosine scores
    sem_scores = np.zeros(n, dtype=float)
    if mode in {"semantic", "hybrid"}:
        q_vecs = embed_texts([query])
        q_vec = np.asarray(q_vecs[0], dtype=float) if q_vecs and q_vecs[0] else None
        if q_vec is not None and np.linalg.norm(q_vec) > 0:
            q_norm = q_vec / np.linalg.norm(q_vec)
            for idx, c in enumerate(candidates):
                emb = c["embedding"]
                if emb:
                    v = np.asarray(emb, dtype=float)
                    v_norm = np.linalg.norm(v)
                    if v_norm > 0:
                        cos = float(np.dot(q_norm, v / v_norm))
                        sem_scores[idx] = max(0.0, cos)

    # Combine via weighted score + Reciprocal Rank Fusion
    if mode == "keyword":
        final_scores = bm25_scores
    elif mode == "semantic":
        final_scores = sem_scores
    else:
        sem_ranks = np.argsort(-sem_scores)
        kw_ranks = np.argsort(-bm25_scores)
        rrf = np.zeros(n, dtype=float)
        k_rrf = 60.0
        for rank_pos, idx in enumerate(sem_ranks):
            if sem_scores[idx] > 0:
                rrf[idx] += 1.0 / (k_rrf + rank_pos + 1)
        for rank_pos, idx in enumerate(kw_ranks):
            if bm25_scores[idx] > 0:
                rrf[idx] += 1.0 / (k_rrf + rank_pos + 1)
        max_rrf = float(np.max(rrf)) if np.max(rrf) > 0 else 1.0
        # Gate RRF by actual raw lexical/semantic match strength so zero-overlap queries don't inflate
        base_strength = 0.6 * sem_scores + 0.4 * bm25_scores
        final_scores = 0.65 * base_strength + 0.35 * (rrf / max_rrf) * np.minimum(1.0, base_strength * 2.0)

    top_indices = np.argsort(-final_scores)[:top_k]
    results: list[RetrievedChunk] = []
    for idx in top_indices:
        score = float(final_scores[idx])
        if score <= 0.01:
            continue
        c = candidates[int(idx)]
        results.append(
            RetrievedChunk(
                chunk_id=c["chunk_id"],
                article_id=c["article_id"],
                article_title=c["article_title"],
                article_url=c["article_url"],
                section_heading=c["section_heading"],
                content=c["content"],
                image_ids=c["image_ids"],
                score=min(1.0, round(score, 4)),
                is_expert_knowledge=c["is_expert_knowledge"],
            )
        )
    return results
