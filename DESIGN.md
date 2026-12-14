# System Design — AI Tech Consultant

## 1. The Business Problem in Plain English
Small software and SaaS agencies face price compression: website and feature work that sold for \$2,000 now sells for \$200. Coding is no longer the bottleneck—consultant time is. Every day, staff lose hours doing three repetitive jobs by hand:
1. Searching hundreds of changing help-center articles (and screenshots inside them) to answer product questions.
2. Reading customer emails, checking product facts, writing consistent replies, and tracking follow-ups.
3. Turning vague client calls ("make search better") into clear requirements, checking what the product already does out of the box, estimating hours, and catching scope creep after follow-up meetings.

Instead of building three disconnected chatbots, we built **one shared Knowledge Brain API** and two downstream applications that call it over HTTP. When a help article updates or a human expert resolves an escalation in Task 1, both the Inbox Agent and Meeting-to-Scope immediately benefit without duplicating ingestion or retrieval code.

## 2. Architecture Diagram

```mermaid
flowchart LR
    UI["Unified Web UI (:8000)"] --> T1["Task 1: Knowledge Brain API (:8001)"]
    UI --> T2["Task 2: Inbox Agent API (:8002)"]
    UI --> T3["Task 3: Meeting-to-Scope API (:8003)"]

    T2 -- "HTTP POST /query" --> T1
    T3 -- "HTTP POST /query" --> T1

    subgraph Task1["Task 1 (Python / FastAPI)"]
        SM["Sitemap Diff & Polite Crawler"] --> PR["HTML + Claude Vision Parser"]
        PR --> RET["Hybrid Store (fastembed + BM25 + RRF)"]
        RET --> QA["Claude RAG Q&A + Escalation"]
    end

    subgraph Task2["Task 2 (Python / FastAPI)"]
        CLF["Email Classifier (7 categories)"] --> DRF["Versioned Drafter + Policy Guard"]
        DRF --> REV["Human Review & 20-Streak Tracker"]
    end

    subgraph Task3["Task 3 (Python / FastAPI)"]
        A1["1. Transcript Analyst"] --> A2["2. Feasibility Agent"]
        A2 --> A3["3. Scope Agent"]
        A3 --> A4["4. Estimation Agent"]
        A4 --> A5["5. Proposal + Baseline Diff"]
    end
```

## 3. Key Design Choices & Rationale

### Language Choice (Strict Python Across All Three Tasks)
The brief designates Python for Tasks 1 and 3 and TypeScript (or Python without mixing languages) for Task 2. Because Node.js/npm was not installed on the target Windows workstation and we had under three hours to deliver a tested, runnable system, Task 2 is implemented entirely in strictly typed Python (`FastAPI`, `Pydantic v2`, `httpx`, `pytest`) with zero language mixing. Every endpoint has explicit request/response schemas.

### Task 1: Knowledge Brain
- **Polite, Resumable Crawling**: Uses `asyncio.Semaphore(3)` plus a configurable `0.5s` delay between requests and exponential backoff retries on `429/5xx` (never retrying `404/403/410`). Every URL's status, content hash, and attempt count is persisted in SQLite (`manifest` table) so interrupted crawls resume cleanly and unchanged pages are skipped.
- **Multimodal Screenshots**: Support articles often hide exact menu paths and button labels inside screenshots. `ingestion/parser.py` keeps each image paired with its section heading and nearby text; `multimodal/vision.py` downloads images locally and asks Claude Vision to extract visible UI labels while explicitly flagging `UNCERTAIN:` if text is blurry.
- **Hybrid Retrieval**: Combines dense semantic embeddings (`fastembed` `BAAI/bge-small-en-v1.5`) with `BM25Okapi` keyword scoring (plus a token-overlap fallback when corpus size $N \le 3$ where BM25 IDF turns negative) fused via Reciprocal Rank Fusion (RRF). Why SQLite + local embeddings instead of external Pinecone/Postgres? Zero external database setup enables one-command startup (`python run.py`) while keeping vectors, chunks, and manifest ACID-consistent.
- **Honest Abstention & Expert Loop**: If retrieval score $< 0.08$ or Claude marks `sufficient_evidence: false`, Task 1 returns `insufficient_evidence`, refuses to hallucinate, and logs an `ESC-*` ticket. When a human expert resolves it, universal answers are embedded into `expert_knowledge` and immediately become searchable.

### Task 2: Inbox Agent
- **API-Only Dependency**: `app/knowledge_client.py` calls Task 1's `POST /query` over HTTP with retries and fail-closed degradation—if Task 1 is offline, Task 2 states the knowledge service is unavailable rather than inventing product steps.
- **20-Consecutive-Approval Rule + Hard Safety Locks**: Tracks `consecutive_unchanged` per category by comparing normalized draft text against the final sent text (`texts_match_unchanged`). Any edit, rejection, or escalation resets the streak to `0` and revokes `autonomy_enabled`. High-risk categories (`refund_cancellation`, `complaint`, `quote_request`, `project_request`) are permanently `safety_restricted` and can never auto-send regardless of streak.
- **Idempotent Simulated Delivery**: `send_log` keys on `idempotency_key` so retries never double-send. Email delivery is simulated locally in SQLite rather than wired to SMTP/Gmail.

### Task 3: Meeting to Scope
- **Five Single-Purpose Agents**: Separating `TranscriptAnalystAgent`, `ProductFeasibilityAgent`, `ScopeAgent`, `EstimationAgent`, and `ProposalAndReviewAgent` prevents one giant prompt from conflating client wishes with confirmed capabilities. Calling Task 1 in Step 2 identifies `existing_configuration` features (1–3h config) before estimating custom builds.
- **Long Transcript Handling**: `chunk_transcript` splits large transcripts into overlapping speaker-preserving windows (`5500` chars, `4`-line overlap) and merges deduplicated requirements with verbatim `source_quote` evidence.
- **Baseline Diff & Approval Gate**: Follow-up meetings (Meeting C) compare against the **approved baseline version** (`approved_baseline_version`), not an unapproved draft, classifying items as `added`, `modified`, `removed`, or `out_of_scope` with hours delta. Nothing can be sent to clients until `approval_status == "approved"`.

## 4. Model Choices
- **Primary Synthesis & Reasoning (`claude-3-5-sonnet-latest`)**: Used for RAG Q&A synthesis, customer reply drafting, and complex scope/estimation/diff reasoning where instruction-following and nuance matter most.
- **Fast Classification & Vision Extraction (`claude-3-5-haiku-latest`)**: Used for email triage (7-way JSON classification), screenshot UI text extraction, and per-requirement feasibility classification to cut latency and cost on high-frequency structured steps.

## 5. Features Intentionally Dropped & What Breaks Next
- **Dropped**: Live OAuth Gmail/SMTP sending (simulated in `send_log` for safety), external vector DB server (replaced with SQLite + `fastembed`), and full 500+ page crawl on startup (default batch cap `30` pages for speed; configurable via UI or `CRAWL_MAX_PAGES`).
- **Known Limitations & Next Steps**:
  1. Single-file SQLite WAL handles moderate agency volume cleanly, but multi-worker production deployment should migrate to PostgreSQL + `pgvector`.
  2. Email delivery and Slack/CRM webhooks are simulated; adding an outbound adapter behind an explicit feature flag is the next step after evaluation sign-off.
  3. Automatic prompt rewriting from human edits currently injects the top-3 recent correction notes into context; adding offline regression gating before activating a new `prompt_versions` row will harden self-improvement.
