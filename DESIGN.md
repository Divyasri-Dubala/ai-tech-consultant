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

    subgraph Providers["AI Provider Abstraction (per task)"]
        P["resolve_provider(): Claude | Gemini Free | Demo Fallback"]
    end

    subgraph Task1["Task 1 (Python / FastAPI)"]
        SM["Sitemap Diff & Polite Crawler"] --> PR["HTML + Vision / Alt Parser"]
        PR --> RET["Hybrid Store (fastembed + BM25 + RRF)"]
        RET --> QA["Q&A Synthesis + Escalation"]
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

### AI Provider Abstraction & Zero-Cost `DEMO_MODE`
To guarantee the system starts and demonstrates every workflow without requiring paid API credits, each task implements an `app/ai_provider.py` abstraction supporting three backends via `AI_PROVIDER=auto|claude|gemini|demo`:
1. **Claude (`ANTHROPIC_API_KEY`)**: Primary LLM design using `claude-3-5-sonnet-latest` for reasoning/synthesis and `claude-3-5-haiku-latest` for high-frequency classification and vision extraction.
2. **Gemini Free Tier (`GEMINI_API_KEY`)**: Optional zero-cost cloud LLM fallback via Gemini's REST API (`gemini-2.0-flash`) when no Anthropic key is present.
3. **Demo Mode (`demo`, automatic when no keys are set or `DEMO_MODE=true`)**:
   - **Task 1**: Runs real hybrid retrieval (`fastembed` + `BM25`) over crawled Brilliant Directories articles, synthesizes extractive answers with real URL citations, and strictly abstains + escalates when specific topic overlap is below threshold.
   - **Task 2**: Calls Task 1 over HTTP, classifies emails deterministically across all 7 categories, and builds clearly labelled `[DEMO DRAFT]` replies preserving all human-approval and 20-streak safety locks.
   - **Task 3**: Parses speaker turns, queries Task 1 over HTTP for every requirement's feasibility, builds structured deliverables/estimates/proposals (`[DEMO MODE]`), and detects baseline `added`/`modified`/`removed`/`out_of_scope` diffs on follow-up transcripts.

### Language Choice (Strict Python Across All Three Tasks)
Because Node.js/npm was not installed on the target Windows workstation and delivery time was under three hours, Task 2 is implemented entirely in strictly typed Python (`FastAPI`, `Pydantic v2`, `httpx`, `pytest`) with zero language mixing. Every endpoint enforces typed request/response contracts.

### Task 1: Knowledge Brain
- **Polite, Resumable Crawling**: Uses `asyncio.Semaphore(3)`, `0.5s` delay between requests, and exponential backoff on `429/5xx` (never retrying `404/403/410`). URL state and content hashes persist in SQLite `manifest` so interrupted crawls resume cleanly.
- **Multimodal Screenshots**: `ingestion/parser.py` pairs each image with its section heading and nearby text; `multimodal/vision.py` downloads images locally and uses Claude Vision when configured, or records alt/nearby-text captions marked `uncertain=True` in Demo Mode.
- **Hybrid Retrieval**: Combines `fastembed` (`BAAI/bge-small-en-v1.5`) dense embeddings with `BM25Okapi` (plus token-overlap fallback when $N \le 3$) fused via Reciprocal Rank Fusion (RRF) inside single-file SQLite WAL for one-command startup.
- **Honest Abstention & Expert Loop**: Low-confidence queries trigger `insufficient_evidence` and log `ESC-*` tasks; resolved universal answers embed into `expert_knowledge`.

### Task 2: Inbox Agent
- **API-Only Knowledge Dependency**: Calls Task 1 `POST /query` over HTTP and fails closed (`Knowledge Brain unavailable`) if Task 1 is unreachable.
- **20-Consecutive-Approval Rule + Hard Safety Locks**: Tracks `consecutive_unchanged` using normalized exact-match comparison (`texts_match_unchanged`). Any edit or rejection resets the streak to `0`. `refund_cancellation`, `complaint`, `quote_request`, and `project_request` are permanently `safety_restricted`.

### Task 3: Meeting to Scope
- **Five Single-Purpose Agents**: `TranscriptAnalystAgent`, `ProductFeasibilityAgent` (calls Task 1 API), `ScopeAgent`, `EstimationAgent`, and `ProposalAndReviewAgent` prevent conflating client wishes with confirmed capabilities.
- **Baseline Diff & Approval Gate**: Meeting C compares strictly against `approved_baseline_version`, flagging out-of-scope asks (`requires_extra_quote=True`), and blocks client delivery until `approval_status == "approved"`.

## 4. Known Limitations & Demo Mode Trade-offs
1. **Demo Mode Extractive & Rule Limitations**: Without a live LLM, Demo Mode cannot paraphrase complex multi-article answers, analyze raw screenshot pixels beyond nearby HTML text/alt attributes, or interpret arbitrary novel phrasing outside its rule/retrieval patterns. All demo outputs are explicitly labelled so reviewers never mistake them for live LLM generation.
2. **Bounded Initial Crawl**: Default ingestion caps at 20–30 pages for fast startup (1,719 URLs exist in the full sitemap); running `POST /ingestion/run` with a higher `max_pages` expands coverage.
3. **Simulated Outbound Actions**: Email sending (`send_log`) and Slack/CRM integrations are simulated locally in SQLite for safety.
