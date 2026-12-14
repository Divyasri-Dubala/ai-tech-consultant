# AI Coding Log — Prompts & Rejected Output

Tool used: **Antigravity** (single coding assistant across the entire build).

## 5 Most Useful Prompts

1. **Initial Architecture & Strict Boundary Enforcement**
   > *"Build three independent FastAPI services (Task 1 Knowledge Brain, Task 2 Inbox Agent, Task 3 Meeting-to-Scope) in one repo with a single `run.py` launcher. Tasks 2 and 3 must call Task 1 strictly over HTTP via typed `httpx` clients and fail closed if Task 1 is unreachable."*
   - **Why it worked**: Established clean API contracts and prevented code duplication from the start.

2. **Polite, Idempotent Sitemap Ingestion**
   > *"Write an async sitemap parser and crawler for `support.brilliantdirectories.com/support/sitemap.xml` with SQLite manifest diffing (`new`, `changed`, `unchanged`, `removed`), concurrency limits, exponential backoff only on 429/5xx, and chunk replacement by content hash."*
   - **Why it worked**: Delivered resumable ingestion that isolates per-page errors and deactivates removed URLs.

3. **20-Consecutive-Approval Safeguards**
   > *"Implement the 20-consecutive-unchanged approval tracker using normalized text comparison (`texts_match_unchanged`), idempotent `send_log`, and permanent safety locks preventing `refund_cancellation`, `complaint`, `quote_request`, and `project_request` from ever auto-sending."*
   - **Why it worked**: Turned an abstract rule into an auditable, unit-tested state machine.

4. **Five-Agent Scope Pipeline & Baseline Diffing**
   > *"Split Task 3 into 5 single-responsibility agents (Transcript Analyst with overlapping chunks, Product Feasibility via Task 1 API, Scope Agent, Estimation Agent, Proposal Agent) plus a diff engine that compares follow-ups strictly against `approved_baseline_version`."*
   - **Why it worked**: Prevented unapproved AI drafts from silently becoming contractual baselines.

5. **Unified Three-Tab Demo Console**
   > *"Create a zero-build static HTML/JS dashboard on port 8000 that surfaces live health checks, Knowledge Brain citations + screenshots, Inbox review + autonomy table, and Scope approval + baseline change reports with explicit error states."*
   - **Why it worked**: Made every backend workflow and failure state immediately testable by non-technical reviewers.

## Example of Rejected AI-Generated Code & Why

- **What was generated**: In the initial `task1-knowledge-brain/retrieval/store.py`, keyword retrieval relied solely on `BM25Okapi(corpus).get_scores(query_tokens)` and filtered `if score <= 0.01: continue`.
- **Why we rejected & fixed it**: When running `test_escalation_flow_and_retrieval` (where a freshly resolved human escalation is the only active knowledge record, $N = 1$), `BM25Okapi` computes $\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5}\right) = \ln\left(\frac{0.5}{1.5}\right) < 0$. Every matching term received a negative score and was discarded, causing retrieval to return `[]` (`0 >= 1` assertion failure)!
- **Fix applied**: Rejected pure `BM25Okapi` scoring and replaced it with `np.maximum(0.0, raw_bm25)` blended with normalized query-term overlap (`0.75 * bm25 + 0.25 * overlap`, falling back to `overlap_scores` when `max_b <= 0`), ensuring both single-record expert knowledge and large multi-article corpora retrieve accurately.
