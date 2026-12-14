# Evaluation Report — AI Tech Consultant

## 1. Evaluation Methodology & Honesty Policy
Every task has a frozen 20-case evaluation suite (`evaluation/eval_dataset.json` or held-out `"eval"` split in `emails_dataset.json`) and a reproducible runner (`evaluation/run_eval.py`).
- **Strictly Measured Numbers Only**: Every metric below comes from actual test runs executed in this workspace.
- **Pending Live Claude API Benchmarks**: `ANTHROPIC_API_KEY` was not configured in the build environment, so live Claude Haiku vs. Sonnet accuracy/latency/cost comparisons are implemented in `run_eval.py` and marked **Pending API Key** below rather than fabricated.

## 2. Unit & API Integration Verification (Measured)

| Suite | Tests Passed | Key Verified Behaviors |
| --- | --- | --- |
| Task 1 (`test_task1.py`) | **3 / 3** | Sitemap XML diffing (`new`/`unchanged`/`removed`), HTML + table + image chunking, empty-DB abstention + escalation + expert resolution retrieval |
| Task 2 (`test_task2.py`) | **4 / 4** | 50-email dataset schema & 7-category coverage, 20-consecutive-unchanged streak counter, edit/reject reset, permanent safety lock on `refund_cancellation` |
| Task 3 (`test_task3.py`) | **3 / 3** | Overlapping long-transcript chunking, 3 role-played transcripts present, human approval gate & `approved_baseline_version` tracking |

## 3. Task 1 — Knowledge Brain Measurements (Measured on Live Sitemap)

### Live Crawl Reliability (`support.brilliantdirectories.com/support/sitemap.xml`)
- **Total sitemap URLs discovered**: `1,719`
- **Batch ingested (capped at `max_pages=20` for polite testing)**: `20` active articles, `134` chunks, `68` images discovered/downloaded, **`0` failed URLs** (`ING-f9e3c9d699`).

### Retrieval Mode Comparison (16 Answerable Cases from 20-Case Suite, Recall@5)
| Retrieval Mode | Recall@5 (20 indexed articles) | Notes |
| --- | --- | --- |
| **Hybrid (`fastembed` BGE-small + BM25 + RRF)** | **13 / 16 (81.3%)** | Selected default; outperforms either single mode |
| Semantic only (`BAAI/bge-small-en-v1.5`) | 11 / 16 (68.8%) | Misses exact menu/acronym tokens |
| Keyword only (`BM25Okapi` + overlap) | 10 / 16 (62.5%) | Misses paraphrased queries |

*Note on the 3 missed answerable cases*: They require articles outside the first 20 crawled pages (e.g., Stripe/Maps/SPF articles further down the 1,719-URL sitemap). Running `POST /ingestion/run` with `max_pages=200` expands coverage without code changes.

### Genuine Failure Case Found & Fixed During Testing
- **Failure**: `test_escalation_flow_and_retrieval` initially returned `0` results for a freshly resolved human escalation when corpus size $N=1$.
- **Root Cause**: Standard `BM25Okapi` IDF formula $\ln((N - n + 0.5)/(n + 0.5))$ turns negative when $N=1, n=1$, dropping matching documents below threshold `0.01`.
- **Mitigation**: Blended clamped BM25 (`max(0, raw)`) with normalized query-token overlap (`0.75 * bm25 + 0.25 * overlap`) in `task1-knowledge-brain/retrieval/store.py`. Re-ran `pytest`: `3/3` passed.

## 4. Task 2 — Inbox Agent Evaluation Dataset & Readiness
- **Dataset**: 50 realistic customer emails (`task2-inbox-agent/data/emails_dataset.json`): `12` `how_to`, `10` `troubleshooting`, `6` `project_request`, `6` `refund_cancellation`, `6` `complaint`, `5` `quote_request`, `5` `follow_up` (`30` train / `20` held-out `eval`).
- **20-Consecutive-Approval & Safety Gate**: Verified in `test_20_consecutive_approval_rule_and_safeguards` — reaching 20 unchanged approvals unlocks `autonomy_eligible` for `how_to`, editing resets streak to `0` and revokes `autonomy_enabled`, and `refund_cancellation` raises an error if autonomy is requested.
- **Claude Model Comparison (`claude-3-5-haiku-latest` vs. `claude-3-5-sonnet-latest`)**: **Pending `ANTHROPIC_API_KEY`** — run `python task2-inbox-agent/evaluation/run_eval.py` once key is set in `.env` to populate `eval_results.csv` with per-case accuracy, safety rate, latency, and USD cost.

## 5. Task 3 — Meeting to Scope Evaluation Dataset & Readiness
- **Role-Played Transcripts**: 3 stored transcripts (`meeting_a_website.txt`, `meeting_b_ecommerce.txt`, `meeting_c_followup.txt` modifying Meeting A with additions, modifications, removal of dark mode, deadline shift, and out-of-scope AI assistant).
- **20-Case Extraction & Diff Suite**: `task3-meeting-to-scope/evaluation/eval_dataset.json` (`SC-001` through `SC-020`).
- **Claude Model Comparison (`claude-3-5-haiku-latest` vs. `claude-3-5-sonnet-latest`)**: **Pending `ANTHROPIC_API_KEY`** — run `python task3-meeting-to-scope/evaluation/run_eval.py` once key is set in `.env` to populate `eval_results.csv`.
