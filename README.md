# AI Tech Consultant

One shared Knowledge Brain API powering an Inbox Support Agent and a Multi-Agent Meeting-to-Scope system for software and SaaS consulting teams.

## Architecture Overview
- **Task 1 — Knowledge Brain (`task1-knowledge-brain/`, port `8001`)**: Polite resumable crawler for `https://support.brilliantdirectories.com/support/sitemap.xml`, HTML & screenshot extraction (Claude Vision), heading-aware chunking, hybrid retrieval (`fastembed` dense vectors + BM25 + RRF), cited Claude Q&A, abstention + human escalation loop, and 24-hour incremental sync.
- **Task 2 — Inbox Agent (`task2-inbox-agent/`, port `8002`)**: Classifies customer emails across 7 categories, calls Task 1 over HTTP (never duplicates RAG), drafts grounded replies with versioned prompts, logs human edits/approvals, and enforces the 20-consecutive-unchanged autonomy rule with hard safety locks on refunds, complaints, quotes, and projects.
- **Task 3 — Meeting to Scope (`task3-meeting-to-scope/`, port `8003`)**: 5-agent pipeline (Transcript Analyst → Product Feasibility via Task 1 API → Scope Agent → Estimation Agent → Proposal & Review Agent) with follow-up baseline diffing (`added`, `modified`, `removed`, `out_of_scope`) and mandatory human approval.
- **Unified Console (`ui/`, port `8000`)**: Single 3-tab web dashboard demonstrating all workflows and failure states.

## Prerequisites
- Python **3.13** (strictly typed end-to-end with Pydantic v2 and type hints across all 3 tasks; Python was chosen for Task 2 instead of TypeScript because Node.js is not installed in this environment, avoiding any language mixing inside a task).
- An Anthropic API key (`ANTHROPIC_API_KEY`) for live Claude calls.

## Setup & One-Command Run
```powershell
cd ai-tech-consultant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# Start all 4 services (Task 1, Task 2, Task 3, and Unified UI) with one command:
python run.py
```
Open **http://127.0.0.1:8000** in your browser. Interactive Swagger API docs are also available at `/docs` on ports `8001`, `8002`, and `8003`.

## Tests & Evaluations
```powershell
# Unit & API integration tests
pytest task1-knowledge-brain/tests/ task2-inbox-agent/tests/ task3-meeting-to-scope/tests/ -v

# End-to-end smoke test (launches all services via run.py)
python demo_e2e.py

# Task evaluation benchmarks (20+ cases per task)
python task1-knowledge-brain/evaluation/run_eval.py
python task2-inbox-agent/evaluation/run_eval.py
python task3-meeting-to-scope/evaluation/run_eval.py
```
