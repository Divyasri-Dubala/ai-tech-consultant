# AI Tech Consultant

One shared Knowledge Brain API powering an Inbox Support Agent and a Multi-Agent Meeting-to-Scope system for software and SaaS consulting teams.

## Architecture & AI Provider Modes
- **Task 1 — Knowledge Brain (`task1-knowledge-brain/`, port `8001`)**: Polite resumable crawler for `https://support.brilliantdirectories.com/support/sitemap.xml`, HTML & image extraction, hybrid retrieval (`fastembed` dense vectors + BM25 + RRF), cited Q&A, abstention + human escalation loop, and 24-hour sync.
- **Task 2 — Inbox Agent (`task2-inbox-agent/`, port `8002`)**: Classifies emails across 7 categories, calls Task 1 over HTTP, drafts replies, records human edits, and enforces the 20-consecutive-unchanged autonomy rule with permanent safety locks on high-risk categories.
- **Task 3 — Meeting to Scope (`task3-meeting-to-scope/`, port `8003`)**: 5-agent pipeline calling Task 1 API for feasibility checks, generating Scope of Work, hour estimates, client proposals, follow-up baseline diffs, and mandatory human approval.
- **Provider Abstraction (`AI_PROVIDER=auto|claude|gemini|demo`)**: Runs **out-of-the-box with zero API keys** in `DEMO_MODE` (local extractive RAG + rule-based classification/drafting/scoping). Optionally uses a free `GEMINI_API_KEY` or paid `ANTHROPIC_API_KEY` when configured in `.env`.

## Zero-Cost Setup & One-Command Run
```powershell
cd ai-tech-consultant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Optional: add GEMINI_API_KEY or ANTHROPIC_API_KEY in .env (not required!)

# Start all 4 services (Task 1, Task 2, Task 3, and Unified UI) with one command:
python run.py
```
Open **http://127.0.0.1:8000** in your browser. Swagger API docs live at `/docs` on ports `8001`, `8002`, and `8003`.

## Tests & Evaluations
```powershell
pytest task1-knowledge-brain/tests/ task2-inbox-agent/tests/ task3-meeting-to-scope/tests/ -v
python demo_e2e.py
python task1-knowledge-brain/evaluation/run_eval.py
python task2-inbox-agent/evaluation/run_eval.py
python task3-meeting-to-scope/evaluation/run_eval.py
```

## Demo Mode Disclosure
When running without `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`, all outputs are clearly labelled `[DEMO MODE]` / `[DEMO DRAFT]` / `[DEMO PROPOSAL]` and use deterministic local synthesis grounded in Task 1's real crawled Knowledge Base.
