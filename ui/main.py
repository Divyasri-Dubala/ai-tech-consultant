"""Unified UI server (Port 8000) serving the 3-tab AI Tech Consultant dashboard."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="AI Tech Consultant — Unified Dashboard", version="1.0.0")
STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/config")
async def get_ui_config() -> dict:
    return {
        "task1_url": os.getenv("KNOWLEDGE_API_URL", "http://127.0.0.1:8001"),
        "task2_url": os.getenv("TASK2_API_URL", "http://127.0.0.1:8002"),
        "task3_url": os.getenv("TASK3_API_URL", "http://127.0.0.1:8003"),
    }


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))
