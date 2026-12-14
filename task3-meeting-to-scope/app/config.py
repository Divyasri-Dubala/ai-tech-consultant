"""Configuration for Task 3: Meeting to Scope of Work."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

TASK3_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK3_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    claude_primary_model: str = os.getenv("CLAUDE_PRIMARY_MODEL", "claude-3-5-sonnet-latest")
    claude_fast_model: str = os.getenv("CLAUDE_FAST_MODEL", "claude-3-5-haiku-latest")
    knowledge_api_url: str = os.getenv("KNOWLEDGE_API_URL", "http://127.0.0.1:8001")
    db_path: str = str(DATA_DIR / "meeting_scope.db")
    transcripts_dir: str = str(TASK3_DIR / "transcripts")
    default_hourly_rate_usd: float = 95.0
    task3_port: int = int(os.getenv("TASK3_PORT", "8003"))


settings = Settings()
