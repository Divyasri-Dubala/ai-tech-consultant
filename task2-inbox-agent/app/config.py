"""Configuration for Task 2: Inbox Agent."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

TASK2_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK2_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    claude_primary_model: str = os.getenv("CLAUDE_PRIMARY_MODEL", "claude-3-5-sonnet-latest")
    claude_fast_model: str = os.getenv("CLAUDE_FAST_MODEL", "claude-3-5-haiku-latest")
    knowledge_api_url: str = os.getenv("KNOWLEDGE_API_URL", "http://127.0.0.1:8001")
    db_path: str = str(DATA_DIR / "inbox_agent.db")
    dataset_path: str = str(DATA_DIR / "emails_dataset.json")
    autonomy_threshold: int = 20
    task2_port: int = int(os.getenv("TASK2_PORT", "8002"))


settings = Settings()
