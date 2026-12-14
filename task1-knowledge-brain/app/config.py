"""Configuration for Task 1: Knowledge Brain."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

TASK1_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = TASK1_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
(DATA_DIR / "images").mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    """Typed runtime configuration for the Knowledge Brain service."""

    ai_provider: str = os.getenv("AI_PROVIDER", "auto").lower()
    demo_mode: bool = os.getenv("DEMO_MODE", "false").lower() == "true"
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    claude_primary_model: str = os.getenv("CLAUDE_PRIMARY_MODEL", "claude-3-5-sonnet-latest")
    claude_fast_model: str = os.getenv("CLAUDE_FAST_MODEL", "claude-3-5-haiku-latest")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    sitemap_url: str = os.getenv(
        "SITEMAP_URL",
        "https://support.brilliantdirectories.com/support/sitemap.xml",
    )
    crawl_concurrency: int = int(os.getenv("CRAWL_CONCURRENCY", "3"))
    crawl_delay_seconds: float = float(os.getenv("CRAWL_DELAY_SECONDS", "0.5"))
    crawl_max_pages: int = int(os.getenv("CRAWL_MAX_PAGES", "30"))
    enable_vision: bool = os.getenv("ENABLE_VISION", "true").lower() == "true"
    enable_daily_sync: bool = os.getenv("ENABLE_DAILY_SYNC", "true").lower() == "true"
    db_path: str = str(DATA_DIR / "knowledge_brain.db")
    images_dir: str = str(DATA_DIR / "images")
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
    task1_port: int = int(os.getenv("TASK1_PORT", "8001"))

    def active_provider(self) -> str:
        if self.demo_mode or self.ai_provider == "demo":
            return "demo"
        if self.ai_provider == "claude" and self.anthropic_api_key:
            return "claude"
        if self.ai_provider == "gemini" and self.gemini_api_key:
            return "gemini"
        if self.ai_provider == "auto":
            if self.anthropic_api_key:
                return "claude"
            if self.gemini_api_key:
                return "gemini"
        return "demo"


settings = Settings()
