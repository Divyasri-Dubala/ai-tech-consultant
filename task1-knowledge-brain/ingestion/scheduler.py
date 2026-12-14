"""Daily incremental knowledge sync scheduler using APScheduler."""

from __future__ import annotations

import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.config import settings
from ingestion.crawler import run_ingestion_job

logger = logging.getLogger("knowledge_brain.scheduler")
_scheduler: AsyncIOScheduler | None = None


async def _daily_sync_tick() -> None:
    try:
        summary = await run_ingestion_job(max_pages=settings.crawl_max_pages, force_reprocess=False)
        logger.info("Daily sync completed: %s", summary)
    except Exception as exc:
        logger.exception("Daily sync failed: %s", exc)


def start_scheduler() -> None:
    global _scheduler
    if not settings.enable_daily_sync or _scheduler is not None:
        return
    _scheduler = AsyncIOScheduler()
    _scheduler.add_job(_daily_sync_tick, "interval", hours=24, id="daily_sitemap_sync")
    _scheduler.start()


def stop_scheduler() -> None:
    global _scheduler
    if _scheduler is not None:
        _scheduler.shutdown(wait=False)
        _scheduler = None
