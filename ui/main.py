
"""Unified UI server and API gateway for AI Tech Consultant."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(title="AI Tech Consultant - Unified Dashboard", version="1.0.0")
STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"

API_SERVICES = {
    "task1": os.getenv("KNOWLEDGE_API_URL", "http://127.0.0.1:8001"),
    "task2": os.getenv("TASK2_API_URL", "http://127.0.0.1:8002"),
    "task3": os.getenv("TASK3_API_URL", "http://127.0.0.1:8003"),
}


@app.get("/config")
async def get_ui_config():
    return {
        "task1_url": "/api/task1",
        "task2_url": "/api/task2",
        "task3_url": "/api/task3",
    }


async def forward_request(service: str, path: str, request: Request):
    target_url = f"{API_SERVICES[service].rstrip('/')}/{path}"
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            upstream = await client.request(
                method=request.method,
                url=target_url,
                params=request.url.query,
                content=await request.body(),
                headers={
                    key: value for key, value in request.headers.items()
                    if key.lower() not in {
                        "host", "content-length", "connection", "accept-encoding"
                    }
                },
            )

        excluded = {
            "content-length", "transfer-encoding",
            "content-encoding", "connection",
        }
        headers = {
            key: value for key, value in upstream.headers.items()
            if key.lower() not in excluded
        }
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=headers,
        )

    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"{service} service is unavailable: {exc}",
        ) from exc


@app.api_route(
    "/api/task1/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def proxy_task1(path: str, request: Request):
    return await forward_request("task1", path, request)


@app.api_route(
    "/api/task2/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def proxy_task2(path: str, request: Request):
    return await forward_request("task2", path, request)


@app.api_route(
    "/api/task3/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
)
async def proxy_task3(path: str, request: Request):
    return await forward_request("task3", path, request)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))
