"""FastAPI application: Persian enterprise RAG/agent demo.

Local default: SQLite + in-memory hybrid retrieval + mock extractive LLM
+ hashing embeddings (no Docker, no API keys). Docker Compose defines
PostgreSQL/pgvector + Redis for deployment; see README.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from sqlalchemy import text

from .db import SessionLocal, engine, init_db
from .routers import auth, chat, documents, metrics
from .routers import eval as eval_router
from .seed import seed_demo

app = FastAPI(
    title="Persian Enterprise RAG Agent (Synthetic Demo)",
    description="Hybrid retrieval, cited Persian answers, RBAC/ACL before retrieval, "
                "agent tools with human approval, MCP tool server, golden-set evaluation.",
    version="0.1.0",
)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(eval_router.router)
app.include_router(metrics.router)

STATIC_DIR = Path(__file__).parent / "static"


@app.on_event("startup")
def _startup() -> None:
    init_db()
    if os.environ.get("SEED_ON_STARTUP", "1") == "1":
        db = SessionLocal()
        try:
            seed_demo(db)
        finally:
            db.close()


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"status": "ready"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
