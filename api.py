"""
Stage 3 — FastAPI Backend
====================================================
Wraps the Stage 2 agent in a web API. Same agent logic, different
"front door" - instead of a terminal input loop, it now listens for
HTTP requests. Now with Redis caching: repeated questions skip the
LLM entirely and return instantly from cache.

Run:
  uvicorn api:app --reload

Then test at:
  http://127.0.0.1:8000/docs   <- FastAPI's auto-generated interactive docs
"""

from dotenv import load_dotenv
load_dotenv()  # reads .env automatically - no more manually running "set GROQ_API_KEY=..." every session

import os
import json
import hashlib
import redis
import psycopg2
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from agent import build_agent, ask_agent

app = FastAPI(title="HR Agent API")

# CORS: without this, a browser blocks our frontend (index.html) from
# calling this API at all, since they're on "different origins" from
# the browser's perspective. allow_origins=["*"] is fine for local
# development - a real production deployment would restrict this to
# your actual frontend's domain instead of allowing everyone.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the agent ONCE when the server starts, not on every request -
# rebuilding the graph per-request would be wasteful.
agent = build_agent()

# Redis connection. REDIS_URL comes from docker-compose.yml when running
# in Docker (redis://redis:6379); falls back to localhost for when you
# run this outside Docker directly on your machine.
_redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
try:
    cache = redis.from_url(_redis_url, decode_responses=True, socket_connect_timeout=2)
    cache.ping()  # fail fast at startup if Redis isn't reachable, not on first request
    CACHE_AVAILABLE = True
except Exception:
    # If Redis isn't reachable (e.g. running api.py standalone without
    # docker-compose), the app should still work - just without caching.
    # A cache is an optimization, not a hard dependency; it should never
    # be the reason your whole API goes down.
    cache = None
    CACHE_AVAILABLE = False

CACHE_TTL_SECONDS = 3600  # cached answers expire after 1 hour


# Postgres connection - same graceful-fallback philosophy as Redis above.
# Chat history is nice to have, not something that should take down the
# whole API if the database happens to be unreachable.
_database_url = os.environ.get(
    "DATABASE_URL", "postgresql://raguser:ragpass@localhost:5432/ragdb"
)
try:
    db_conn = psycopg2.connect(_database_url, connect_timeout=3)
    db_conn.autocommit = True
    with db_conn.cursor() as cur:
        # Runs once at startup - creates the table if it doesn't exist yet.
        # IF NOT EXISTS makes this safe to run every time the app restarts.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id SERIAL PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT,
                cached BOOLEAN,
                created_at TIMESTAMP DEFAULT NOW()
            )
        """)
    DB_AVAILABLE = True
except Exception:
    db_conn = None
    DB_AVAILABLE = False


def _save_to_history(question: str, answer: str, sources: List[str], cached: bool):
    """
    Saves one Q&A exchange to Postgres. Failures here are logged but
    never raised - a failed history write should never break the actual
    answer the user is waiting for.
    """
    if not DB_AVAILABLE:
        return
    try:
        with db_conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_history (question, answer, sources, cached) VALUES (%s, %s, %s, %s)",
                (question, answer, json.dumps(sources), cached),
            )
    except Exception as e:
        print(f"[history] Failed to save: {e}")


def _cache_key(question: str) -> str:
    """
    Turns a question into a consistent cache key. Hashing (rather than
    using the raw question text as the key) keeps keys a fixed, short
    length regardless of how long the question is, and avoids any
    issues with special characters in Redis keys.
    """
    normalized = question.strip().lower()
    return "qa:" + hashlib.sha256(normalized.encode()).hexdigest()


class QuestionRequest(BaseModel):
    """
    Defines the expected shape of an incoming request body.
    FastAPI uses this to automatically validate incoming JSON -
    if someone sends a request missing 'question', they get a clean
    400 error instead of your code crashing.
    """
    question: str


class AnswerResponse(BaseModel):
    """
    Defines the shape of what we send back. 'sources' is now a proper
    structured list, not text buried inside 'answer' - this is what
    lets the frontend render clean citation pills instead of having
    to text-parse the answer looking for a "Sources:" section.
    'cached' tells you whether this answer skipped the LLM entirely.
    """
    answer: str
    sources: List[str]
    cached: bool = False


@app.get("/api/health")
def health_check():
    """
    A simple endpoint to confirm the server is running at all.
    Real deployments almost always have a health check endpoint like
    this - load balancers and monitoring tools ping it to check the
    service is alive. Moved off "/" so that path can serve the actual
    landing page instead of a JSON blob.
    """
    return {
        "status": "ok",
        "message": "HR Agent API is running",
        "cache_available": CACHE_AVAILABLE,
        "db_available": DB_AVAILABLE,
    }


# ---------------------------------------------------------------------------
# STATIC SITE - serving the 3-page showcase site from the same service.
# This is what lets the live Render URL show the actual landing page
# instead of just raw JSON - no separate hosting needed.
# ---------------------------------------------------------------------------
_site_dir = os.path.dirname(__file__)

@app.get("/")
def serve_landing():
    return FileResponse(os.path.join(_site_dir, "index.html"))

@app.get("/architecture.html")
def serve_architecture():
    return FileResponse(os.path.join(_site_dir, "architecture.html"))

@app.get("/app.html")
def serve_app():
    return FileResponse(os.path.join(_site_dir, "app.html"))

@app.get("/style.css")
def serve_style():
    return FileResponse(os.path.join(_site_dir, "style.css"), media_type="text/css")

@app.get("/script.js")
def serve_script():
    return FileResponse(os.path.join(_site_dir, "script.js"), media_type="application/javascript")


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """
    The main endpoint. Checks Redis first for an identical past question -
    if found, returns instantly with no LLM call at all. Otherwise runs
    the full agent pipeline, caches the result, and saves it to Postgres
    chat history.
    """
    key = _cache_key(request.question)

    if CACHE_AVAILABLE:
        cached_result = cache.get(key)
        if cached_result:
            data = json.loads(cached_result)
            _save_to_history(request.question, data["answer"], data["sources"], cached=True)
            return AnswerResponse(answer=data["answer"], sources=data["sources"], cached=True)

    result = ask_agent(agent, request.question)

    if CACHE_AVAILABLE:
        cache.setex(key, CACHE_TTL_SECONDS, json.dumps(result))

    _save_to_history(request.question, result["answer"], result["sources"], cached=False)

    return AnswerResponse(answer=result["answer"], sources=result["sources"], cached=False)


class HistoryEntry(BaseModel):
    question: str
    answer: str
    sources: List[str]
    cached: bool
    created_at: str


@app.get("/history", response_model=List[HistoryEntry])
def get_history(limit: int = 20):
    """
    Returns the most recent chat history, newest first. This is what
    turns Postgres from "a container that's running" into something
    your app actually uses.
    """
    if not DB_AVAILABLE:
        return []

    with db_conn.cursor() as cur:
        cur.execute(
            "SELECT question, answer, sources, cached, created_at "
            "FROM chat_history ORDER BY created_at DESC LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()

    return [
        HistoryEntry(
            question=row[0],
            answer=row[1],
            sources=json.loads(row[2]) if row[2] else [],
            cached=row[3],
            created_at=row[4].isoformat(),
        )
        for row in rows
    ]
