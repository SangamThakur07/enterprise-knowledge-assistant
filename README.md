# Enterprise Knowledge Assistant

A production-shaped RAG + agent system that answers HR policy questions
by retrieving from real company documents and citing its sources — built
in four stages, from a manual no-framework RAG pipeline through to a
live, containerized, deployed API.

**Live demo:** https://enterprise-knowledge-assistant-6ldi.onrender.com/
(interactive API docs at `/docs`, if you want to test endpoints directly)

## What this actually does

Ask it something like *"How many leave days does a Team Lead have left
if they've taken 5 days?"* and it:
1. Decides whether the question needs a policy lookup, a calculation,
   or neither (an LLM makes this decision, not keyword matching)
2. Retrieves the relevant document chunk(s), or runs a structured
   calculation against role data
3. Generates a grounded answer citing exactly which document(s) it used
4. If nothing relevant is found, it says so — instead of guessing

## Architecture

```
                    ┌─────────────┐
   Browser/Client ─▶│   FastAPI   │
                    │  (api.py)   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │  LangGraph  │◀──── decides: answer directly,
                    │    Agent    │      or call a tool
                    │ (agent.py)  │
                    └──────┬──────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
     ┌────────────────┐       ┌──────────────────┐
     │ calculate_      │       │  lookup_policy    │
     │ remaining_leave │       │  (RAG retrieval)  │
     │ (structured     │       │  (unstructured    │
     │  CSV lookup)    │       │   text search)     │
     └────────┬────────┘       └─────────┬──────────┘
              │                          │
              ▼                          ▼
     role_benefits.csv        leave_policy.txt, expense_policy.txt,
                               onboarding_guide.pdf, security_policy.docx

     Supporting infrastructure:
       Redis   → caches repeated questions (skips the LLM call entirely)
       Postgres → persists every Q&A as chat history
```

## Stage-by-stage summary

| Stage | What was built | Status |
|-------|----------------|--------|
| 0 | Manual RAG pipeline (load → chunk → embed → retrieve → generate), no frameworks | ✅ Complete |
| 1 | FAISS retrieval, multi-format parsing (PDF/DOCX/CSV/TXT), citations, 18-question eval set with tuning sweep | ✅ Complete |
| 2 | LangGraph agent with real tool-calling (2 tools), decision logic, production safeguards (step limits, error handling) | ✅ Complete |
| 3 | FastAPI backend, custom frontend, Docker Compose (API+Postgres+Redis), live deployment, tests | ✅ Complete |

## Retrieval evaluation (Stage 1)

Measured on an 18-question hand-written eval set across 5 documents,
using TF-IDF as a fast development-time stand-in for real embeddings:

| Chunk Size | Top-K | Top-1 Accuracy | Top-K Accuracy |
|-----------|-------|----------------|-----------------|
| 15  | 1 | 100.0% | 100.0% |
| 60  | 1 | 94.4%  | 94.4%  |
| 60  | 3 | 94.4%  | 100.0% |
| 200 | 1 | 88.9%  | 88.9%  |

**Finding:** smaller chunks improve top-1 precision but increase storage
cost 6x and reduce per-chunk context. Retrieving top-3 instead of top-1
recovers accuracy to 100% at every chunk size tested, which is why the
production pipeline retrieves multiple chunks per query rather than
just the single best match. Full analysis in the Stage 1 eval report.

**Note:** the deployed agent (Stage 2/3) currently uses TF-IDF for
`lookup_policy` rather than the real sentence-transformers embeddings
used in Stage 0/1's standalone pipeline — a known simplification worth
upgrading (see "Known limitations" below).

## Setup (local)

```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) with your Groq API key:
```
GROQ_API_KEY=your_key_here
```
Get a free key at https://console.groq.com/keys

### Run with Docker (recommended — starts API + Postgres + Redis together)

```bash
docker compose up --build
```

Then open http://127.0.0.1:8000/docs, or open `index.html` directly in
a browser for the full chat interface.

### Run without Docker

```bash
set GROQ_API_KEY=your_key_here      # Mac/Linux: export GROQ_API_KEY=...
uvicorn api:app --reload
```
(Runs without caching/history — `api.py` detects missing Redis/Postgres
and gracefully disables those features rather than crashing.)

## Running the tests

```bash
pytest tests/ -v
```

- `test_tools.py` — unit tests for both agent tools, no API key needed
- `test_api.py` — endpoint tests; validation tests always run, tests
  requiring a real LLM call auto-skip if `GROQ_API_KEY` isn't set

All 12 tests pass locally with a valid API key (9 pass, 3 skip without one).

## Known limitations (and why they're acceptable trade-offs)

- **`lookup_policy` uses TF-IDF, not the real embedding model** used in
  Stage 0/1 — keyword-based matching occasionally misses semantically
  related but differently-worded content (documented in the Stage 1
  eval report's role/CSV confusion case). Swapping in
  `sentence-transformers` here is the clear next improvement.
- **Citations include all retrieved chunks, not just chunks actually
  used in the final answer** — a chunk can be retrieved (and cited)
  even if the LLM ends up not really relying on it. A more precise
  fix would have the LLM explicitly report which sources it used.
- **No conversation memory** — each question is answered independently;
  the agent doesn't remember earlier questions in the same session.
- **Deployed instance runs without live Postgres/Redis** — Docker
  Compose proves both work locally; connecting managed instances on
  Render is a straightforward next step, deliberately deferred to keep
  the initial deployment fast and simple.

## Project structure

```
├── agent.py                 # LangGraph agent: decision logic, tool orchestration
├── api.py                   # FastAPI backend: endpoints, caching, history
├── tool_calculator.py       # Tool 1: structured leave calculation
├── tool_policy_lookup.py    # Tool 2: RAG-based policy search
├── index.html                # Custom chat frontend
├── Dockerfile / docker-compose.yml
├── requirements.txt
├── docs/                     # Source documents (PDF/DOCX/CSV/TXT)
└── tests/
    ├── test_tools.py
    └── test_api.py
```
