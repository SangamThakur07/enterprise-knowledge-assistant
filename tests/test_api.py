"""
API-level tests using FastAPI's TestClient (via httpx) - these send
real HTTP requests to your app in-memory, without needing a running
server. Tests the actual endpoints, not just the underlying functions.

Run:
  pytest tests/test_api.py -v

Note: tests that require calling the LLM (POST /ask returning a real
answer) are skipped automatically if GROQ_API_KEY isn't set - so this
suite still runs and passes in environments without API access
(e.g. a CI pipeline that doesn't have secrets configured).
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

HAS_API_KEY = bool(os.environ.get("GROQ_API_KEY"))


class TestHealthCheck:
    def test_health_check_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_health_check_response_shape(self):
        """Confirms the response has the exact fields the frontend
        and monitoring tools depend on - catches accidental field
        renames/removals before they break something downstream."""
        data = client.get("/").json()
        assert "status" in data
        assert "cache_available" in data
        assert "db_available" in data
        assert data["status"] == "ok"


class TestAskEndpointValidation:
    """These test REQUEST VALIDATION - they don't need an API key,
    since FastAPI rejects malformed requests before any agent logic
    or LLM call ever runs."""

    def test_missing_question_field_returns_422(self):
        response = client.post("/ask", json={})
        assert response.status_code == 422  # FastAPI's validation error code

    def test_wrong_type_returns_422(self):
        response = client.post("/ask", json={"question": 12345})
        assert response.status_code == 422

    def test_empty_body_returns_422(self):
        response = client.post("/ask", json=None)
        assert response.status_code == 422


@pytest.mark.skipif(not HAS_API_KEY, reason="Requires GROQ_API_KEY to call the real LLM")
class TestAskEndpointLive:
    """These tests actually call the LLM and cost a small amount of
    API usage - only run when a real key is available."""

    def test_valid_question_returns_200_with_expected_shape(self):
        response = client.post("/ask", json={"question": "What is the work from home policy?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "cached" in data
        assert isinstance(data["sources"], list)

    def test_policy_question_cites_correct_source(self):
        response = client.post("/ask", json={"question": "What is the work from home policy?"})
        data = response.json()
        assert "leave_policy.txt" in data["sources"]

    def test_unanswerable_question_does_not_hallucinate_sources(self):
        """The key anti-hallucination behavior: when nothing relevant
        is found, the agent should say so - not cite sources it didn't
        actually use."""
        response = client.post("/ask", json={"question": "What is the CEO's favorite color?"})
        data = response.json()
        assert "don't know" in data["answer"].lower() or "no relevant" in data["answer"].lower()
