"""
Tests for the agent's tools - these run WITHOUT needing an API key,
since they test deterministic logic (calculation, retrieval), not
LLM generation.

Run:
  pytest tests/test_tools.py -v
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tool_calculator import calculate_remaining_leave
from tool_policy_lookup import lookup_policy


class TestCalculatorTool:
    """The calculator tool is pure logic - no randomness, no LLM calls -
    so we can assert EXACT expected values, unlike LLM-based tests."""

    def test_known_role_calculates_correctly(self):
        result = calculate_remaining_leave("Team Lead", 5)
        assert "22" in result  # base allowance for Team Lead
        assert "17" in result  # 22 - 5 = 17 remaining

    def test_zero_days_taken_returns_full_allowance(self):
        result = calculate_remaining_leave("Software Engineer", 0)
        assert "18" in result  # base allowance
        assert "18 days remain" in result  # nothing taken, all remain

    def test_unknown_role_does_not_crash(self):
        """A real production concern: unknown input should degrade
        gracefully, not raise an unhandled exception."""
        result = calculate_remaining_leave("Astronaut", 3)
        assert "not found" in result.lower()
        assert "Astronaut" in result

    def test_partial_role_name_match(self):
        """Role matching is case-insensitive and allows partial matches -
        confirming that behavior explicitly."""
        result = calculate_remaining_leave("engineer", 2)
        assert "Software Engineer" in result or "Senior Engineer" in result


class TestPolicyLookupTool:
    """Tests the RAG-style retrieval tool. Assertions check that the
    RIGHT document was found, not exact wording - text search results
    can vary slightly, but the correct source should always surface."""

    def test_wfh_query_finds_leave_policy(self):
        result = lookup_policy("What is the work from home policy?")
        assert "leave_policy.txt" in result

    def test_meal_allowance_query_finds_expense_policy(self):
        result = lookup_policy("What is the meal allowance for travel?")
        assert "expense_policy.txt" in result

    def test_irrelevant_query_returns_no_match(self):
        """Confirms the score threshold correctly filters out queries
        with no relevant content, instead of returning random matches."""
        result = lookup_policy("What is the capital of France?")
        assert "No relevant policy information found" in result
