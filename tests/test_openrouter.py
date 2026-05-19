"""
Tests for OpenRouter API Integration Module
=============================================
Tests API key loading, email analysis, response parsing, and error handling.
Uses mocked HTTP responses to avoid real API calls during testing.
"""

import pytest
import json
from unittest.mock import patch, MagicMock
from src.openrouter_api import (
    get_api_key, get_model_name, _build_prompt,
    _parse_llm_response, analyze_email
)


# ============================================================
# API Key Tests
# ============================================================

class TestAPIKeyLoading:

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test_key_123"})
    def test_get_api_key_valid(self):
        key = get_api_key()
        assert key == "test_key_123"

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "your_api_key_here"})
    def test_get_api_key_placeholder(self):
        """Placeholder value should return None (not configured)."""
        key = get_api_key()
        assert key is None

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": ""})
    def test_get_api_key_empty(self):
        key = get_api_key()
        assert key is None

    @patch.dict("os.environ", {}, clear=True)
    def test_get_api_key_missing(self):
        key = get_api_key()
        assert key is None


class TestModelName:

    @patch.dict("os.environ", {"OPENROUTER_MODEL": "gpt-4o-mini"})
    def test_custom_model(self):
        name = get_model_name()
        assert name == "gpt-4o-mini"

    @patch.dict("os.environ", {}, clear=True)
    def test_default_model(self):
        name = get_model_name()
        assert "llama" in name.lower() or len(name) > 0  # Has a default


# ============================================================
# Prompt Building Tests
# ============================================================

class TestPromptBuilding:

    def test_prompt_contains_email(self):
        prompt = _build_prompt("Hello, I need help with billing.")
        assert "Hello, I need help with billing." in prompt

    def test_prompt_contains_categories(self):
        prompt = _build_prompt("test email")
        assert "enquiry" in prompt
        assert "complaint" in prompt
        assert "request" in prompt
        assert "payment" in prompt
        assert "follow-up" in prompt

    def test_prompt_asks_for_json(self):
        prompt = _build_prompt("test email")
        assert "JSON" in prompt or "json" in prompt


# ============================================================
# Response Parsing Tests
# ============================================================

class TestResponseParsing:

    def test_parse_valid_json(self):
        response = '{"intent": "complaint", "confidence": 0.91, "reason": "Customer is upset."}'
        result = _parse_llm_response(response)
        assert result is not None
        assert result["intent"] == "complaint"
        assert result["confidence"] == 0.91
        assert "upset" in result["reason"]

    def test_parse_json_in_code_block(self):
        response = '```json\n{"intent": "enquiry", "confidence": 0.85, "reason": "Asking for info."}\n```'
        result = _parse_llm_response(response)
        assert result is not None
        assert result["intent"] == "enquiry"

    def test_parse_json_with_extra_text(self):
        response = 'Here is my analysis:\n{"intent": "payment", "confidence": 0.78, "reason": "Billing related."}\nThank you!'
        result = _parse_llm_response(response)
        assert result is not None
        assert result["intent"] == "payment"

    def test_parse_invalid_intent(self):
        response = '{"intent": "spam", "confidence": 0.5, "reason": "test"}'
        result = _parse_llm_response(response)
        assert result is not None
        assert result["intent"] is None  # Invalid intent should be None

    def test_parse_confidence_clamping(self):
        response = '{"intent": "enquiry", "confidence": 1.5, "reason": "test"}'
        result = _parse_llm_response(response)
        assert result["confidence"] == 1.0  # Should be clamped to 1.0

    def test_parse_missing_fields(self):
        response = '{"intent": "complaint"}'
        result = _parse_llm_response(response)
        assert result is None  # Missing confidence field

    def test_parse_garbage_input(self):
        result = _parse_llm_response("this is not json at all")
        assert result is None

    def test_parse_empty_input(self):
        result = _parse_llm_response("")
        assert result is None


# ============================================================
# Email Analysis Tests (with mocked API)
# ============================================================

class TestAnalyzeEmail:

    def test_empty_email(self):
        result = analyze_email("")
        assert result["api_available"] is False
        assert result["intent"] is None
        assert "Empty" in result["error"]

    def test_none_email(self):
        result = analyze_email(None)
        assert result["api_available"] is False

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": ""})
    def test_no_api_key(self):
        result = analyze_email("Test email text")
        assert result["api_available"] is False
        assert "not configured" in result["error"]

    @patch("src.openrouter_api.get_api_key", return_value="test_key")
    @patch("src.openrouter_api.requests.post")
    def test_successful_api_call(self, mock_post, mock_key):
        """Simulate a successful OpenRouter API response."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{
                "message": {
                    "content": '{"intent": "complaint", "confidence": 0.92, "reason": "Customer is reporting a bug."}'
                }
            }]
        }
        mock_post.return_value = mock_response

        result = analyze_email("The app keeps crashing on startup.")
        assert result["api_available"] is True
        assert result["intent"] == "complaint"
        assert result["confidence"] == 0.92
        assert "bug" in result["reason"].lower()

    @patch("src.openrouter_api.get_api_key", return_value="test_key")
    @patch("src.openrouter_api.requests.post")
    def test_api_timeout(self, mock_post, mock_key):
        """Simulate API timeout."""
        import requests
        mock_post.side_effect = requests.exceptions.Timeout()

        result = analyze_email("Test email")
        assert result["api_available"] is False
        assert "timed out" in result["error"].lower()

    @patch("src.openrouter_api.get_api_key", return_value="test_key")
    @patch("src.openrouter_api.requests.post")
    def test_api_connection_error(self, mock_post, mock_key):
        """Simulate network error."""
        import requests
        mock_post.side_effect = requests.exceptions.ConnectionError()

        result = analyze_email("Test email")
        assert result["api_available"] is False
        assert "connect" in result["error"].lower()

    @patch("src.openrouter_api.get_api_key", return_value="test_key")
    @patch("src.openrouter_api.requests.post")
    def test_api_bad_status_code(self, mock_post, mock_key):
        """Simulate HTTP error (e.g., 401 unauthorized)."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_post.return_value = mock_response

        result = analyze_email("Test email")
        assert result["api_available"] is False
        assert "401" in result["error"]

    @patch("src.openrouter_api.get_api_key", return_value="test_key")
    @patch("src.openrouter_api.requests.post")
    def test_api_empty_choices(self, mock_post, mock_key):
        """Simulate API response with empty choices."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": []}
        mock_post.return_value = mock_response

        result = analyze_email("Test email")
        assert result["api_available"] is False
        assert "empty" in result["error"].lower()
