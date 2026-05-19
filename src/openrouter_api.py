"""
OpenRouter API Integration Module
==================================
Connects to the OpenRouter API (LLM-based) to analyze email content
and provide intelligent intent classification with reasoning.

This module acts as the secondary AI engine in the hybrid prediction system.
The ML model remains the primary classifier; OpenRouter provides:
- Intelligent analysis and reasoning
- Fallback predictions when ML confidence is low
- Natural-language explanations of intent classification
"""

import os
import json
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================
# Configuration
# ============================================================

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct:free"
REQUEST_TIMEOUT = 15  # seconds
MAX_EMAIL_LENGTH = 5000  # truncate very long emails to avoid token limits

# Valid intent categories for validation
VALID_INTENTS = {"enquiry", "complaint", "request", "payment", "follow-up"}


def get_api_key():
    """
    Retrieve OpenRouter API key from environment variables.
    Returns None if not configured (system will fall back to ML-only mode).
    """
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key or key == "your_api_key_here":
        return None
    return key


def get_model_name():
    """
    Retrieve the OpenRouter model name from environment variables.
    Falls back to the default free model if not specified.
    """
    return os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip()


def _build_prompt(email_text: str) -> str:
    """
    Build the analysis prompt for the LLM.
    The prompt instructs the LLM to classify the email and return structured JSON.
    """
    return f"""Analyze the following email and determine its intent category.

The possible intent categories are:
1. enquiry - Questions about products, services, or information
2. complaint - Expressing dissatisfaction or reporting issues
3. request - Asking for a specific action to be taken
4. payment - Related to payments, billing, or transactions
5. follow-up - Following up on a previous communication

Email:
\"\"\"{email_text}\"\"\"

You MUST respond with ONLY a valid JSON object in this exact format (no extra text):
{{"intent": "<one of: enquiry, complaint, request, payment, follow-up>", "confidence": <float between 0.0 and 1.0>, "reason": "<short one-line reasoning>"}}"""


def _repair_truncated_json(text: str) -> dict:
    """
    Attempt to repair a truncated JSON response from the LLM.
    For example: {"intent": "enquiry", "confidence": 0.95, "reason": "Asking for
    This happens when the LLM runs out of tokens mid-response.
    """
    import re

    # Try to extract what we can from the partial JSON
    intent_match = re.search(r'"intent"\s*:\s*"([^"]*)"', text)
    confidence_match = re.search(r'"confidence"\s*:\s*([\d.]+)', text)
    reason_match = re.search(r'"reason"\s*:\s*"([^"]*)', text)  # Note: no closing quote required

    if intent_match and confidence_match:
        intent = intent_match.group(1).lower().strip()
        try:
            confidence = float(confidence_match.group(1))
        except ValueError:
            confidence = 0.0
        reason = reason_match.group(1).strip() if reason_match else "Reasoning truncated."

        return {
            "intent": intent,
            "confidence": confidence,
            "reason": reason if reason else "Reasoning truncated."
        }

    return None


def _parse_llm_response(response_text: str) -> dict:
    """
    Parse the LLM's response text into a structured dictionary.
    Handles cases where the LLM wraps JSON in markdown code blocks, adds extra text,
    or gets truncated mid-response.
    """
    text = response_text.strip()

    # Remove markdown code block wrappers if present
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    # Try to extract JSON from the response
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                result = json.loads(text[start:end])
            except json.JSONDecodeError:
                # Try to repair truncated JSON (e.g., cut off mid-string)
                result = _repair_truncated_json(text[start:])
                if result is None:
                    return None
        else:
            # No closing brace found — response was truncated
            start = text.find("{")
            if start != -1:
                result = _repair_truncated_json(text[start:])
                if result is None:
                    return None
            else:
                return None

    # Validate required fields
    if "intent" not in result or "confidence" not in result:
        return None

    # Normalize intent to lowercase
    result["intent"] = str(result["intent"]).lower().strip()

    # Validate intent is one of the expected categories
    if result["intent"] not in VALID_INTENTS:
        result["intent"] = None  # Invalid intent from LLM

    # Ensure confidence is a valid float between 0 and 1
    try:
        result["confidence"] = float(result["confidence"])
        result["confidence"] = max(0.0, min(1.0, result["confidence"]))
    except (ValueError, TypeError):
        result["confidence"] = 0.0

    # Ensure reason field exists
    if "reason" not in result or not result["reason"]:
        result["reason"] = "No reasoning provided."

    return result


def analyze_email(email_text: str) -> dict:
    """
    Analyze email content using the OpenRouter LLM API.

    Args:
        email_text (str): The raw email text to analyze.

    Returns:
        dict: {
            "intent": str or None,
            "confidence": float,
            "reason": str,
            "api_available": bool,
            "error": str or None
        }
    """
    # Default fallback response
    fallback = {
        "intent": None,
        "confidence": 0.0,
        "reason": "API unavailable — using ML model only.",
        "api_available": False,
        "error": None
    }

    # ---- Validate input ----
    if not email_text or not email_text.strip():
        fallback["error"] = "Empty email text provided."
        return fallback

    # ---- Check API key ----
    api_key = get_api_key()
    if not api_key:
        fallback["error"] = "OpenRouter API key not configured. Add it to .env file."
        return fallback

    # ---- Truncate very long emails ----
    if len(email_text) > MAX_EMAIL_LENGTH:
        email_text = email_text[:MAX_EMAIL_LENGTH] + "... [truncated]"

    # ---- Build request ----
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",  # Required by OpenRouter
        "X-Title": "Email Intent Classifier"
    }

    payload = {
        "model": get_model_name(),
        "messages": [
            {
                "role": "system",
                "content": "You are an email intent classification assistant. Always respond with valid JSON only."
            },
            {
                "role": "user",
                "content": _build_prompt(email_text)
            }
        ],
        "temperature": 0.1,  # Low temperature for consistent classification
        "max_tokens": 500
    }

    # ---- Make API call ----
    try:
        response = requests.post(
            OPENROUTER_API_URL,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        # Check HTTP status
        if response.status_code != 200:
            fallback["error"] = f"API returned status {response.status_code}: {response.text[:200]}"
            return fallback

        # Parse API response
        api_response = response.json()

        # Extract the LLM's message content
        choices = api_response.get("choices", [])
        if not choices:
            fallback["error"] = "API returned empty response (no choices)."
            return fallback

        message_content = choices[0].get("message", {}).get("content", "")
        if not message_content:
            fallback["error"] = "API returned empty message content."
            return fallback

        # Parse the LLM's structured response
        parsed = _parse_llm_response(message_content)
        if parsed is None:
            fallback["error"] = f"Could not parse LLM response: {message_content[:200]}"
            return fallback

        return {
            "intent": parsed["intent"],
            "confidence": parsed["confidence"],
            "reason": parsed["reason"],
            "api_available": True,
            "error": None
        }

    except requests.exceptions.Timeout:
        fallback["error"] = f"API request timed out after {REQUEST_TIMEOUT} seconds."
        return fallback

    except requests.exceptions.ConnectionError:
        fallback["error"] = "Could not connect to OpenRouter API. Check your internet connection."
        return fallback

    except requests.exceptions.RequestException as e:
        fallback["error"] = f"API request failed: {str(e)}"
        return fallback

    except Exception as e:
        fallback["error"] = f"Unexpected error during API call: {str(e)}"
        return fallback


# ============================================================
# Quick test when run directly
# ============================================================
if __name__ == "__main__":
    test_email = "I have been waiting for a response for 5 days now. This is unacceptable."
    print("Testing OpenRouter API integration...")
    print(f"Email: {test_email}")
    print("-" * 50)
    result = analyze_email(test_email)
    print(f"Intent:     {result['intent']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Reason:     {result['reason']}")
    print(f"Available:  {result['api_available']}")
    if result["error"]:
        print(f"Error:      {result['error']}")
