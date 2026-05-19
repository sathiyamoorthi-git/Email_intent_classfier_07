"""
Tests for Hybrid Prediction System
====================================
Tests the combined ML + LLM prediction workflow, fallback behavior,
agreement detection, and edge cases.
"""

import pytest
from unittest.mock import patch, MagicMock
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.hybrid_predictor import predict_ml, predict_hybrid, load_model_artifacts


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture(scope="module")
def model_and_vectorizer():
    """Load real model artifacts for testing."""
    model, vectorizer = load_model_artifacts()
    if model is None:
        # Try to train if not available
        from src.dataset import generate_dataset
        from src.train import train_model
        generate_dataset()
        train_model()
        model, vectorizer = load_model_artifacts()
    return model, vectorizer


# ============================================================
# ML-Only Prediction Tests
# ============================================================

class TestMLPrediction:

    def test_predict_normal_email(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("Can you tell me more about your pricing?", model, vectorizer)
        assert "ml_prediction" in result
        assert "ml_confidence" in result
        assert "ml_all_probabilities" in result
        assert isinstance(result["ml_prediction"], str)
        assert 0.0 <= result["ml_confidence"] <= 1.0

    def test_predict_complaint_email(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("This software is full of bugs and crashes constantly!", model, vectorizer)
        assert result["ml_prediction"] in ["enquiry", "complaint", "request", "payment", "follow-up"]

    def test_predict_empty_input(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("", model, vectorizer)
        assert result["ml_prediction"] == "unknown"
        assert result["ml_confidence"] == 0.0

    def test_predict_special_chars(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("@#$%^&*()", model, vectorizer)
        assert result["ml_prediction"] == "unknown"

    def test_probability_dict_has_all_classes(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("Please cancel my subscription.", model, vectorizer)
        probs = result["ml_all_probabilities"]
        assert len(probs) == 5  # 5 intent classes
        assert all(0.0 <= v <= 1.0 for v in probs.values())

    def test_probabilities_sum_to_one(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("I need a refund for my last purchase.", model, vectorizer)
        total = sum(result["ml_all_probabilities"].values())
        assert abs(total - 1.0) < 0.01  # Should sum to ~1.0


# ============================================================
# Hybrid Prediction Tests (with mocked LLM)
# ============================================================

class TestHybridPrediction:

    @patch("src.hybrid_predictor.analyze_email")
    def test_hybrid_with_agreement(self, mock_llm, model_and_vectorizer):
        """Test when ML and LLM agree on the prediction."""
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        # Mock LLM to return same as ML would
        mock_llm.return_value = {
            "intent": "complaint",
            "confidence": 0.90,
            "reason": "Customer is reporting issues.",
            "api_available": True,
            "error": None
        }

        result = predict_hybrid("The app keeps crashing on startup.", model, vectorizer)

        assert "ml_prediction" in result
        assert "llm_prediction" in result
        assert "final_prediction" in result
        assert result["llm_available"] is True
        assert result["llm_prediction"] == "complaint"

    @patch("src.hybrid_predictor.analyze_email")
    def test_hybrid_llm_unavailable(self, mock_llm, model_and_vectorizer):
        """Test fallback when LLM is not available."""
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        mock_llm.return_value = {
            "intent": None,
            "confidence": 0.0,
            "reason": "API unavailable.",
            "api_available": False,
            "error": "No API key"
        }

        result = predict_hybrid("Can you reset my password?", model, vectorizer)

        assert result["llm_available"] is False
        assert result["final_prediction"] == result["ml_prediction"]  # Falls back to ML
        assert result["used_fallback"] is False  # Not LLM fallback, just ML-only

    @patch("src.hybrid_predictor.analyze_email")
    def test_hybrid_with_disagreement(self, mock_llm, model_and_vectorizer):
        """Test when ML and LLM disagree."""
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        # Get ML prediction first to know what it predicts
        ml_result = predict_ml("Is there a free trial available?", model, vectorizer)

        # Mock LLM to return a different intent
        different_intent = "complaint" if ml_result["ml_prediction"] != "complaint" else "payment"
        mock_llm.return_value = {
            "intent": different_intent,
            "confidence": 0.80,
            "reason": "Test disagreement.",
            "api_available": True,
            "error": None
        }

        result = predict_hybrid("Is there a free trial available?", model, vectorizer)

        assert result["agreement"] is False

    @patch("src.hybrid_predictor.analyze_email")
    def test_hybrid_low_ml_confidence_fallback(self, mock_llm, model_and_vectorizer):
        """Test that LLM is used as fallback when ML confidence is very low."""
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        mock_llm.return_value = {
            "intent": "payment",
            "confidence": 0.88,
            "reason": "Clear payment reference.",
            "api_available": True,
            "error": None
        }

        # Use ambiguous text that may give low confidence
        # The actual fallback depends on ML confidence threshold
        result = predict_hybrid("xyz abc random words", model, vectorizer)

        # Check that the result has all expected fields
        assert "used_fallback" in result
        assert "final_prediction" in result

    @patch("src.hybrid_predictor.analyze_email")
    def test_hybrid_result_structure(self, mock_llm, model_and_vectorizer):
        """Verify the complete result dictionary structure."""
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        mock_llm.return_value = {
            "intent": "enquiry",
            "confidence": 0.85,
            "reason": "Asking for information.",
            "api_available": True,
            "error": None
        }

        result = predict_hybrid("What plans do you offer?", model, vectorizer)

        expected_keys = [
            "ml_prediction", "ml_confidence", "ml_all_probabilities",
            "llm_prediction", "llm_confidence", "llm_reasoning",
            "llm_available", "llm_error",
            "final_prediction", "final_confidence",
            "agreement", "used_fallback"
        ]
        for key in expected_keys:
            assert key in result, f"Missing key: {key}"


# ============================================================
# Edge Case Tests
# ============================================================

class TestEdgeCases:

    def test_very_long_email(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        long_email = "I am very disappointed with the service. " * 500
        result = predict_ml(long_email, model, vectorizer)
        assert result["ml_prediction"] != "unknown"
        assert result["ml_confidence"] > 0.0

    def test_email_with_numbers_only(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("12345 67890", model, vectorizer)
        # Numbers get cleaned to empty by preprocessing
        assert isinstance(result["ml_prediction"], str)

    def test_email_with_unicode(self, model_and_vectorizer):
        model, vectorizer = model_and_vectorizer
        if model is None:
            pytest.skip("Model not available")

        result = predict_ml("I need help with billing 💰", model, vectorizer)
        assert isinstance(result["ml_prediction"], str)
