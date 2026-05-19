"""
Hybrid Prediction System
=========================
Combines the traditional ML model (TF-IDF + Logistic Regression) with
the OpenRouter LLM-based analysis to provide a robust, dual-engine
classification system.

Workflow:
1. ML model predicts intent with confidence scores (primary)
2. OpenRouter API analyzes the same email (secondary)
3. Results are compared and a final prediction is produced
4. If ML confidence is low (<50%), LLM result is used as fallback

Why Hybrid AI?
- ML models are fast, consistent, and work offline
- LLMs provide reasoning, handle nuance, and understand context
- Combining both gives the best of both worlds
"""

import joblib
import os
from preprocess import clean_text
from openrouter_api import analyze_email

# ============================================================
# Configuration
# ============================================================

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "vectorizer.pkl")
LOW_CONFIDENCE_THRESHOLD = 0.50  # Below this, consider LLM fallback


def load_model_artifacts():
    """
    Load the trained ML model and TF-IDF vectorizer from disk.
    Returns (model, vectorizer) tuple, or (None, None) if not found.
    """
    model_path = os.path.normpath(MODEL_PATH)
    vec_path = os.path.normpath(VECTORIZER_PATH)

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        print(f"Warning: Model artifacts not found at {model_path}")
        return None, None

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    return model, vectorizer


def predict_ml(email_text: str, model, vectorizer) -> dict:
    """
    Run ML-only prediction on the given email text.

    Args:
        email_text: Raw email text
        model: Trained sklearn model
        vectorizer: Fitted TF-IDF vectorizer

    Returns:
        dict with ml_prediction, ml_confidence, and ml_all_probabilities
    """
    # Preprocess
    cleaned = clean_text(email_text)

    if not cleaned:
        return {
            "ml_prediction": "unknown",
            "ml_confidence": 0.0,
            "ml_all_probabilities": {}
        }

    # Vectorize and predict
    vec_text = vectorizer.transform([cleaned])
    prediction = model.predict(vec_text)[0]

    # Get probability scores for all classes
    probabilities = model.predict_proba(vec_text)[0]
    class_labels = model.classes_

    # Build probability dictionary
    prob_dict = {label: round(float(prob), 4) for label, prob in zip(class_labels, probabilities)}

    return {
        "ml_prediction": prediction,
        "ml_confidence": round(float(max(probabilities)), 4),
        "ml_all_probabilities": prob_dict
    }


def predict_hybrid(email_text: str, model, vectorizer) -> dict:
    """
    Run the full hybrid prediction pipeline (ML + LLM).

    Args:
        email_text: Raw email text
        model: Trained sklearn model
        vectorizer: Fitted TF-IDF vectorizer

    Returns:
        dict: {
            "ml_prediction": str,
            "ml_confidence": float,
            "ml_all_probabilities": dict,
            "llm_prediction": str or None,
            "llm_confidence": float or None,
            "llm_reasoning": str or None,
            "llm_available": bool,
            "llm_error": str or None,
            "final_prediction": str,
            "final_confidence": float,
            "agreement": bool or None,
            "used_fallback": bool
        }
    """
    # ---- Step 1: ML Prediction ----
    ml_result = predict_ml(email_text, model, vectorizer)

    # ---- Step 2: LLM Analysis ----
    llm_result = analyze_email(email_text)

    # ---- Step 3: Build hybrid result ----
    result = {
        # ML results
        "ml_prediction": ml_result["ml_prediction"],
        "ml_confidence": ml_result["ml_confidence"],
        "ml_all_probabilities": ml_result["ml_all_probabilities"],

        # LLM results
        "llm_prediction": llm_result["intent"],
        "llm_confidence": llm_result["confidence"],
        "llm_reasoning": llm_result["reason"],
        "llm_available": llm_result["api_available"],
        "llm_error": llm_result["error"],

        # Final decision (computed below)
        "final_prediction": ml_result["ml_prediction"],
        "final_confidence": ml_result["ml_confidence"],
        "agreement": None,
        "used_fallback": False
    }

    # ---- Step 4: Comparison and fallback logic ----
    if llm_result["api_available"] and llm_result["intent"] is not None:
        # Check if ML and LLM agree
        result["agreement"] = (ml_result["ml_prediction"] == llm_result["intent"])

        # Fallback: If ML confidence is low and LLM is available, use LLM
        if ml_result["ml_confidence"] < LOW_CONFIDENCE_THRESHOLD:
            result["final_prediction"] = llm_result["intent"]
            result["final_confidence"] = llm_result["confidence"]
            result["used_fallback"] = True
        else:
            # ML is confident — use ML prediction as final
            result["final_prediction"] = ml_result["ml_prediction"]
            result["final_confidence"] = ml_result["ml_confidence"]
    else:
        # LLM unavailable — ML is the sole predictor
        result["final_prediction"] = ml_result["ml_prediction"]
        result["final_confidence"] = ml_result["ml_confidence"]

    return result


# ============================================================
# Quick test when run directly
# ============================================================
if __name__ == "__main__":
    print("Loading model artifacts...")
    model, vectorizer = load_model_artifacts()

    if model is None:
        print("Error: No model found. Run 'python src/train.py' first.")
    else:
        test_email = "I would like to cancel my subscription immediately."
        print(f"\nTest Email: {test_email}")
        print("=" * 60)

        result = predict_hybrid(test_email, model, vectorizer)

        print(f"\n--- ML Model ---")
        print(f"Prediction:  {result['ml_prediction']}")
        print(f"Confidence:  {result['ml_confidence']:.1%}")

        print(f"\n--- LLM (OpenRouter) ---")
        print(f"Prediction:  {result['llm_prediction']}")
        print(f"Confidence:  {result['llm_confidence']}")
        print(f"Reasoning:   {result['llm_reasoning']}")
        print(f"Available:   {result['llm_available']}")

        print(f"\n--- Final Decision ---")
        print(f"Prediction:  {result['final_prediction']}")
        print(f"Confidence:  {result['final_confidence']:.1%}")
        print(f"Agreement:   {result['agreement']}")
        print(f"Fallback:    {result['used_fallback']}")
