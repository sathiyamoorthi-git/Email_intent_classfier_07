"""
Email Intent Classifier — FastAPI Backend (Enhanced)
=====================================================
REST API providing:
- POST /predict — ML-only prediction (original)
- POST /predict/hybrid — Hybrid ML + LLM prediction
- POST /corrections — Submit a correction
- GET /corrections — View correction history
- GET /predictions/history — View prediction history
- GET /evaluation — Get model evaluation metrics
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict
import joblib
import os
import sys

# Add src to python path to import our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from preprocess import clean_text
from hybrid_predictor import predict_hybrid, predict_ml
from correction_store import (
    save_prediction, save_correction,
    get_prediction_history, get_corrections, get_correction_stats
)

app = FastAPI(
    title="Email Intent Classifier API",
    description="Hybrid AI Email Classification API — ML + LLM",
    version="2.0"
)

# ============================================================
# Request/Response Schemas
# ============================================================

class PredictionRequest(BaseModel):
    text: str = Field(..., description="Email text to classify")

class PredictionResponse(BaseModel):
    intent: str
    confidence: float

class HybridPredictionResponse(BaseModel):
    ml_prediction: str
    ml_confidence: float
    ml_all_probabilities: Dict[str, float]
    llm_prediction: Optional[str] = None
    llm_confidence: Optional[float] = None
    llm_reasoning: Optional[str] = None
    llm_available: bool
    final_prediction: str
    final_confidence: float
    agreement: Optional[bool] = None
    used_fallback: bool
    prediction_id: str

class CorrectionRequest(BaseModel):
    prediction_id: str = Field(..., description="ID of the prediction to correct")
    email_text: str = Field(..., description="Original email text")
    ml_prediction: str = Field(..., description="What ML predicted")
    llm_prediction: Optional[str] = Field(None, description="What LLM predicted")
    corrected_label: str = Field(..., description="The correct label")

class CorrectionResponse(BaseModel):
    correction_id: str
    message: str

# ============================================================
# Global Model Variables
# ============================================================

model = None
vectorizer = None

@app.on_event("startup")
def load_artifacts():
    global model, vectorizer
    model_path = "models/model.pkl"
    vec_path = "models/vectorizer.pkl"

    if os.path.exists(model_path) and os.path.exists(vec_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vec_path)
        print("Model and vectorizer loaded successfully.")
    else:
        print("Warning: Model or vectorizer not found. Please train the model first.")

# ============================================================
# Endpoints
# ============================================================

@app.get("/")
def read_root():
    return {
        "message": "Email Intent Classifier API v2.0 is running.",
        "endpoints": {
            "POST /predict": "ML-only prediction",
            "POST /predict/hybrid": "Hybrid ML + LLM prediction",
            "POST /corrections": "Submit a correction",
            "GET /corrections": "View corrections",
            "GET /predictions/history": "View prediction history",
            "GET /evaluation": "Get model evaluation metrics"
        }
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_intent(request: PredictionRequest):
    """ML-only prediction endpoint (backward compatible)."""
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    # Preprocess text
    cleaned_text = clean_text(request.text)

    # Edge case: after cleaning, the text is empty
    if not cleaned_text:
        return PredictionResponse(intent="unknown", confidence=0.0)

    # Vectorize
    vec_text = vectorizer.transform([cleaned_text])

    # Predict
    prediction = model.predict(vec_text)[0]

    # Get probability/confidence
    probs = model.predict_proba(vec_text)[0]
    confidence = max(probs)

    return PredictionResponse(intent=prediction, confidence=float(confidence))


@app.post("/predict/hybrid", response_model=HybridPredictionResponse)
def predict_hybrid_endpoint(request: PredictionRequest):
    """Hybrid ML + LLM prediction endpoint."""
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    # Run hybrid prediction
    result = predict_hybrid(request.text, model, vectorizer)

    # Save to prediction history
    pred_id = save_prediction(
        email_text=request.text,
        ml_prediction=result["ml_prediction"],
        ml_confidence=result["ml_confidence"],
        llm_prediction=result.get("llm_prediction"),
        llm_confidence=result.get("llm_confidence", 0.0),
        llm_reasoning=result.get("llm_reasoning"),
        final_prediction=result["final_prediction"],
        final_confidence=result["final_confidence"],
        agreement=result.get("agreement"),
        used_fallback=result.get("used_fallback", False)
    )

    return HybridPredictionResponse(
        ml_prediction=result["ml_prediction"],
        ml_confidence=result["ml_confidence"],
        ml_all_probabilities=result["ml_all_probabilities"],
        llm_prediction=result.get("llm_prediction"),
        llm_confidence=result.get("llm_confidence"),
        llm_reasoning=result.get("llm_reasoning"),
        llm_available=result.get("llm_available", False),
        final_prediction=result["final_prediction"],
        final_confidence=result["final_confidence"],
        agreement=result.get("agreement"),
        used_fallback=result.get("used_fallback", False),
        prediction_id=pred_id
    )


@app.post("/corrections", response_model=CorrectionResponse)
def submit_correction(request: CorrectionRequest):
    """Submit an admin correction for a prediction."""
    valid_labels = {"enquiry", "complaint", "request", "payment", "follow-up"}
    if request.corrected_label not in valid_labels:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid label. Must be one of: {', '.join(valid_labels)}"
        )

    corr_id = save_correction(
        prediction_id=request.prediction_id,
        email_text=request.email_text,
        ml_prediction=request.ml_prediction,
        llm_prediction=request.llm_prediction or "N/A",
        corrected_label=request.corrected_label
    )

    return CorrectionResponse(
        correction_id=corr_id,
        message=f"Correction saved. Corrected to: {request.corrected_label}"
    )


@app.get("/corrections")
def get_corrections_endpoint():
    """Retrieve all corrections."""
    df = get_corrections()
    stats = get_correction_stats()
    return {
        "stats": stats,
        "corrections": df.to_dict(orient="records") if not df.empty else []
    }


@app.get("/predictions/history")
def get_history_endpoint():
    """Retrieve prediction history."""
    df = get_prediction_history()
    return {
        "total": len(df),
        "predictions": df.to_dict(orient="records") if not df.empty else []
    }


@app.get("/evaluation")
def get_evaluation():
    """Get model evaluation metrics."""
    if model is None or vectorizer is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    from evaluate import evaluate_model_full
    data_path = "data/emails.csv"
    result = evaluate_model_full(model, vectorizer, data_path)

    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])

    return {
        "metrics": result["metrics"],
        "test_size": result["test_size"],
        "labels": result["labels"],
        "confusion_matrix": result["confusion_matrix"].to_dict()
    }
