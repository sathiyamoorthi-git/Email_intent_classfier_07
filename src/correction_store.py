"""
Admin Correction Loop — Storage Module
========================================
Handles saving prediction history and admin corrections to CSV files.
This data can be used for:
- Reviewing past predictions
- Correcting wrong predictions
- Preparing data for future model retraining
- Generating reports and analytics

Storage Format:
- data/prediction_history.csv — All predictions made by the system
- data/corrections.csv — Admin-corrected labels
"""

import os
import pandas as pd
from datetime import datetime

# ============================================================
# File Paths
# ============================================================

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PREDICTION_HISTORY_PATH = os.path.normpath(os.path.join(DATA_DIR, "prediction_history.csv"))
CORRECTIONS_PATH = os.path.normpath(os.path.join(DATA_DIR, "corrections.csv"))

# Column definitions
PREDICTION_COLUMNS = [
    "id", "timestamp", "email_text", "ml_prediction", "ml_confidence",
    "llm_prediction", "llm_confidence", "llm_reasoning",
    "final_prediction", "final_confidence", "agreement", "used_fallback"
]

CORRECTION_COLUMNS = [
    "correction_id", "timestamp", "prediction_id", "email_text",
    "ml_prediction", "llm_prediction", "corrected_label"
]


def _ensure_file(path, columns):
    """Create CSV file with headers if it doesn't exist."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        df = pd.DataFrame(columns=columns)
        df.to_csv(path, index=False)


def _generate_id(prefix="P"):
    """Generate a simple unique ID based on timestamp."""
    return f"{prefix}{datetime.now().strftime('%Y%m%d%H%M%S%f')}"


# ============================================================
# Prediction History Functions
# ============================================================

def save_prediction(email_text: str, ml_prediction: str, ml_confidence: float,
                    llm_prediction: str, llm_confidence: float, llm_reasoning: str,
                    final_prediction: str, final_confidence: float,
                    agreement: bool, used_fallback: bool) -> str:
    """
    Save a prediction result to the history log.

    Returns:
        str: The generated prediction ID
    """
    _ensure_file(PREDICTION_HISTORY_PATH, PREDICTION_COLUMNS)

    pred_id = _generate_id("P")
    new_row = {
        "id": pred_id,
        "timestamp": datetime.now().isoformat(),
        "email_text": email_text[:500],  # Truncate for storage
        "ml_prediction": ml_prediction,
        "ml_confidence": round(ml_confidence, 4),
        "llm_prediction": llm_prediction if llm_prediction else "N/A",
        "llm_confidence": round(llm_confidence, 4) if llm_confidence else 0.0,
        "llm_reasoning": llm_reasoning if llm_reasoning else "N/A",
        "final_prediction": final_prediction,
        "final_confidence": round(final_confidence, 4),
        "agreement": str(agreement) if agreement is not None else "N/A",
        "used_fallback": str(used_fallback)
    }

    # Append to CSV
    row_df = pd.DataFrame([new_row])
    row_df.to_csv(PREDICTION_HISTORY_PATH, mode='a', header=False, index=False)

    return pred_id


def get_prediction_history() -> pd.DataFrame:
    """
    Load all prediction history from CSV.
    Returns empty DataFrame if no history exists.
    """
    _ensure_file(PREDICTION_HISTORY_PATH, PREDICTION_COLUMNS)
    try:
        df = pd.read_csv(PREDICTION_HISTORY_PATH)
        return df
    except Exception:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)


def get_prediction_by_id(pred_id: str) -> dict:
    """
    Retrieve a specific prediction by its ID.
    Returns None if not found.
    """
    df = get_prediction_history()
    match = df[df["id"] == pred_id]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


# ============================================================
# Correction Functions
# ============================================================

def save_correction(prediction_id: str, email_text: str,
                    ml_prediction: str, llm_prediction: str,
                    corrected_label: str) -> str:
    """
    Save an admin correction for a prediction.

    Args:
        prediction_id: ID of the original prediction being corrected
        email_text: The original email text
        ml_prediction: What the ML model predicted
        llm_prediction: What the LLM predicted
        corrected_label: The admin's corrected label

    Returns:
        str: The correction ID
    """
    _ensure_file(CORRECTIONS_PATH, CORRECTION_COLUMNS)

    correction_id = _generate_id("C")
    new_row = {
        "correction_id": correction_id,
        "timestamp": datetime.now().isoformat(),
        "prediction_id": prediction_id,
        "email_text": email_text[:500],
        "ml_prediction": ml_prediction,
        "llm_prediction": llm_prediction if llm_prediction else "N/A",
        "corrected_label": corrected_label
    }

    row_df = pd.DataFrame([new_row])
    row_df.to_csv(CORRECTIONS_PATH, mode='a', header=False, index=False)

    return correction_id


def get_corrections() -> pd.DataFrame:
    """
    Load all corrections from CSV.
    Returns empty DataFrame if no corrections exist.
    """
    _ensure_file(CORRECTIONS_PATH, CORRECTION_COLUMNS)
    try:
        df = pd.read_csv(CORRECTIONS_PATH)
        return df
    except Exception:
        return pd.DataFrame(columns=CORRECTION_COLUMNS)


def get_correction_stats() -> dict:
    """
    Get summary statistics about corrections.
    Returns:
        dict with total_corrections, most_corrected_from, most_corrected_to
    """
    df = get_corrections()

    if df.empty:
        return {
            "total_corrections": 0,
            "most_corrected_from": "N/A",
            "most_corrected_to": "N/A"
        }

    return {
        "total_corrections": len(df),
        "most_corrected_from": df["ml_prediction"].mode().iloc[0] if not df["ml_prediction"].mode().empty else "N/A",
        "most_corrected_to": df["corrected_label"].mode().iloc[0] if not df["corrected_label"].mode().empty else "N/A"
    }


# ============================================================
# Quick test when run directly
# ============================================================
if __name__ == "__main__":
    print("Testing correction store...")

    # Save a test prediction
    pred_id = save_prediction(
        email_text="Test email for correction loop",
        ml_prediction="enquiry",
        ml_confidence=0.85,
        llm_prediction="complaint",
        llm_confidence=0.72,
        llm_reasoning="Test reasoning",
        final_prediction="enquiry",
        final_confidence=0.85,
        agreement=False,
        used_fallback=False
    )
    print(f"Saved prediction: {pred_id}")

    # Save a correction
    corr_id = save_correction(
        prediction_id=pred_id,
        email_text="Test email for correction loop",
        ml_prediction="enquiry",
        llm_prediction="complaint",
        corrected_label="complaint"
    )
    print(f"Saved correction: {corr_id}")

    # View stats
    stats = get_correction_stats()
    print(f"Stats: {stats}")
