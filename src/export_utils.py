"""
Export & Report Generation Utilities
======================================
Provides functions to export prediction logs, corrections, and evaluation
metrics in CSV and JSON formats for download from the Streamlit dashboard.
"""

import json
import pandas as pd
from io import BytesIO, StringIO


def export_dataframe_csv(df: pd.DataFrame) -> bytes:
    """
    Convert a DataFrame to CSV bytes for download.

    Args:
        df: pandas DataFrame to export

    Returns:
        bytes: CSV content as bytes (ready for Streamlit download_button)
    """
    if df.empty:
        return b"No data to export."
    return df.to_csv(index=False).encode("utf-8")


def export_dataframe_json(df: pd.DataFrame) -> str:
    """
    Convert a DataFrame to JSON string for download.

    Args:
        df: pandas DataFrame to export

    Returns:
        str: JSON string
    """
    if df.empty:
        return json.dumps({"message": "No data to export."}, indent=2)
    return df.to_json(orient="records", indent=2)


def export_evaluation_json(metrics: dict, confusion_matrix_df: pd.DataFrame = None) -> str:
    """
    Export evaluation metrics and confusion matrix as a JSON string.

    Args:
        metrics: Dictionary of evaluation metrics (accuracy, precision, etc.)
        confusion_matrix_df: Optional confusion matrix as DataFrame

    Returns:
        str: JSON string with metrics and confusion matrix
    """
    export_data = {
        "metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()},
    }

    if confusion_matrix_df is not None:
        export_data["confusion_matrix"] = {
            "labels": list(confusion_matrix_df.columns),
            "matrix": confusion_matrix_df.values.tolist()
        }

    return json.dumps(export_data, indent=2)


def generate_summary_report(prediction_history_df: pd.DataFrame,
                            corrections_df: pd.DataFrame,
                            metrics: dict = None) -> dict:
    """
    Generate a summary report with aggregate statistics.

    Returns:
        dict with summary statistics
    """
    report = {
        "total_predictions": len(prediction_history_df) if not prediction_history_df.empty else 0,
        "total_corrections": len(corrections_df) if not corrections_df.empty else 0,
        "correction_rate": 0.0,
        "most_common_prediction": "N/A",
        "prediction_distribution": {},
        "model_metrics": metrics if metrics else {}
    }

    if not prediction_history_df.empty:
        # Most common prediction
        pred_counts = prediction_history_df["final_prediction"].value_counts()
        report["most_common_prediction"] = pred_counts.index[0] if len(pred_counts) > 0 else "N/A"
        report["prediction_distribution"] = pred_counts.to_dict()

        # Correction rate
        if report["total_predictions"] > 0:
            report["correction_rate"] = round(
                report["total_corrections"] / report["total_predictions"] * 100, 2
            )

    return report


# ============================================================
# Quick test when run directly
# ============================================================
if __name__ == "__main__":
    # Test with sample data
    sample_df = pd.DataFrame({
        "id": ["P1", "P2"],
        "email_text": ["test email 1", "test email 2"],
        "final_prediction": ["enquiry", "complaint"]
    })

    print("CSV Export:")
    print(export_dataframe_csv(sample_df).decode())

    print("\nJSON Export:")
    print(export_dataframe_json(sample_df))

    print("\nEvaluation JSON:")
    metrics = {"Accuracy": 0.92, "Precision": 0.91, "Recall": 0.90, "F1-Score": 0.905}
    print(export_evaluation_json(metrics))
