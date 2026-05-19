"""
Model Evaluation Module (Enhanced)
====================================
Evaluates model predictions and generates visualizations including:
- Classification metrics (accuracy, precision, recall, F1)
- Confusion matrix heatmap
- Per-class classification report
- Metric bar charts

Used by both the training pipeline and the Streamlit dashboard.
"""

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/Streamlit use
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(y_true, y_pred, labels=None):
    """
    Evaluates model predictions and returns a dictionary of metrics.
    (Original function — kept for backward compatibility)
    """
    # Calculate metrics using 'weighted' average since it's a multiclass problem
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }

    # Generate confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels) if labels else pd.DataFrame(cm)

    print("\n--- Model Evaluation ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n--- Confusion Matrix ---")
    print(cm_df)

    return metrics, cm_df


# ============================================================
# New Visualization Functions (Week 2)
# ============================================================

def plot_confusion_matrix(cm_df: pd.DataFrame) -> plt.Figure:
    """
    Generate a confusion matrix heatmap using seaborn.

    Args:
        cm_df: Confusion matrix as a pandas DataFrame

    Returns:
        matplotlib Figure object (can be displayed in Streamlit with st.pyplot)
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        square=True
    )

    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold", pad=15)

    # Rotate tick labels for readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()
    return fig


def plot_metrics_bar(metrics: dict) -> plt.Figure:
    """
    Generate a bar chart of evaluation metrics.

    Args:
        metrics: Dictionary with metric names as keys and scores as values

    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(metrics.keys())
    values = [v * 100 for v in metrics.values()]  # Convert to percentages

    # Color bars based on score
    colors = []
    for v in values:
        if v >= 90:
            colors.append("#2ecc71")   # Green — excellent
        elif v >= 75:
            colors.append("#f39c12")   # Orange — good
        else:
            colors.append("#e74c3c")   # Red — needs improvement

    bars = ax.bar(names, values, color=colors, edgecolor="white", linewidth=1.5, width=0.6)

    # Add value labels on top of bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold"
        )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Model Evaluation Metrics", fontsize=14, fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig


def get_classification_report_df(y_true, y_pred, labels=None) -> pd.DataFrame:
    """
    Generate a per-class classification report as a pandas DataFrame.
    This is more detailed than the aggregate metrics.

    Returns:
        DataFrame with precision, recall, f1-score, support per class
    """
    report_dict = classification_report(
        y_true, y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    # Convert to DataFrame and format
    df = pd.DataFrame(report_dict).T

    # Round values
    for col in ["precision", "recall", "f1-score"]:
        if col in df.columns:
            df[col] = df[col].round(4)

    if "support" in df.columns:
        df["support"] = df["support"].astype(int)

    return df


def evaluate_model_full(model, vectorizer, data_path: str) -> dict:
    """
    Full evaluation pipeline: loads data, runs predictions, and returns
    all metrics + visualization-ready objects.

    Args:
        model: Trained sklearn model
        vectorizer: Fitted TF-IDF vectorizer
        data_path: Path to the CSV dataset

    Returns:
        dict with metrics, confusion matrix DataFrame, classification report DataFrame,
        and matplotlib figure objects
    """
    from preprocess import clean_text
    import os

    # Load data
    if not os.path.exists(data_path):
        return {"error": f"Dataset not found at {data_path}"}

    df = pd.read_csv(data_path)
    df["clean_text"] = df["email_text"].apply(clean_text)

    # Split (same as training for consistent evaluation)
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Predict
    X_test_vec = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_vec)

    labels = sorted(df["label"].unique().tolist())

    # Compute metrics
    metrics, cm_df = evaluate_model(y_test, y_pred, labels=labels)

    # Generate visualizations
    cm_fig = plot_confusion_matrix(cm_df)
    metrics_fig = plot_metrics_bar(metrics)

    # Per-class report
    report_df = get_classification_report_df(y_test, y_pred, labels=labels)

    return {
        "metrics": metrics,
        "confusion_matrix": cm_df,
        "confusion_matrix_fig": cm_fig,
        "metrics_fig": metrics_fig,
        "classification_report": report_df,
        "test_size": len(y_test),
        "labels": labels
    }
