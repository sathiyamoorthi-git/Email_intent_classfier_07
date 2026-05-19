"""
Tests for Export & Report Generation
======================================
Tests CSV/JSON export functions and summary report generation.
"""

import pytest
import json
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.export_utils import (
    export_dataframe_csv, export_dataframe_json,
    export_evaluation_json, generate_summary_report
)


class TestCSVExport:

    def test_export_csv_returns_bytes(self):
        df = pd.DataFrame({"col1": [1, 2], "col2": ["a", "b"]})
        result = export_dataframe_csv(df)
        assert isinstance(result, bytes)
        assert b"col1" in result
        assert b"col2" in result

    def test_export_empty_csv(self):
        df = pd.DataFrame()
        result = export_dataframe_csv(df)
        assert isinstance(result, bytes)

    def test_csv_has_correct_rows(self):
        df = pd.DataFrame({"x": [1, 2, 3]})
        csv_str = export_dataframe_csv(df).decode("utf-8")
        lines = csv_str.strip().split("\n")
        assert len(lines) == 4  # header + 3 rows


class TestJSONExport:

    def test_export_json_valid(self):
        df = pd.DataFrame({"intent": ["enquiry"], "confidence": [0.9]})
        result = export_dataframe_json(df)
        parsed = json.loads(result)
        assert isinstance(parsed, list)
        assert parsed[0]["intent"] == "enquiry"

    def test_export_empty_json(self):
        df = pd.DataFrame()
        result = export_dataframe_json(df)
        parsed = json.loads(result)
        assert "message" in parsed

    def test_evaluation_json_with_metrics(self):
        metrics = {"Accuracy": 0.92, "Precision": 0.91, "Recall": 0.90, "F1-Score": 0.905}
        result = export_evaluation_json(metrics)
        parsed = json.loads(result)
        assert "metrics" in parsed
        assert parsed["metrics"]["Accuracy"] == 0.92

    def test_evaluation_json_with_confusion_matrix(self):
        metrics = {"Accuracy": 0.85}
        cm = pd.DataFrame([[10, 2], [1, 12]], columns=["A", "B"], index=["A", "B"])
        result = export_evaluation_json(metrics, cm)
        parsed = json.loads(result)
        assert "confusion_matrix" in parsed
        assert parsed["confusion_matrix"]["labels"] == ["A", "B"]


class TestSummaryReport:

    def test_report_with_data(self):
        history = pd.DataFrame({
            "final_prediction": ["enquiry", "enquiry", "complaint"]
        })
        corrections = pd.DataFrame({"id": ["C1"]})
        metrics = {"Accuracy": 0.90}

        report = generate_summary_report(history, corrections, metrics)
        assert report["total_predictions"] == 3
        assert report["total_corrections"] == 1
        assert report["most_common_prediction"] == "enquiry"

    def test_report_empty_data(self):
        report = generate_summary_report(pd.DataFrame(), pd.DataFrame())
        assert report["total_predictions"] == 0
        assert report["total_corrections"] == 0

    def test_correction_rate_calculation(self):
        history = pd.DataFrame({"final_prediction": ["a"] * 10})
        corrections = pd.DataFrame({"id": ["C1", "C2"]})
        report = generate_summary_report(history, corrections)
        assert report["correction_rate"] == 20.0
