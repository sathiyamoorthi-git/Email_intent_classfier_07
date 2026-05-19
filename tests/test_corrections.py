"""
Tests for Admin Correction Loop
=================================
Tests prediction history saving/loading and correction submission/retrieval.
"""

import pytest
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.correction_store import (
    save_prediction, save_correction,
    get_prediction_history, get_corrections, get_correction_stats,
    PREDICTION_COLUMNS, CORRECTION_COLUMNS
)


class TestPredictionHistory:

    def test_save_prediction_returns_id(self):
        pred_id = save_prediction(
            email_text="Test email", ml_prediction="enquiry", ml_confidence=0.85,
            llm_prediction="enquiry", llm_confidence=0.90, llm_reasoning="Test",
            final_prediction="enquiry", final_confidence=0.85,
            agreement=True, used_fallback=False
        )
        assert pred_id is not None and pred_id.startswith("P")

    def test_save_and_retrieve_prediction(self):
        save_prediction(
            email_text="Retrieval test", ml_prediction="complaint", ml_confidence=0.75,
            llm_prediction="complaint", llm_confidence=0.80, llm_reasoning="Upset",
            final_prediction="complaint", final_confidence=0.75,
            agreement=True, used_fallback=False
        )
        history = get_prediction_history()
        assert not history.empty

    def test_prediction_history_columns(self):
        history = get_prediction_history()
        for col in PREDICTION_COLUMNS:
            assert col in history.columns

    def test_save_prediction_with_none_llm(self):
        pred_id = save_prediction(
            email_text="ML-only test", ml_prediction="request", ml_confidence=0.92,
            llm_prediction=None, llm_confidence=None, llm_reasoning=None,
            final_prediction="request", final_confidence=0.92,
            agreement=None, used_fallback=False
        )
        assert pred_id.startswith("P")


class TestCorrections:

    def test_save_correction_returns_id(self):
        corr_id = save_correction(
            prediction_id="P_TEST_001", email_text="Test email",
            ml_prediction="enquiry", llm_prediction="complaint",
            corrected_label="complaint"
        )
        assert corr_id is not None and corr_id.startswith("C")

    def test_save_and_retrieve_correction(self):
        save_correction(
            prediction_id="P_TEST_002", email_text="Another test",
            ml_prediction="payment", llm_prediction="request",
            corrected_label="request"
        )
        corrections = get_corrections()
        assert not corrections.empty

    def test_correction_columns(self):
        save_correction(
            prediction_id="P_COL", email_text="Column test",
            ml_prediction="enquiry", llm_prediction="enquiry",
            corrected_label="complaint"
        )
        corrections = get_corrections()
        for col in CORRECTION_COLUMNS:
            assert col in corrections.columns


class TestCorrectionStats:

    def test_stats_structure(self):
        stats = get_correction_stats()
        assert "total_corrections" in stats
        assert "most_corrected_from" in stats
        assert "most_corrected_to" in stats
        assert stats["total_corrections"] >= 0


class TestEdgeCases:

    def test_save_prediction_long_email(self):
        pred_id = save_prediction(
            email_text="A" * 10000, ml_prediction="enquiry", ml_confidence=0.5,
            llm_prediction=None, llm_confidence=None, llm_reasoning=None,
            final_prediction="enquiry", final_confidence=0.5,
            agreement=None, used_fallback=False
        )
        assert pred_id is not None

    def test_save_correction_special_chars(self):
        corr_id = save_correction(
            prediction_id="P_SPECIAL", email_text="Email @#$%^&*()",
            ml_prediction="enquiry", llm_prediction="N/A",
            corrected_label="complaint"
        )
        assert corr_id is not None
