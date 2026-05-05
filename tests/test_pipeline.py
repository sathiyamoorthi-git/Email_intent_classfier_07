import pytest
import pandas as pd
import numpy as np
from src.preprocess import clean_text
from src.evaluate import evaluate_model

def test_clean_text_basic():
    text = "Hello! Can you PLEASE reset my password? It's very urgent."
    cleaned = clean_text(text)
    assert "hello" in cleaned
    assert "please" in cleaned
    assert "!" not in cleaned
    assert "?" not in cleaned
    # Stopwords like 'you', 'my', 'it', 's', 'very' should be removed based on our STOPWORDS list
    assert "you" not in cleaned.split()

def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""

def test_clean_text_special_chars():
    assert clean_text("@#$%^&*()") == ""

def test_evaluate_model():
    y_true = ["enquiry", "complaint", "request", "payment", "follow-up"]
    y_pred = ["enquiry", "complaint", "request", "payment", "follow-up"]
    
    metrics, cm_df = evaluate_model(y_true, y_pred, labels=y_true)
    
    assert metrics["Accuracy"] == 1.0
    assert metrics["Precision"] == 1.0
    assert metrics["Recall"] == 1.0
    assert metrics["F1-Score"] == 1.0
    
    # Check confusion matrix shape (5x5)
    assert cm_df.shape == (5, 5)
    # Check diagonal is all 1s
    assert np.all(np.diag(cm_df) == 1)
