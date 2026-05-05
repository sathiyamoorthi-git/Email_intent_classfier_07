import pytest
from fastapi.testclient import TestClient
from api.main import app, load_artifacts
from src.dataset import generate_dataset
from src.train import train_model
import os

client = TestClient(app)

@pytest.fixture(scope="module", autouse=True)
def setup_model():
    """
    Ensure the dataset and model exist before running tests.
    """
    if not os.path.exists("models/model.pkl"):
        print("Training model for tests...")
        generate_dataset()
        train_model()
    
    # Load model manually for the FastAPI app context
    load_artifacts()
    yield

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_predict_valid_input():
    response = client.post(
        "/predict",
        json={"text": "How do I reset my password?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "intent" in data
    assert "confidence" in data
    assert isinstance(data["confidence"], float)
    assert 0.0 <= data["confidence"] <= 1.0

def test_predict_empty_input():
    response = client.post(
        "/predict",
        json={"text": ""}
    )
    assert response.status_code == 400
    assert "Input text cannot be empty" in response.json()["detail"]

def test_predict_whitespace_input():
    response = client.post(
        "/predict",
        json={"text": "   "}
    )
    assert response.status_code == 400

def test_predict_special_chars():
    response = client.post(
        "/predict",
        json={"text": "@#$%^&*()"}
    )
    # The preprocessor will clean this to an empty string
    # Our API logic returns "unknown" for empty cleaned text
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "unknown"
    assert data["confidence"] == 0.0

def test_predict_long_input():
    long_text = "This is a very long text. " * 100
    response = client.post(
        "/predict",
        json={"text": long_text}
    )
    assert response.status_code == 200
    data = response.json()
    assert "intent" in data
