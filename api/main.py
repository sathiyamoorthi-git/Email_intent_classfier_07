from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import sys

# Add src to python path to import preprocess
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from preprocess import clean_text

app = FastAPI(title="Email Intent Classifier API")

# Define the request body schema
class PredictionRequest(BaseModel):
    text: str

# Define the response schema
class PredictionResponse(BaseModel):
    intent: str
    confidence: float

# Global variables for the loaded artifacts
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

@app.post("/predict", response_model=PredictionResponse)
def predict_intent(request: PredictionRequest):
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

@app.get("/")
def read_root():
    return {"message": "Email Intent Classifier API is running. Use POST /predict to classify."}
