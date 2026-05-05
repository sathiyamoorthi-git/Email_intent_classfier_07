# Email Intent Classifier

This project is an Email Intent Classification system that categorizes incoming emails into predefined intents (Enquiry, Complaint, Request, Payment, Follow-up). It includes a machine learning model, a FastAPI backend, and a Streamlit frontend UI.

## Project Structure

- `api/` - FastAPI application for serving predictions
- `app.py` - Streamlit application for a user-friendly UI
- `data/` - Datasets for training and testing
- `models/` - Saved trained models and vectorizers
- `src/` - Source code for dataset generation, preprocessing, model training, and evaluation
- `tests/` - Pytest tests for ensuring code reliability

## Setup Instructions

1. Clone the repository and navigate to the project root directory.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

### 1. Generate Dataset (Optional if data already exists)
Generate the synthetic dataset required for training:
```bash
python src/dataset.py
```

### 2. Train the Model
Train the intent classification model and save the model artifacts:
```bash
python src/train.py
```

### 3. Evaluate the Model
Evaluate the trained model's performance on the test set:
```bash
python src/evaluate.py
```

## Running the Applications

### Option A: Run Streamlit UI (Web Interface)
To launch the interactive frontend where you can test emails manually:
```bash
streamlit run app.py
```
This will open the application in your default web browser (typically at `http://localhost:8501`).

### Option B: Run FastAPI Backend (REST API)
To start the REST API for programmatically making predictions:
```bash
uvicorn api.main:app --reload
```
The API will be available at `http://127.0.0.1:8000`. 
You can view the interactive API documentation at `http://127.0.0.1:8000/docs`.

## Running Tests
To run the automated test suite using pytest:
```bash
pytest tests/
```
