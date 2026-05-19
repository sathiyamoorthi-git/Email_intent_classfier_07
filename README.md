# 📧 Email Intent Classifier

> **Project Code:** PRJ-078 | **Category:** Text Classification Systems | **Domain:** Operations | **Focus:** AI/ML

An AI-powered email intent classification system that combines traditional Machine Learning with LLM-based analysis via OpenRouter API to provide accurate, explainable email categorization.

---

## ✨ Features

- **Hybrid AI Classification** — Combines TF-IDF + Logistic Regression with OpenRouter LLM analysis
- **5 Intent Categories** — Enquiry, Complaint, Request, Payment, Follow-up
- **Confidence Scores** — Per-class probability breakdown
- **AI Reasoning** — Natural-language explanation of classification decisions
- **Smart Fallback** — Automatically uses LLM when ML confidence is low
- **Admin Correction Loop** — Review and correct predictions for future retraining
- **Export Reports** — Download predictions, corrections, and metrics as CSV/JSON
- **Evaluation Dashboard** — Confusion matrix heatmaps, metric charts, per-class reports
- **REST API** — Full FastAPI backend with hybrid prediction endpoints
- **Edge-Case Handling** — Graceful handling of empty input, long text, API failures

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│              Email Input                    │
└──────────────────┬──────────────────────────┘
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
┌──────────────┐       ┌──────────────┐
│  ML Model    │       │  OpenRouter  │
│  TF-IDF +    │       │  LLM API     │
│  LogReg      │       │  (Analysis)  │
└──────┬───────┘       └──────┬───────┘
       │                      │
       └──────────┬───────────┘
                  ▼
       ┌──────────────────┐
       │  Hybrid Engine   │
       │  (Compare +      │
       │   Fallback)      │
       └────────┬─────────┘
                ▼
       ┌──────────────────┐
       │  Final Prediction│
       │  + Confidence    │
       │  + Reasoning     │
       └──────────────────┘
```

**ML Model** is the primary classifier (fast, consistent, offline).
**OpenRouter LLM** provides reasoning, handles nuance, and acts as a fallback.

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| Backend API | FastAPI + Uvicorn |
| ML Model | scikit-learn (TF-IDF + Logistic Regression) |
| LLM Engine | OpenRouter API |
| Data Processing | Pandas |
| Frontend | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Environment | python-dotenv |
| Testing | pytest |

---

## 📁 Project Structure

```
Email_intent_classfier_project/
├── api/
│   └── main.py              # FastAPI backend (REST API)
├── data/
│   ├── emails.csv            # Training dataset
│   ├── prediction_history.csv # Prediction logs (auto-generated)
│   └── corrections.csv       # Admin corrections (auto-generated)
├── models/
│   ├── model.pkl             # Trained ML model
│   └── vectorizer.pkl        # Fitted TF-IDF vectorizer
├── src/
│   ├── preprocess.py         # Text cleaning/preprocessing
│   ├── dataset.py            # Synthetic dataset generator
│   ├── train.py              # Model training pipeline
│   ├── evaluate.py           # Evaluation metrics & visualization
│   ├── openrouter_api.py     # OpenRouter LLM integration
│   ├── hybrid_predictor.py   # Hybrid ML + LLM prediction engine
│   ├── correction_store.py   # Admin correction loop storage
│   └── export_utils.py       # CSV/JSON export utilities
├── tests/
│   ├── test_pipeline.py      # Preprocessing & evaluation tests
│   ├── test_api.py           # FastAPI endpoint tests
│   ├── test_openrouter.py    # OpenRouter API integration tests
│   ├── test_hybrid.py        # Hybrid prediction tests
│   ├── test_corrections.py   # Correction loop tests
│   └── test_export.py        # Export functionality tests
├── app.py                    # Streamlit dashboard (main UI)
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── README.md                 # This file
├── PROJECT_CONTEXT.md        # Detailed project context
└── DEMO_VIVA.md              # Demo script & viva preparation
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone <repository_url>
cd Email_intent_classfier_project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure OpenRouter API (Optional)
```bash
# Copy the example environment file
copy .env.example .env

# Edit .env and add your API key from https://openrouter.ai/keys
# OPENROUTER_API_KEY=your_actual_key_here
```
> **Note:** The system works without an API key (ML-only mode). The LLM features require a valid OpenRouter API key.

### 4. Generate Dataset & Train Model
```bash
python src/dataset.py
python src/train.py
```

---

## 🖥️ Usage

### Option A: Streamlit Dashboard (Recommended)
```bash
streamlit run app.py
```
Opens at `http://localhost:8501` with 5 pages:
- 🏠 **Classify Email** — Hybrid AI classification
- 📊 **Model Evaluation** — Metrics & charts
- 🔧 **Admin Corrections** — Review & correct predictions
- 📤 **Export Reports** — Download data
- ℹ️ **About** — Project info

### Option B: FastAPI REST API
```bash
uvicorn api.main:app --reload
```
Available at `http://127.0.0.1:8000` | Docs at `http://127.0.0.1:8000/docs`

#### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/predict` | ML-only prediction |
| POST | `/predict/hybrid` | Hybrid ML + LLM prediction |
| POST | `/corrections` | Submit a correction |
| GET | `/corrections` | View corrections |
| GET | `/predictions/history` | View prediction history |
| GET | `/evaluation` | Get evaluation metrics |

#### Example API Call
```bash
curl -X POST http://127.0.0.1:8000/predict/hybrid \
  -H "Content-Type: application/json" \
  -d '{"text": "I want to cancel my subscription immediately."}'
```

---

## 🧪 Running Tests
```bash
# Run all tests
pytest tests/ -v

# Run specific test modules
pytest tests/test_openrouter.py -v
pytest tests/test_hybrid.py -v
pytest tests/test_corrections.py -v
pytest tests/test_export.py -v
```

---

## 📊 Screenshots

> Screenshots of the running application can be captured using the Streamlit dashboard.

- **Classify Email Page** — Hybrid AI classification with ML and LLM results
- **Model Evaluation** — Confusion matrix heatmap and metric bar charts
- **Admin Corrections** — Prediction history and correction submission
- **Export Reports** — Downloadable CSV/JSON reports

---

## 🔮 Future Enhancements

- Deep learning models (LSTM, BERT)
- Multilingual email support
- Cloud deployment (Render / AWS / Azure)
- Real email system integration (IMAP/POP3)
- Active learning loop with corrected data
- Model versioning and A/B testing

---

## 📝 License

This project is developed for academic purposes as part of the AI/ML curriculum.
