# 🎤 Demo & Viva Preparation Guide

## 📌 2-Minute Demo Script

### Opening (15 seconds)
> "This is the Email Intent Classifier — a hybrid AI system that combines traditional machine learning with LLM-powered analysis to classify emails into 5 categories: enquiry, complaint, request, payment, and follow-up."

### Live Demo (90 seconds)
1. **Open Streamlit dashboard** (`streamlit run app.py`)
2. **Classify an email** — paste: *"The app keeps crashing on startup and I've lost all my data."*
3. **Show the results** — ML prediction, LLM analysis, confidence scores, AI reasoning
4. **Switch to Evaluation page** — show confusion matrix, metric charts
5. **Show Admin Corrections** — demonstrate correcting a prediction
6. **Show Export** — download a CSV report

### Closing (15 seconds)
> "The system uses a hybrid approach where ML handles fast classification and the LLM provides intelligent reasoning. When ML confidence is low, the LLM automatically acts as a fallback. All predictions are logged and can be corrected by admins for future retraining."

---

## 🏗️ Architecture Walkthrough

### Data Flow
```
Email Text → Preprocessing → TF-IDF Vectorization → ML Prediction
                                                    ↓
Email Text → OpenRouter LLM API → LLM Analysis     ↓
                                                    ↓
                            Hybrid Engine (Compare + Fallback)
                                                    ↓
                            Final Prediction + Confidence + Reasoning
                                                    ↓
                            Save to History → Display to User
```

### Key Design Decisions
1. **ML as primary** — Fast, consistent, works offline
2. **LLM as secondary** — Provides reasoning and handles edge cases
3. **Automatic fallback** — When ML confidence < 50%, LLM takes over
4. **CSV-based storage** — Lightweight, no database setup needed
5. **Modular architecture** — Each component is a separate module

---

## 🧠 Key Concepts Explained

### TF-IDF (Term Frequency - Inverse Document Frequency)
- **What:** Converts text into numerical vectors
- **How:** Measures word importance — words common in one document but rare overall get higher scores
- **Why:** Simple, effective for short-text classification
- **Example:** In "cancel my subscription", "cancel" and "subscription" get high TF-IDF scores because they're meaningful, while "my" gets filtered out as a stopword

### Logistic Regression
- **What:** A classification algorithm that predicts probabilities
- **How:** Learns weights for each feature (TF-IDF term) per class
- **Why:** Fast training, provides probability scores, interpretable
- **Key feature:** `predict_proba()` gives us confidence scores for each class

### OpenRouter API
- **What:** A unified API gateway to access multiple LLMs
- **How:** We send the email text with a structured prompt, LLM returns intent + confidence + reasoning
- **Why:** Provides natural-language reasoning that ML cannot
- **Model used:** `meta-llama/llama-3.1-8b-instruct:free`

### Confidence Score
- **ML Confidence:** Comes from `predict_proba()` — probability of the predicted class
- **LLM Confidence:** Self-reported by the LLM in its response
- **Usage:** If ML confidence is below 50%, the system falls back to LLM prediction

### Hybrid AI Systems
- **Definition:** Systems that combine multiple AI approaches
- **Our implementation:** Traditional ML + LLM
- **Advantage:** Compensates for weaknesses of each approach
- **ML weakness:** Cannot explain "why"; LLM weakness: slow, costly, inconsistent

---

## ❓ Common Viva Questions & Answers

### Q1: What is the purpose of this project?
> To automatically classify emails into 5 intent categories using a hybrid AI system that combines machine learning with LLM-based analysis, providing accurate predictions with explanations.

### Q2: Why did you choose Logistic Regression over other algorithms?
> Logistic Regression is fast, interpretable, and provides probability scores via `predict_proba()`. It's an excellent baseline for text classification and works well with TF-IDF features. For a production system, we could upgrade to SVM or deep learning models.

### Q3: What is TF-IDF and why is it used?
> TF-IDF stands for Term Frequency - Inverse Document Frequency. It converts text into numerical vectors by measuring word importance. Words that appear frequently in one document but rarely across all documents get higher scores. It's used because our ML model needs numerical input, not raw text.

### Q4: How does the hybrid prediction work?
> The ML model predicts first (fast, primary). Then the OpenRouter LLM analyzes the same email (slower, provides reasoning). If they agree, we're confident. If the ML confidence is below 50%, we use the LLM prediction as a fallback. This gives us the best of both worlds.

### Q5: What happens if the OpenRouter API is down?
> The system gracefully falls back to ML-only mode. The API failure is caught, an error message is displayed, and the ML prediction is used as the final result. The user is informed that AI analysis is unavailable.

### Q6: How do you handle edge cases?
> - Empty inputs: Validated at both UI and API level with clear error messages
> - Very long emails: Truncated to 5000 characters before sending to the LLM
> - API timeouts: 15-second timeout with graceful fallback
> - Special characters: Cleaned by the preprocessing pipeline
> - Invalid LLM responses: JSON parsing with fallback to None values

### Q7: What is the admin correction loop?
> It allows administrators to correct wrong predictions. The corrected data is stored in CSV files with the original email, what ML predicted, what LLM predicted, and the correct label. This data can be used to retrain the model in the future, implementing a feedback learning loop.

### Q8: How is the model evaluated?
> Using standard classification metrics: Accuracy, Precision, Recall, and F1-Score (weighted average for multiclass). We also generate a confusion matrix heatmap and per-class classification report. The evaluation uses an 80/20 train-test split with stratified sampling.

### Q9: What are the limitations of this system?
> - Small synthetic dataset (150 samples) — real-world would need thousands
> - Limited to 5 fixed categories — not easily extensible
> - LLM analysis depends on internet and API availability
> - No active learning — corrections aren't automatically used for retraining yet

### Q10: How would you improve this system?
> - Use a larger, real-world email dataset
> - Implement active learning with corrected data
> - Add deep learning models (BERT) for better accuracy
> - Deploy to cloud for production use
> - Add multilingual support
> - Implement model versioning and A/B testing
