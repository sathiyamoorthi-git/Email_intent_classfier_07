# 📧 Email Intent Classifier — Project Context

## 🔹 Project Overview
**Project Code:** PRJ-078  
**Project Name:** Email Intent Classifier  
**Category:** Text Classification Systems  
**Domain:** Operations  
**Focus Area:** Artificial Intelligence / Machine Learning  

---

## 🎯 Project Description
The Email Intent Classifier is an AI/ML-based system designed to automatically classify incoming email text into predefined categories based on user intent. It uses a **Hybrid AI** approach combining traditional machine learning with LLM-based analysis.

### Target Intent Categories
| Intent | Description | Example |
|--------|------------|---------|
| Enquiry | Questions about products/services | "What are the features of the premium plan?" |
| Complaint | Expressing dissatisfaction | "The app keeps crashing on startup." |
| Request | Asking for a specific action | "Please cancel my subscription." |
| Payment | Billing and transaction related | "Has my recent payment been processed?" |
| Follow-up | Following up on previous comms | "Any updates on the ticket I submitted?" |

---

## 🧠 Problem Statement
Organizations receive large volumes of emails daily. Manually reading and categorizing them is:
- Time-consuming
- Error-prone
- Not scalable

This project solves the problem by:
- Automatically classifying emails using ML + LLM
- Providing confidence scores and reasoning
- Enabling admin corrections for continuous improvement
- Supporting structured reporting and exports

---

## 🏗️ Architecture Decisions

### Why Hybrid AI?
| Aspect | ML Model | LLM (OpenRouter) |
|--------|---------|------------------|
| Speed | ⚡ Very fast (<100ms) | 🐢 Slower (1-5s) |
| Consistency | ✅ Deterministic | ⚠️ May vary |
| Offline | ✅ Yes | ❌ No |
| Reasoning | ❌ No | ✅ Yes |
| Nuance | ⚠️ Limited | ✅ Strong |
| Cost | Free | API costs |

**The hybrid approach** uses ML as the primary classifier (fast, free, consistent) and LLM as a secondary analyzer (reasoning, fallback for low-confidence predictions).

### Why TF-IDF + Logistic Regression?
- Simple, interpretable, and fast
- Provides probability scores via `predict_proba()`
- Works well for short-text classification
- Easy to deploy and maintain
- Excellent baseline for comparison

### Why OpenRouter?
- Access to multiple LLM providers through one API
- Free tier available (Llama models)
- Easy integration via REST API
- No vendor lock-in

---

## 📊 System Workflow

```
1. User inputs email text
2. Text is preprocessed (lowercase, remove punctuation, stopwords)
3. ML Model: TF-IDF vectorization → Logistic Regression prediction
4. LLM Engine: OpenRouter API analysis (intent + confidence + reasoning)
5. Hybrid Engine: Compare results, apply fallback logic
6. System returns: prediction + confidence + reasoning
7. Admin can correct wrong predictions
8. Corrected data stored for future retraining
```

---

## 📅 Implementation Timeline

### Week 1 — Foundation ✅
- Dataset preparation (150 labeled emails, 30 per class)
- Text preprocessing pipeline
- TF-IDF + Logistic Regression baseline model
- FastAPI backend with `/predict` endpoint
- Basic Streamlit UI
- Initial test suite

### Week 2 — Core Features ✅
- OpenRouter API integration
- Hybrid ML + LLM prediction system
- Confidence score visualization
- Advanced Streamlit dashboard (5 pages)
- Evaluation visualizations (heatmaps, charts)
- Edge-case and error handling
- Comprehensive testing (69 tests)

### Week 3 — Finalization ✅
- Admin correction loop
- Export/report generation (CSV, JSON)
- Enhanced FastAPI endpoints
- Final dashboard polish
- Complete documentation
- Demo and viva preparation
- Final system testing

---

## 🧪 Evaluation Criteria
**Total Marks: 45**

| Component | Marks |
|-----------|-------|
| Week 1 Implementation | 10 |
| Week 1 Testing | 5 |
| Week 2 Implementation | 10 |
| Week 2 Testing | 5 |
| Week 3 Implementation | 10 |
| Week 3 Testing | 5 |

---

## 🌍 Real-World Applications
- Customer support email automation
- Helpdesk ticket classification
- Email routing and priority systems
- CRM workflow automation
- Operations email triage

---

## 📚 References
- FastAPI Documentation: https://fastapi.tiangolo.com/tutorial/
- Scikit-learn Guide: https://scikit-learn.org/stable/getting_started.html
- Pandas Documentation: https://pandas.pydata.org/docs/user_guide/index.html
- Streamlit Docs: https://docs.streamlit.io/get-started
- OpenRouter API: https://openrouter.ai/docs

---

## 🧩 Future Enhancements
- Deep Learning models (LSTM, BERT)
- Multilingual support
- Cloud deployment (Render / AWS / Azure)
- Real email system integration
- Active learning with corrected data
- Model versioning and A/B testing
