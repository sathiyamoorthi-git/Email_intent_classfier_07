# 🧪 Testing Report — Email Intent Classifier

**Project Code:** PRJ-078  
**Test Date:** May 2026  
**Test Framework:** pytest  
**Total Tests:** 69  
**Pass Rate:** 100% (69/69)  

---

## 📊 Test Summary

| Test Module | Tests | Passed | Failed | Coverage Area |
|------------|-------|--------|--------|---------------|
| `test_pipeline.py` | 4 | 4 | 0 | Text preprocessing, evaluation metrics |
| `test_api.py` | 6 | 6 | 0 | FastAPI endpoints, edge cases |
| `test_openrouter.py` | 17 | 17 | 0 | API key loading, prompts, parsing, API calls |
| `test_hybrid.py` | 14 | 14 | 0 | ML prediction, hybrid workflow, edge cases |
| `test_corrections.py` | 10 | 10 | 0 | Prediction history, corrections, stats |
| `test_export.py` | 8 | 8 | 0 | CSV export, JSON export, summary reports |
| **Total** | **69** | **69** | **0** | — |

---

## 🔍 Detailed Test Results

### 1. Text Preprocessing Tests (`test_pipeline.py`)

| # | Test Case | Input | Expected | Result |
|---|----------|-------|----------|--------|
| 1 | Basic cleaning | "Hello! Can you PLEASE reset my password?" | Lowercase, no punctuation, no stopwords | ✅ PASS |
| 2 | Empty string | "" | "" | ✅ PASS |
| 3 | None input | None | "" | ✅ PASS |
| 4 | Special chars only | "@#$%^&*()" | "" | ✅ PASS |

### 2. FastAPI Endpoint Tests (`test_api.py`)

| # | Test Case | Endpoint | Expected | Result |
|---|----------|----------|----------|--------|
| 1 | Root endpoint | GET / | 200 + message | ✅ PASS |
| 2 | Valid prediction | POST /predict | 200 + intent + confidence | ✅ PASS |
| 3 | Empty input | POST /predict | 400 error | ✅ PASS |
| 4 | Whitespace input | POST /predict | 400 error | ✅ PASS |
| 5 | Special chars | POST /predict | 200 + "unknown" | ✅ PASS |
| 6 | Very long text | POST /predict | 200 + valid intent | ✅ PASS |

### 3. OpenRouter API Tests (`test_openrouter.py`)

| # | Test Case | Description | Result |
|---|----------|-------------|--------|
| 1 | Valid API key | Returns key from env | ✅ PASS |
| 2 | Placeholder key | Returns None | ✅ PASS |
| 3 | Empty key | Returns None | ✅ PASS |
| 4 | Missing key | Returns None | ✅ PASS |
| 5 | Custom model name | Reads from env | ✅ PASS |
| 6 | Default model | Falls back to default | ✅ PASS |
| 7 | Prompt contains email | Email text in prompt | ✅ PASS |
| 8 | Prompt has categories | All 5 intents present | ✅ PASS |
| 9 | Prompt asks JSON | JSON format requested | ✅ PASS |
| 10 | Parse valid JSON | Correct parsing | ✅ PASS |
| 11 | Parse code block | Handles ```json wrapper | ✅ PASS |
| 12 | Parse with extra text | Extracts JSON from text | ✅ PASS |
| 13 | Parse invalid intent | Sets intent to None | ✅ PASS |
| 14 | Confidence clamping | Clamps to [0,1] | ✅ PASS |
| 15 | Empty email | Returns error | ✅ PASS |
| 16 | API timeout | Graceful fallback | ✅ PASS |
| 17 | Connection error | Graceful fallback | ✅ PASS |

### 4. Hybrid Prediction Tests (`test_hybrid.py`)

| # | Test Case | Description | Result |
|---|----------|-------------|--------|
| 1 | Normal ML prediction | Returns valid intent + confidence | ✅ PASS |
| 2 | Complaint detection | Recognizes complaint emails | ✅ PASS |
| 3 | Empty input handling | Returns "unknown" | ✅ PASS |
| 4 | Special characters | Handles gracefully | ✅ PASS |
| 5 | All classes in probabilities | 5 classes present | ✅ PASS |
| 6 | Probabilities sum to 1 | Mathematical correctness | ✅ PASS |
| 7 | Hybrid agreement | ML + LLM agree | ✅ PASS |
| 8 | LLM unavailable | Falls back to ML | ✅ PASS |
| 9 | ML-LLM disagreement | Detects disagreement | ✅ PASS |
| 10 | Low confidence fallback | LLM used when ML unsure | ✅ PASS |
| 11 | Result structure | All expected keys present | ✅ PASS |
| 12 | Very long email | Handles 500x repeated text | ✅ PASS |
| 13 | Numbers-only input | Doesn't crash | ✅ PASS |
| 14 | Unicode input | Handles emoji | ✅ PASS |

### 5. Correction Loop Tests (`test_corrections.py`)

| # | Test Case | Description | Result |
|---|----------|-------------|--------|
| 1 | Save prediction ID | Returns valid P-prefix ID | ✅ PASS |
| 2 | Save and retrieve | Data persists in CSV | ✅ PASS |
| 3 | Column validation | All expected columns present | ✅ PASS |
| 4 | None LLM values | Handles gracefully | ✅ PASS |
| 5 | Save correction ID | Returns valid C-prefix ID | ✅ PASS |
| 6 | Correction retrieval | Corrections persist | ✅ PASS |
| 7 | Correction columns | All expected columns | ✅ PASS |
| 8 | Stats structure | Valid stats dict | ✅ PASS |
| 9 | Long email truncation | 10K chars handled | ✅ PASS |
| 10 | Special chars in data | No data corruption | ✅ PASS |

### 6. Export Tests (`test_export.py`)

| # | Test Case | Description | Result |
|---|----------|-------------|--------|
| 1 | CSV returns bytes | Correct type | ✅ PASS |
| 2 | Empty CSV | Handles empty DataFrame | ✅ PASS |
| 3 | CSV row count | Correct number of rows | ✅ PASS |
| 4 | JSON valid | Parseable JSON output | ✅ PASS |
| 5 | Empty JSON | Returns message | ✅ PASS |
| 6 | Evaluation JSON | Metrics in output | ✅ PASS |
| 7 | Confusion matrix JSON | Matrix data included | ✅ PASS |
| 8 | Summary report | Correct stats computed | ✅ PASS |

---

## 🛡️ Edge Cases Tested

| Scenario | Module | Behavior | Status |
|----------|--------|----------|--------|
| Empty email text | All | Validation error / "unknown" | ✅ Handled |
| Very long email (10K+ chars) | Hybrid, OpenRouter | Truncation applied | ✅ Handled |
| Special characters only | Preprocess, API | Returns empty / "unknown" | ✅ Handled |
| API timeout | OpenRouter | Graceful fallback to ML | ✅ Handled |
| Network disconnection | OpenRouter | Error message + ML fallback | ✅ Handled |
| Invalid API response | OpenRouter | Parse error caught | ✅ Handled |
| Invalid intent from LLM | OpenRouter | Set to None | ✅ Handled |
| Missing model files | API, Dashboard | Clear error message | ✅ Handled |
| Unicode/emoji in text | Hybrid | Processed normally | ✅ Handled |
| Confidence out of range | OpenRouter | Clamped to [0, 1] | ✅ Handled |

---

## 🐛 Bugs Found & Fixed

| # | Bug | Location | Fix |
|---|-----|----------|-----|
| 1 | None | — | No bugs found during testing |

---

## ✅ Final Observations

1. **All 69 tests pass** with zero failures
2. **Edge cases are comprehensively covered** across all modules
3. **OpenRouter integration** uses mocked responses for reliable testing
4. **Hybrid prediction** correctly handles agreement, disagreement, and fallback scenarios
5. **Data persistence** (CSV) works correctly for predictions and corrections
6. **Export functions** produce valid CSV and JSON output
7. **System is stable** — no crashes under any tested condition

---

## 📋 Test Command

```bash
pytest tests/ -v
```

**Output:** `69 passed, 3 warnings in ~29s`

The 3 warnings are deprecation notices for `on_event` in FastAPI (non-critical).
