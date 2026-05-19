"""
📧 Email Intent Classifier — Advanced Dashboard
==================================================
A comprehensive Streamlit dashboard featuring:
- Hybrid AI email classification (ML + LLM)
- Confidence score visualization
- Model evaluation metrics & charts
- Admin correction loop
- Export/report generation

Pages:
1. 🏠 Classify Email — Main prediction interface
2. 📊 Model Evaluation — Metrics, confusion matrix, charts
3. 🔧 Admin Corrections — Review and correct predictions
4. 📤 Export Reports — Download data in CSV/JSON
5. ℹ️ About — Project information and architecture
"""

import streamlit as st
import joblib
import os
import sys
import pandas as pd

# Add src to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

from preprocess import clean_text
from hybrid_predictor import predict_hybrid, predict_ml
from correction_store import (
    save_prediction, save_correction,
    get_prediction_history, get_corrections, get_correction_stats
)
from export_utils import (
    export_dataframe_csv, export_dataframe_json, export_evaluation_json,
    generate_summary_report
)
from evaluate import evaluate_model_full

# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="📧 Email Intent Classifier",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS for Professional Styling
# ============================================================

st.markdown("""
<style>
    /* ---- Global ---- */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* ---- Metric Cards ---- */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
        margin-bottom: 10px;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .metric-card h3 {
        margin: 0;
        font-size: 14px;
        opacity: 0.85;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card h1 {
        margin: 8px 0 0 0;
        font-size: 28px;
    }

    /* ---- Status Badges ---- */
    .badge-agree {
        background-color: #2ecc71;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }
    .badge-disagree {
        background-color: #e74c3c;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }
    .badge-fallback {
        background-color: #f39c12;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }
    .badge-unavailable {
        background-color: #95a5a6;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
    }

    /* ---- Result Cards ---- */
    .result-card {
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 12px;
        background-color: #fafafa;
    }
    .result-card-ml {
        border-left: 5px solid #3498db;
    }
    .result-card-llm {
        border-left: 5px solid #9b59b6;
    }
    .result-card-final {
        border-left: 5px solid #2ecc71;
        background-color: #f0fdf4;
    }

    /* ---- Section Headers ---- */
    .section-header {
        font-size: 18px;
        font-weight: 700;
        color: #2c3e50;
        margin-bottom: 8px;
        padding-bottom: 5px;
        border-bottom: 2px solid #667eea;
    }

    /* ---- Sidebar ---- */
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }

    /* ---- Footer ---- */
    .footer {
        text-align: center;
        color: #95a5a6;
        font-size: 12px;
        padding: 20px 0;
        margin-top: 40px;
        border-top: 1px solid #ecf0f1;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# Load Model Artifacts (cached)
# ============================================================

MODEL_PATH = "models/model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"
DATA_PATH = "data/emails.csv"

VALID_INTENTS = ["enquiry", "complaint", "request", "payment", "follow-up"]


@st.cache_resource
def load_artifacts():
    """Load trained model and vectorizer (cached per session)."""
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    except FileNotFoundError:
        return None, None


model, vectorizer = load_artifacts()

# ============================================================
# Sidebar Navigation
# ============================================================

st.sidebar.markdown("## 📧 Email Intent Classifier")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Classify Email", "📊 Model Evaluation", "🔧 Admin Corrections",
     "📤 Export Reports", "ℹ️ About"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** PRJ-078")
st.sidebar.markdown("**Version:** 2.0")
st.sidebar.markdown("**Engine:** Hybrid AI")

# Check model availability
if model is None or vectorizer is None:
    st.sidebar.error("⚠️ Model not loaded!")
    st.sidebar.caption("Run: `python src/train.py`")


# ############################################################
# PAGE 1: CLASSIFY EMAIL
# ############################################################

if page == "🏠 Classify Email":
    st.title("📧 Email Intent Classifier")
    st.markdown("Classify emails using a **hybrid AI system** — combining traditional ML with LLM-powered analysis.")
    st.markdown("---")

    # ---- Input Section ----
    email_input = st.text_area(
        "📝 Enter Email Text",
        height=150,
        placeholder="e.g., I have been waiting for 3 days for a response. Please update me on my ticket status.",
        help="Paste or type the email content you want to classify."
    )

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    classify_hybrid = col_btn1.button("🚀 Classify (Hybrid AI)", type="primary", use_container_width=True)
    classify_ml_only = col_btn2.button("⚡ ML Only", use_container_width=True)

    # ---- Classification Logic ----
    if classify_hybrid or classify_ml_only:

        # Validation
        if not email_input or not email_input.strip():
            st.warning("⚠️ Please enter some email text before classifying.")
        elif model is None or vectorizer is None:
            st.error("❌ Model artifacts not found. Please train the model first: `python src/train.py`")
        else:
            with st.spinner("🔄 Analyzing email..." if classify_hybrid else "⚡ Running ML prediction..."):

                if classify_hybrid:
                    result = predict_hybrid(email_input, model, vectorizer)
                else:
                    ml_result = predict_ml(email_input, model, vectorizer)
                    result = {
                        "ml_prediction": ml_result["ml_prediction"],
                        "ml_confidence": ml_result["ml_confidence"],
                        "ml_all_probabilities": ml_result["ml_all_probabilities"],
                        "llm_prediction": None,
                        "llm_confidence": None,
                        "llm_reasoning": None,
                        "llm_available": False,
                        "llm_error": "ML-only mode selected.",
                        "final_prediction": ml_result["ml_prediction"],
                        "final_confidence": ml_result["ml_confidence"],
                        "agreement": None,
                        "used_fallback": False
                    }

            # ---- Display Results ----
            st.markdown("---")

            # Final Prediction — Prominent Display
            st.markdown('<p class="section-header">🎯 Final Prediction</p>', unsafe_allow_html=True)
            fc1, fc2, fc3 = st.columns(3)

            fc1.markdown(f"""
            <div class="metric-card">
                <h3>Predicted Intent</h3>
                <h1>{result['final_prediction'].upper()}</h1>
            </div>
            """, unsafe_allow_html=True)

            fc2.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);">
                <h3>Confidence</h3>
                <h1>{result['final_confidence']:.1%}</h1>
            </div>
            """, unsafe_allow_html=True)

            # Status badge
            if result["used_fallback"]:
                badge = '<span class="badge-fallback">🔄 LLM Fallback Used</span>'
            elif result["agreement"] is True:
                badge = '<span class="badge-agree">✅ ML & AI Agree</span>'
            elif result["agreement"] is False:
                badge = '<span class="badge-disagree">⚠️ ML & AI Disagree</span>'
            else:
                badge = '<span class="badge-unavailable">⚡ ML Only</span>'

            fc3.markdown(f"""
            <div class="metric-card" style="background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);">
                <h3>Status</h3>
                <h1 style="font-size:16px; margin-top:14px;">{badge}</h1>
            </div>
            """, unsafe_allow_html=True)

            # ---- Detailed Results ----
            col_ml, col_llm = st.columns(2)

            # ML Results Card
            with col_ml:
                st.markdown('<p class="section-header">🤖 ML Model</p>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="result-card result-card-ml">
                    <strong>Prediction:</strong> {result['ml_prediction'].capitalize()}<br>
                    <strong>Confidence:</strong> {result['ml_confidence']:.1%}
                </div>
                """, unsafe_allow_html=True)

                # Per-class probability bar chart
                if result["ml_all_probabilities"]:
                    prob_df = pd.DataFrame({
                        "Intent": list(result["ml_all_probabilities"].keys()),
                        "Probability": [v * 100 for v in result["ml_all_probabilities"].values()]
                    })
                    st.bar_chart(prob_df.set_index("Intent"), height=250, color="#3498db")

            # LLM Results Card
            with col_llm:
                st.markdown('<p class="section-header">🧠 AI Analysis (OpenRouter)</p>', unsafe_allow_html=True)

                if result["llm_available"] and result["llm_prediction"]:
                    st.markdown(f"""
                    <div class="result-card result-card-llm">
                        <strong>Prediction:</strong> {result['llm_prediction'].capitalize()}<br>
                        <strong>Confidence:</strong> {result['llm_confidence']:.1%}
                    </div>
                    """, unsafe_allow_html=True)

                    with st.expander("💡 AI Reasoning", expanded=True):
                        st.info(result["llm_reasoning"])
                else:
                    error_msg = result.get("llm_error", "API not available")
                    st.markdown(f"""
                    <div class="result-card" style="border-left: 5px solid #95a5a6;">
                        <strong>Status:</strong> Not Available<br>
                        <strong>Reason:</strong> {error_msg}
                    </div>
                    """, unsafe_allow_html=True)

            # ---- Save Prediction to History ----
            pred_id = save_prediction(
                email_text=email_input,
                ml_prediction=result["ml_prediction"],
                ml_confidence=result["ml_confidence"],
                llm_prediction=result.get("llm_prediction"),
                llm_confidence=result.get("llm_confidence", 0.0),
                llm_reasoning=result.get("llm_reasoning"),
                final_prediction=result["final_prediction"],
                final_confidence=result["final_confidence"],
                agreement=result.get("agreement"),
                used_fallback=result.get("used_fallback", False)
            )

            # Store in session for potential correction
            st.session_state["last_prediction"] = {
                "pred_id": pred_id,
                "email_text": email_input,
                "result": result
            }

            # ---- Quick Correction ----
            st.markdown("---")
            with st.expander("🔧 Was this prediction wrong? Submit a correction"):
                corrected = st.selectbox(
                    "Select the correct intent:",
                    VALID_INTENTS,
                    key="quick_correction"
                )
                if st.button("Submit Correction", key="submit_quick_correction"):
                    save_correction(
                        prediction_id=pred_id,
                        email_text=email_input,
                        ml_prediction=result["ml_prediction"],
                        llm_prediction=result.get("llm_prediction", "N/A"),
                        corrected_label=corrected
                    )
                    st.success(f"✅ Correction saved! Corrected to: **{corrected}**")


# ############################################################
# PAGE 2: MODEL EVALUATION
# ############################################################

elif page == "📊 Model Evaluation":
    st.title("📊 Model Evaluation")
    st.markdown("View model performance metrics, confusion matrix, and per-class analysis.")
    st.markdown("---")

    if model is None or vectorizer is None:
        st.error("❌ Model not loaded. Please train the model first.")
    else:
        with st.spinner("🔄 Evaluating model on test data..."):
            eval_result = evaluate_model_full(model, vectorizer, DATA_PATH)

        if "error" in eval_result:
            st.error(f"❌ {eval_result['error']}")
        else:
            # ---- Metric Cards ----
            st.markdown('<p class="section-header">📈 Performance Metrics</p>', unsafe_allow_html=True)
            metrics = eval_result["metrics"]

            m1, m2, m3, m4 = st.columns(4)
            metric_items = [
                (m1, "Accuracy", metrics["Accuracy"], "#667eea"),
                (m2, "Precision", metrics["Precision"], "#11998e"),
                (m3, "Recall", metrics["Recall"], "#e74c3c"),
                (m4, "F1-Score", metrics["F1-Score"], "#f39c12"),
            ]

            for col, name, value, color in metric_items:
                col.markdown(f"""
                <div class="metric-card" style="background: linear-gradient(135deg, {color} 0%, {color}99 100%);">
                    <h3>{name}</h3>
                    <h1>{value:.1%}</h1>
                </div>
                """, unsafe_allow_html=True)

            st.caption(f"Evaluated on {eval_result['test_size']} test samples")
            st.markdown("")

            # ---- Charts ----
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                st.markdown('<p class="section-header">📊 Metrics Bar Chart</p>', unsafe_allow_html=True)
                st.pyplot(eval_result["metrics_fig"])

            with chart_col2:
                st.markdown('<p class="section-header">🔲 Confusion Matrix</p>', unsafe_allow_html=True)
                st.pyplot(eval_result["confusion_matrix_fig"])

            # ---- Per-class Report ----
            st.markdown("---")
            st.markdown('<p class="section-header">📋 Per-Class Classification Report</p>', unsafe_allow_html=True)
            st.dataframe(eval_result["classification_report"], use_container_width=True)


# ############################################################
# PAGE 3: ADMIN CORRECTIONS
# ############################################################

elif page == "🔧 Admin Corrections":
    st.title("🔧 Admin Correction Loop")
    st.markdown("Review past predictions and submit corrections for wrong classifications. Corrected data can be used for future model retraining.")
    st.markdown("---")

    # ---- Correction Stats ----
    stats = get_correction_stats()
    s1, s2, s3 = st.columns(3)
    s1.metric("Total Corrections", stats["total_corrections"])
    s2.metric("Most Corrected From", stats["most_corrected_from"])
    s3.metric("Most Corrected To", stats["most_corrected_to"])

    st.markdown("---")

    # ---- Prediction History ----
    st.markdown('<p class="section-header">📜 Prediction History</p>', unsafe_allow_html=True)
    history = get_prediction_history()

    if history.empty:
        st.info("No predictions yet. Go to **Classify Email** to make some predictions first.")
    else:
        # Show most recent first
        display_df = history.sort_index(ascending=False).head(50)
        st.dataframe(
            display_df[["id", "timestamp", "email_text", "ml_prediction", "llm_prediction",
                         "final_prediction", "final_confidence"]],
            use_container_width=True,
            height=300
        )

        # ---- Submit Correction ----
        st.markdown("---")
        st.markdown('<p class="section-header">✏️ Submit a Correction</p>', unsafe_allow_html=True)

        correction_col1, correction_col2 = st.columns(2)

        with correction_col1:
            pred_id = st.selectbox(
                "Select Prediction ID to Correct:",
                options=history["id"].tolist()[:50],
                help="Select the prediction you want to correct"
            )

        with correction_col2:
            correct_label = st.selectbox(
                "Correct Intent Label:",
                options=VALID_INTENTS
            )

        # Show selected prediction details
        if pred_id:
            selected = history[history["id"] == pred_id].iloc[0]
            st.markdown(f"""
            **Email:** {str(selected.get('email_text', 'N/A'))[:200]}...
            | **ML Predicted:** {selected.get('ml_prediction', 'N/A')}
            | **LLM Predicted:** {selected.get('llm_prediction', 'N/A')}
            | **Final:** {selected.get('final_prediction', 'N/A')}
            """)

        if st.button("✅ Submit Correction", type="primary"):
            if pred_id:
                selected = history[history["id"] == pred_id].iloc[0]
                save_correction(
                    prediction_id=pred_id,
                    email_text=str(selected.get("email_text", "")),
                    ml_prediction=str(selected.get("ml_prediction", "")),
                    llm_prediction=str(selected.get("llm_prediction", "")),
                    corrected_label=correct_label
                )
                st.success(f"✅ Correction saved! Prediction **{pred_id}** corrected to **{correct_label}**")
                st.rerun()

    # ---- Show Corrections Log ----
    st.markdown("---")
    st.markdown('<p class="section-header">📝 Corrections Log</p>', unsafe_allow_html=True)
    corrections = get_corrections()

    if corrections.empty:
        st.info("No corrections submitted yet.")
    else:
        st.dataframe(corrections, use_container_width=True, height=250)


# ############################################################
# PAGE 4: EXPORT REPORTS
# ############################################################

elif page == "📤 Export Reports":
    st.title("📤 Export & Reports")
    st.markdown("Download prediction logs, corrections, and evaluation metrics.")
    st.markdown("---")

    # ---- Summary Report ----
    history = get_prediction_history()
    corrections = get_corrections()

    if model is not None and vectorizer is not None:
        eval_result = evaluate_model_full(model, vectorizer, DATA_PATH)
        metrics = eval_result.get("metrics", {}) if "error" not in eval_result else {}
    else:
        metrics = {}

    report = generate_summary_report(history, corrections, metrics)

    st.markdown('<p class="section-header">📊 Summary Report</p>', unsafe_allow_html=True)
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Total Predictions", report["total_predictions"])
    r2.metric("Total Corrections", report["total_corrections"])
    r3.metric("Correction Rate", f"{report['correction_rate']}%")
    r4.metric("Most Common Prediction", report["most_common_prediction"])

    st.markdown("---")

    # ---- Download Buttons ----
    st.markdown('<p class="section-header">📥 Download Data</p>', unsafe_allow_html=True)

    dl1, dl2, dl3, dl4 = st.columns(4)

    with dl1:
        st.markdown("**Prediction History**")
        if not history.empty:
            st.download_button(
                "⬇️ Download CSV",
                data=export_dataframe_csv(history),
                file_name="prediction_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.caption("No data yet")

    with dl2:
        st.markdown("**Corrections**")
        if not corrections.empty:
            st.download_button(
                "⬇️ Download CSV",
                data=export_dataframe_csv(corrections),
                file_name="corrections.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.caption("No data yet")

    with dl3:
        st.markdown("**Evaluation Metrics**")
        if metrics:
            cm_df = eval_result.get("confusion_matrix")
            st.download_button(
                "⬇️ Download JSON",
                data=export_evaluation_json(metrics, cm_df),
                file_name="evaluation_metrics.json",
                mime="application/json",
                use_container_width=True
            )
        else:
            st.caption("No model loaded")

    with dl4:
        st.markdown("**Predictions (JSON)**")
        if not history.empty:
            st.download_button(
                "⬇️ Download JSON",
                data=export_dataframe_json(history),
                file_name="prediction_history.json",
                mime="application/json",
                use_container_width=True
            )
        else:
            st.caption("No data yet")


# ############################################################
# PAGE 5: ABOUT
# ############################################################

elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("---")

    st.markdown("""
    ## 📧 Email Intent Classifier

    **Project Code:** PRJ-078
    **Category:** Text Classification Systems
    **Domain:** Operations
    **Focus:** AI/ML

    ### 🎯 What It Does
    This system automatically classifies incoming emails into 5 intent categories:
    - **Enquiry** — Questions about products/services
    - **Complaint** — Expressing dissatisfaction or reporting issues
    - **Request** — Asking for a specific action
    - **Payment** — Related to billing and transactions
    - **Follow-up** — Following up on previous communication

    ### 🏗️ Architecture
    The system uses a **Hybrid AI** approach:
    """)

    st.code("""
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
    """, language=None)

    st.markdown("""
    ### 🛠️ Technology Stack
    | Component | Technology |
    |-----------|-----------|
    | Backend API | FastAPI |
    | ML Model | scikit-learn (TF-IDF + Logistic Regression) |
    | LLM Engine | OpenRouter API |
    | Data Processing | Pandas |
    | Frontend | Streamlit |
    | Environment | python-dotenv |

    ### 🤖 Why Hybrid AI?
    - **ML Model** is fast, consistent, and works offline
    - **LLM** provides reasoning, handles nuance, and understands context
    - **Combined** — the best of both worlds with automatic fallback
    """)


# ============================================================
# Footer
# ============================================================

st.markdown("""
<div class="footer">
    📧 Email Intent Classifier v2.0 | PRJ-078 | Hybrid AI System | Built with Streamlit
</div>
""", unsafe_allow_html=True)
