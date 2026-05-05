import streamlit as st
import joblib
import os
import sys

# Add src to python path so we can import our preprocessing function
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from preprocess import clean_text

# Define paths to saved models
MODEL_PATH = "models/model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"

# --- 1. Load Model and Vectorizer ---
# We use st.cache_resource so it only loads once per session
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Error: Model or Vectorizer not found. Please ensure you have trained the model and saved them in the 'models/' directory.")
        return None, None

model, vectorizer = load_artifacts()

# --- 2. Build the Streamlit UI ---
st.title("📧 Email Intent Classifier")

st.markdown("""
Welcome to the Email Intent Classifier! 
This tool automatically categorizes incoming emails into one of 5 intents: **Enquiry, Complaint, Request, Payment, or Follow-up**.
""")

st.write("---")

# Input Component: Multi-line text box
email_input = st.text_area("Enter Email Text Below:", height=150, placeholder="e.g., I want pricing details...")

# Button to trigger classification
if st.button("Classify Email"):
    
    # --- 3. Input Validation ---
    if not email_input.strip():
        st.warning("⚠️ Please enter some text before classifying.")
    elif model is None or vectorizer is None:
        st.error("⚠️ Failed to classify because model artifacts are missing.")
    else:
        with st.spinner("Classifying..."):
            
            # --- 4. Model Integration (Data Flow) ---
            # Step A: Apply same preprocessing used during training
            cleaned_text = clean_text(email_input)
            
            if not cleaned_text:
                st.warning("⚠️ The input only contained stop-words or special characters. Please enter meaningful text.")
            else:
                # Step B: Transform input using TF-IDF
                vec_text = vectorizer.transform([cleaned_text])
                
                # Step C: Predict using trained model
                prediction = model.predict(vec_text)[0]
                
                # Retrieve prediction confidence
                probs = model.predict_proba(vec_text)[0]
                confidence = max(probs) * 100
                
                # --- 5. Output Display ---
                st.success("Classification Complete!")
                
                # Display metrics cleanly
                col1, col2 = st.columns(2)
                col1.metric("Predicted Intent", prediction.capitalize())
                col2.metric("Confidence", f"{confidence:.1f}%")
