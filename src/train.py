import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from preprocess import clean_text
from evaluate import evaluate_model

# Ensure models directory exists
os.makedirs("models", exist_ok=True)

def train_model():
    # 1. Load Data
    data_path = "data/emails.csv"
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please run dataset.py first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows from dataset.")
    
    # 2. Preprocess Text
    print("Preprocessing text data...")
    df['clean_text'] = df['email_text'].apply(clean_text)
    
    # 3. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], 
        df['label'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['label']
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # 4. Feature Extraction (TF-IDF)
    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(max_features=1000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # 5. Model Training
    # We use Logistic Regression as it's a solid, fast baseline for text classification
    print("Training Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_vec, y_train)
    
    # 6. Predictions & Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    
    labels = list(df['label'].unique())
    evaluate_model(y_test, y_pred, labels=labels)
    
    # 7. Model Saving
    model_path = "models/model.pkl"
    vec_path = "models/vectorizer.pkl"
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"\nModel saved to {model_path}")
    print(f"Vectorizer saved to {vec_path}")

if __name__ == "__main__":
    train_model()
