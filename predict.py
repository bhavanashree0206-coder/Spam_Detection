"""
predict.py
----------
Helper module to load the saved TF-IDF vectorizer, trained Multinomial Naive
Bayes model, and evaluation metrics, then classify individual SMS messages.

You can also run this file directly in the terminal to test sample messages:
    python predict.py
"""

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib

from preprocessing import clean_text_with_steps

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def artifacts_exist() -> bool:
    """Check whether all trained model files are present on disk."""
    return (
        MODEL_PATH.exists()
        and VECTORIZER_PATH.exists()
        and METRICS_PATH.exists()
    )


def load_artifacts() -> Tuple[object, object, Dict[str, object]]:
    """
    Load the trained model, TF-IDF vectorizer, and saved metrics JSON.
    """
    if not artifacts_exist():
        raise FileNotFoundError(
            "Trained model files were not found in 'models/'. "
            "Please run 'python train_model.py' first."
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return model, vectorizer, metrics


def predict_message(
    message: str,
    model: object,
    vectorizer: object,
) -> Dict[str, object]:
    """
    Classify a single text message as Spam or Not Spam (Ham).

    Returns a dictionary containing the prediction label, probabilities,
    confidence percentage, and NLP preprocessing steps.
    """
    steps = clean_text_with_steps(message)
    cleaned = str(steps["cleaned"])

    # Convert the cleaned message into TF-IDF numerical features
    features = vectorizer.transform([cleaned])

    # Predict class (0 = Ham, 1 = Spam) and probabilities for each class
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    ham_prob = float(probabilities[0]) * 100
    spam_prob = float(probabilities[1]) * 100
    is_spam = prediction == 1

    return {
        "is_spam": is_spam,
        "label": "spam" if is_spam else "ham",
        "display_label": "Spam" if is_spam else "Not Spam (Ham)",
        "ham_probability": round(ham_prob, 2),
        "spam_probability": round(spam_prob, 2),
        "confidence": round(spam_prob if is_spam else ham_prob, 2),
        "preprocessing_steps": steps,
    }


if __name__ == "__main__":
    model, vectorizer, metrics = load_artifacts()
    print(f"Loaded model (Test Accuracy: {metrics['accuracy'] * 100:.2f}%)\n")

    sample_messages = [
        "WINNER!! You have been selected for a £1000 cash prize. Call 09061701461 now to claim!",
        "Hey, are we still meeting for coffee at 5 pm today?",
        "URGENT! Your mobile account has been suspended. Click http://example.com to verify now.",
        "Thanks for sending the notes! I'll review them before tomorrow's class.",
    ]

    for msg in sample_messages:
        result = predict_message(msg, model, vectorizer)
        print(f"Message    : {msg}")
        print(
            f"Prediction : {result['display_label']} "
            f"(Confidence: {result['confidence']:.2f}%)"
        )
        print("-" * 60)
