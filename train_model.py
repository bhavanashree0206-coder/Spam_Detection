"""
train_model.py
--------------
Trains a Spam vs. Not Spam (Ham) classifier from scratch using:
  1. SMS Spam Collection Dataset (UCI Machine Learning Repository or Kaggle)
  2. NLP text preprocessing (from preprocessing.py)
  3. TF-IDF Vectorization (converts text to numerical features)
  4. Multinomial Naive Bayes (probabilistic classification model)

After training and evaluation, this script saves:
  - models/spam_model.pkl        (trained MultinomialNB model)
  - models/tfidf_vectorizer.pkl  (fitted TfidfVectorizer)
  - models/model_metrics.json    (accuracy, precision, recall, F1, etc.)
"""

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from preprocessing import clean_text

# Paths anchored to this file's folder so the script works from any directory
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

UCI_DATA_PATH = DATA_DIR / "SMSSpamCollection"
KAGGLE_DATA_PATH = DATA_DIR / "spam.csv"

MODEL_PATH = MODELS_DIR / "spam_model.pkl"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def load_dataset() -> Tuple[pd.DataFrame, str]:
    """
    Load the SMS Spam Collection dataset.

    Supports:
      - UCI format:    data/SMSSpamCollection (tab-separated, no header)
      - Kaggle format: data/spam.csv          (CSV, Latin-1, columns v1 & v2)
    """
    if UCI_DATA_PATH.exists():
        df = pd.read_csv(
            UCI_DATA_PATH,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8",
        )
        dataset_name = "SMS Spam Collection (UCI Machine Learning Repository)"
        return df, dataset_name

    if KAGGLE_DATA_PATH.exists():
        df = pd.read_csv(KAGGLE_DATA_PATH, encoding="latin-1")
        df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        dataset_name = "SMS Spam Collection (Kaggle spam.csv)"
        return df, dataset_name

    raise FileNotFoundError(
        "Dataset not found! Please place either 'SMSSpamCollection' (UCI) or "
        f"'spam.csv' (Kaggle) inside the '{DATA_DIR}' folder."
    )


def stratified_split(
    texts: pd.Series,
    labels: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split messages into training and testing sets while keeping the same
    Spam-to-Ham ratio in both sets (equivalent to sklearn's train_test_split
    with stratify=y).

    Implemented with NumPy so training also works on Windows systems where
    Application Control blocks optional compiled sklearn.metrics DLLs.
    """
    rng = np.random.default_rng(random_state)
    train_idx = []
    test_idx = []

    for cls in sorted(labels.unique()):
        cls_indices = labels[labels == cls].index.to_numpy().copy()
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_size)))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return (
        texts.loc[train_idx],
        texts.loc[test_idx],
        labels.loc[train_idx],
        labels.loc[test_idx],
    )


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """
    Compute confusion matrix, accuracy, precision, recall, and F1-score.
    Labels: 0 = Not Spam (Ham), 1 = Spam.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))

    total = tn + fp + fn + tp
    accuracy = (tn + tp) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    ham_precision = tn / (tn + fn) if (tn + fn) else 0.0
    ham_recall = tn / (tn + fp) if (tn + fp) else 0.0
    ham_f1 = (
        2 * ham_precision * ham_recall / (ham_precision + ham_recall)
        if (ham_precision + ham_recall)
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "ham_metrics": (ham_precision, ham_recall, ham_f1, tn + fp),
        "spam_metrics": (precision, recall, f1, tp + fn),
    }


def get_top_indicator_features(
    model: MultinomialNB,
    vectorizer: TfidfVectorizer,
    top_n: int = 12,
) -> Tuple[list, list]:
    """
    Find words/phrases that most strongly push the model toward Spam vs. Ham
    using the learned log-probability ratio:
        log P(word | spam) - log P(word | ham)

    This is derived directly from our trained model (no hardcoded keywords).
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    log_prob_diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]

    # Map internal marker tokens to readable labels for display
    label_map = {
        "urltoken": "[URL link]",
        "emailtoken": "[Email address]",
        "moneytoken": "[Currency symbol]",
        "numbertoken": "[Number]",
    }

    def format_term(term: str) -> str:
        return " ".join(label_map.get(part, part) for part in term.split())

    spam_indices = np.argsort(log_prob_diff)[-top_n:][::-1]
    ham_indices = np.argsort(log_prob_diff)[:top_n]

    top_spam = [
        [format_term(feature_names[i]), round(float(log_prob_diff[i]), 3)]
        for i in spam_indices
    ]
    top_ham = [
        [format_term(feature_names[i]), round(float(-log_prob_diff[i]), 3)]
        for i in ham_indices
    ]
    return top_spam, top_ham


def train_and_save_model() -> Dict[str, object]:
    """
    Run the complete ML training pipeline and save model artifacts to disk.
    """
    print("=" * 60)
    print("SMS SPAM DETECTION - MODEL TRAINING PIPELINE")
    print("=" * 60)

    # 1. Load dataset
    df, dataset_name = load_dataset()
    total_raw = len(df)
    print(f"\n[1/6] Loaded dataset: {dataset_name}")
    print(f"      Raw rows: {total_raw}")

    # 2. Clean dataframe (drop missing values and duplicate messages)
    # Removing duplicates before splitting avoids data leakage, which means
    # the test score honestly reflects unseen messages.
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"]) & (df["message"] != "")]

    duplicates_removed = int(df.duplicated(subset=["message"]).sum())
    df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)

    ham_count = int((df["label"] == "ham").sum())
    spam_count = int((df["label"] == "spam").sum())
    print(f"[2/6] Removed {duplicates_removed} duplicate messages.")
    print(f"      Unique messages: {len(df)} (Ham: {ham_count}, Spam: {spam_count})")

    # 3. Apply NLP text preprocessing
    print("[3/6] Preprocessing messages (lowercase, normalize, stopwords)...")
    df["cleaned_message"] = df["message"].apply(clean_text)

    # Convert labels to numbers: 0 = Not Spam (Ham), 1 = Spam
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    # 4. Split data into Training (80%) and Testing (20%) sets
    # Stratified splitting keeps the same Spam/Ham ratio in both sets.
    test_size_ratio = 0.2
    random_state = 42
    X_train, X_test, y_train, y_test = stratified_split(
        df["cleaned_message"],
        df["target"],
        test_size=test_size_ratio,
        random_state=random_state,
    )
    print(
        f"[4/6] Split data: {len(X_train)} training messages, "
        f"{len(X_test)} testing messages."
    )

    # 5. TF-IDF Vectorization (fit ONLY on training data to avoid leakage!)
    max_features = 3000
    ngram_range = (1, 2)  # Single words AND two-word phrases (e.g., "call now")
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    vocab_size = len(vectorizer.vocabulary_)
    print(
        f"[5/6] Built TF-IDF features: {vocab_size} terms "
        f"(unigrams + bigrams)."
    )

    # 6. Train Multinomial Naive Bayes Classifier
    alpha = 0.2
    model = MultinomialNB(alpha=alpha)
    model.fit(X_train_tfidf, y_train)
    print(f"[6/6] Trained Multinomial Naive Bayes model (alpha={alpha}).")

    # Evaluate on the held-out test set
    y_pred = model.predict(X_test_tfidf)
    eval_stats = evaluate_predictions(y_test.to_numpy(), y_pred)
    accuracy = eval_stats["accuracy"]
    precision = eval_stats["precision"]
    recall = eval_stats["recall"]
    f1 = eval_stats["f1_score"]
    cm = eval_stats["confusion_matrix"]
    hp, hr, hf, hs = eval_stats["ham_metrics"]
    sp, sr, sf, ss = eval_stats["spam_metrics"]

    top_spam_features, top_ham_features = get_top_indicator_features(
        model, vectorizer, top_n=12
    )

    print("\n" + "-" * 60)
    print("MODEL EVALUATION RESULTS (on unseen test messages)")
    print("-" * 60)
    print(f"Accuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%  (when it says Spam, how often it's right)")
    print(f"Recall    : {recall * 100:.2f}%  (how many real Spam messages it catches)")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(f"  True Ham correctly predicted   : {cm[0][0]}")
    print(f"  Ham wrongly flagged as Spam    : {cm[0][1]}")
    print(f"  Spam missed (labeled as Ham)   : {cm[1][0]}")
    print(f"  Spam correctly caught          : {cm[1][1]}")
    print("\nDetailed Classification Summary:")
    print(f"  {'Class':<8}{'Precision':>11}{'Recall':>10}{'F1-Score':>11}{'Support':>10}")
    print(f"  {'Ham':<8}{hp:>11.2f}{hr:>10.2f}{hf:>11.2f}{hs:>10d}")
    print(f"  {'Spam':<8}{sp:>11.2f}{sr:>10.2f}{sf:>11.2f}{ss:>10d}\n")

    # Save trained artifacts
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
        "dataset": {
            "name": dataset_name,
            "total_raw": total_raw,
            "duplicates_removed": duplicates_removed,
            "total_unique": len(df),
            "ham_count": ham_count,
            "spam_count": spam_count,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "vocabulary_size": int(vocab_size),
        },
        "model_info": {
            "algorithm": "Multinomial Naive Bayes",
            "vectorizer": "TF-IDF Vectorizer",
            "ngram_range": list(ngram_range),
            "max_features": max_features,
            "alpha": alpha,
            "test_size_ratio": test_size_ratio,
            "random_state": random_state,
        },
        "top_spam_features": top_spam_features,
        "top_ham_features": top_ham_features,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model      -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved metrics    -> {METRICS_PATH}")
    print("=" * 60)
    print("Training complete! You can now run: streamlit run app.py")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    train_and_save_model()
