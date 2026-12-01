"""Train the NLP + Logistic Regression airline sentiment classifier."""

import json
import re
import sys
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
import seaborn as sns
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Tweets.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"
LABELS = ["negative", "neutral", "positive"]


def ensure_nltk_resources():
    """Keep a stable hook for the app; wordpunct_tokenize needs no downloads."""
    return None


def get_stop_words():
    """Return English stopwords while keeping important negation words."""
    words = set(ENGLISH_STOP_WORDS)
    words.difference_update({"not", "no", "nor", "never"})
    return words


def clean_and_tokenize(text, stop_words=None):
    """Lowercase, clean, tokenize, and filter one customer feedback message."""
    if not isinstance(text, str):
        return "", []
    stop_words = get_stop_words() if stop_words is None else stop_words
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+|@\w+|\brt\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [word for word in wordpunct_tokenize(text) if len(word) > 1 and word not in stop_words]
    return " ".join(tokens), tokens


def load_dataset():
    """Load the genuine labelled Twitter US Airline Sentiment dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "data/Tweets.csv is missing. Download it from the source stated in README.md."
        )
    df = pd.read_csv(DATA_PATH)
    required = {"airline_sentiment", "text", "airline"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df[["airline_sentiment", "text", "airline"]].copy()


def save_confusion_matrix(matrix):
    """Save an easy-to-read heatmap of held-out test predictions."""
    plt.figure(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.title("Confusion Matrix - Airline Sentiment")
    plt.xlabel("Predicted sentiment")
    plt.ylabel("Actual sentiment")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=150)
    plt.close()


def main():
    try:
        print("Step 1: Preparing NLTK resources...")
        ensure_nltk_resources()
        stop_words = get_stop_words()

        print("Step 2: Loading and exploring the dataset...")
        df = load_dataset()
        total_rows = len(df)
        print(f"Total records: {total_rows}")
        print("Missing values:\n", df.isnull().sum())
        duplicate_count = int(df.duplicated().sum())
        print(f"Exact duplicate records: {duplicate_count}")
        df = df.dropna(subset=["airline_sentiment", "text"]).drop_duplicates()
        df["airline_sentiment"] = df["airline_sentiment"].str.lower().str.strip()
        df = df[df["airline_sentiment"].isin(LABELS)].copy()

        print("Step 3: Cleaning and tokenizing feedback text...")
        df["cleaned_text"] = df["text"].apply(lambda text: clean_and_tokenize(text, stop_words)[0])
        df = df[df["cleaned_text"].str.len() > 0].reset_index(drop=True)
        print(f"Usable records after preprocessing: {len(df)}")

        print("Step 4: Splitting train and test data (80/20)...")
        x_train, x_test, y_train, y_test = train_test_split(
            df["cleaned_text"], df["airline_sentiment"], test_size=0.20,
            random_state=42, stratify=df["airline_sentiment"],
        )

        print("Step 5: Extracting TF-IDF features...")
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        x_train_tfidf = vectorizer.fit_transform(x_train)
        x_test_tfidf = vectorizer.transform(x_test)

        print("Step 6: Training Logistic Regression classifier...")
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(x_train_tfidf, y_train)

        print("Step 7: Evaluating the model...")
        predictions = model.predict(x_test_tfidf)
        accuracy = float(accuracy_score(y_test, predictions))
        precision = float(precision_score(y_test, predictions, average="weighted", zero_division=0))
        recall = float(recall_score(y_test, predictions, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, predictions, average="weighted", zero_division=0))
        matrix = confusion_matrix(y_test, predictions, labels=LABELS)
        print(f"Accuracy: {accuracy:.2%}\nPrecision: {precision:.2%}\nRecall: {recall:.2%}\nF1-score: {f1:.2%}")

        print("Step 8: Saving model artifacts...")
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)
        save_confusion_matrix(matrix)
        metrics = {
            "total_rows": total_rows, "duplicate_records_removed": duplicate_count,
            "usable_rows": int(len(df)), "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)), "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "accuracy": accuracy, "precision_weighted": precision,
            "recall_weighted": recall, "f1_weighted": f1,
            "class_distribution": {k: int(v) for k, v in df["airline_sentiment"].value_counts().items()},
            "classification_report": classification_report(y_test, predictions, labels=LABELS, output_dict=True, zero_division=0),
        }
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("Training completed successfully.")
    except Exception as error:
        print(f"Training failed: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
