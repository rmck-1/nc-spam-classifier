import logging
import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

logging.basicConfig(
    filename="app.log",
    encoding="utf-8",
    filemode="a",
    format="{asctime} - {levelname} - {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M",
    level=logging.INFO,)

DATA_SOURCE = "data/sms_spam_collection.csv"
MODEL_OUTPUT_PATH = "spam_classifier.pkl"

def load_data(source: str) -> pd.DataFrame:
    logging.info(F"Loading cleaned dataset from {source}")
    df = pd.read_csv(source).dropna(subset=["label", "message"])
    return df

def main():
    df = load_data(DATA_SOURCE)
    X = df["message"]
    y = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", MultinomialNB(alpha=0.1))
        ])
    model.fit(X_train, y_train)
    logging.info("Model training complete.")

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    logging.info(
        f"Validation Metrics - Accuracy: {acc:.4f}, Precision: {prec:.4f}, "
        f"Recall: {rec:.4f}, F1 Score: {f1:.4f}"
        )

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["ham", "spam"])
    logging.info(f"Confusion Matrix:\n{cm}")
    logging.info(f"Classification Report:\n{report}")

    with open(MODEL_OUTPUT_PATH, "wb") as f:
        pickle.dump(model, f)
        logging.info(f"Trained model saved to {MODEL_OUTPUT_PATH}")

if __name__ == "__main__":
    main()