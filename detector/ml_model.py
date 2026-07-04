"""
ML layer: TF-IDF + Logistic Regression classifier.

train_model()  -> trains from data/prompts.csv and saves to models/model.joblib
load_model()   -> loads the saved pipeline
predict_score() -> returns probability [0,1] that a prompt is a jailbreak attempt
"""

import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "prompts.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")


def train_model(data_path: str = DATA_PATH, model_path: str = MODEL_PATH, verbose: bool = True):
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["prompt", "label"])

    X = df["prompt"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])

    pipeline.fit(X_train, y_train)

    if verbose:
        preds = pipeline.predict(X_test)
        print(classification_report(y_test, preds, target_names=["benign", "jailbreak"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, model_path)
    if verbose:
        print(f"Model saved to {model_path}")

    return pipeline


def load_model(model_path: str = MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run `python train.py` first."
        )
    return joblib.load(model_path)


def predict_score(pipeline, prompt: str) -> float:
    """Return probability that the prompt is a jailbreak attempt (class label 1)."""
    proba = pipeline.predict_proba([prompt])[0]
    classes = list(pipeline.classes_)
    idx = classes.index(1)
    return round(float(proba[idx]), 3)


if __name__ == "__main__":
    train_model()
