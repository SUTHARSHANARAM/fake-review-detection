from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from ml.preprocessing.balance_dataset import balance_dataset
from ml.preprocessing.clean_text import clean_text
from ml.preprocessing.label_encoding import encode_labels


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "ml"
BACKEND_ROOT = PROJECT_ROOT / "backend"
DATASET_PATH = ML_ROOT / "dataset" / "final_dataset.csv"
RESULTS_DIR = ML_ROOT / "results"
MODEL_DIR = BACKEND_ROOT / "model"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _find_column(df: pd.DataFrame, candidates: list[str], kind: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Could not find {kind} column. Expected one of {candidates}, "
        f"but got: {list(df.columns)}",
    )


def load_dataset() -> tuple[pd.Series, pd.Series]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. "
            "Place your merged dataset as 'final_dataset.csv' with text and label columns.",
        )

    df = pd.read_csv(DATASET_PATH)

    text_col = _find_column(
        df,
        ["review_text", "review", "text", "content", "comment"],
        "text",
    )
    label_col = _find_column(
        df,
        ["label", "is_fake", "target", "fake"],
        "label",
    )

    df = df[[text_col, label_col]].dropna()
    df[text_col] = df[text_col].astype(str).map(clean_text)
    df[label_col] = encode_labels(df[label_col])

    # df = balance_dataset(df, label_col, strategy="undersample")  # Temporarily disabled

    X = df[text_col]
    y = df[label_col]
    return X, y


def train() -> None:
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000,
        min_df=2,
        max_df=0.9,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(
        max_iter=200,
        class_weight="balanced",
        n_jobs=-1,
    )
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    y_proba = clf.predict_proba(X_test_vec)[:, 1]

    report = classification_report(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    report_path = RESULTS_DIR / "accuracy_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("Classification report\n\n")
        f.write(report)
        f.write(f"\nROC AUC: {roc_auc:.4f}\n")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Genuine", "Fake"],
        yticklabels=["Genuine", "Fake"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(4, 3))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "ROC_curve.png", dpi=150)
    plt.close()

    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
    joblib.dump(clf, MODEL_DIR / "classifier.pkl")

    print("Training complete.")
    print(f"Report saved to: {report_path}")
    print(f"Model artifacts saved to: {MODEL_DIR}")


if __name__ == "__main__":
    train()
