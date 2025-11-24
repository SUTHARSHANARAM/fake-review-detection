from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import logging
import numpy as np

from utils.preprocessing import clean_review_text
from utils.feature_extraction import (
    compute_exaggeration_score,
    compute_length_features,
    compute_repetition_score,
    compute_sentiment_score,
    estimate_bot_likelihood,
)
from utils.highlight_words import find_suspicious_words
from utils.explainability import build_explanation

LOGGER = logging.getLogger(__name__)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = BACKEND_ROOT / "model"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
CLASSIFIER_PATH = MODEL_DIR / "classifier.pkl"


class RuleBasedModel:
    def predict_proba(self, texts: List[str]) -> np.ndarray:  # type: ignore[name-defined]
        probabilities: List[Tuple[float, float]] = []
        for text in texts:
            raw = text or ""
            lowered = raw.lower()

            score = 0.5
            keywords = [
                "must buy",
                "life changing",
                "best ever",
                "highly recommend",
                "perfect",
                "amazing",
                "worst ever",
                "do not buy",
            ]
            intense_markers = ["!!!", "????"]

            if any(k in lowered for k in keywords):
                score += 0.2
            if any(m in raw for m in intense_markers):
                score += 0.1

            word_count = len(raw.split())
            if word_count < 5 or word_count > 150:
                score += 0.05

            score = max(0.05, min(0.95, score))
            probabilities.append((1.0 - score, score))

        return np.array(probabilities, dtype=float)


def _load_model() -> Tuple[Any, Any, bool]:
    if VECTORIZER_PATH.exists() and CLASSIFIER_PATH.exists():
        LOGGER.info("Loading trained model from %s", MODEL_DIR)
        vectorizer = joblib.load(VECTORIZER_PATH)
        classifier = joblib.load(CLASSIFIER_PATH)
        return vectorizer, classifier, False

    LOGGER.warning("Trained model not found. Falling back to rule-based model.")
    return None, RuleBasedModel(), True


VECTORIZER, CLASSIFIER, IS_RULE_BASED = _load_model()


def predict_review(review_text: str) -> Dict[str, Any]:
    cleaned = clean_review_text(review_text)

    length_features = compute_length_features(cleaned)
    sentiment_score = compute_sentiment_score(cleaned)
    repetition_score = compute_repetition_score(cleaned)
    exaggeration_score = compute_exaggeration_score(cleaned)
    bot_likelihood = estimate_bot_likelihood(
        cleaned,
        length_features,
        repetition_score,
        exaggeration_score,
    )

    feature_scores: Dict[str, Any] = {
        "length": length_features,
        "sentiment_score": float(sentiment_score),
        "repetition_score": float(repetition_score),
        "exaggeration_score": float(exaggeration_score),
        "bot_likelihood": float(bot_likelihood),
    }

    if VECTORIZER is not None and not IS_RULE_BASED:
        vec = VECTORIZER.transform([cleaned])
        proba = float(CLASSIFIER.predict_proba(vec)[0][1])
    else:
        proba = float(CLASSIFIER.predict_proba([review_text])[0][1])

    label = "Fake" if proba >= 0.4 else "Genuine"

    suspicious_words = find_suspicious_words(review_text)
    explanation = build_explanation(label, proba, feature_scores, suspicious_words)

    return {
        "fake_probability": round(proba, 4),
        "label": label,
        "suspicious_words": suspicious_words,
        "explanation": explanation,
        "feature_scores": feature_scores,
        "model_type": "rule_based" if IS_RULE_BASED else "ml_classifier",
    }
