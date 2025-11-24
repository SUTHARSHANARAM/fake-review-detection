from collections import Counter
from typing import Dict


def compute_length_features(text: str) -> Dict[str, float]:
    words = text.split()
    char_count = len(text)
    word_count = len(words)
    avg_word_length = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    return {
        "char_count": float(char_count),
        "word_count": float(word_count),
        "avg_word_length": float(avg_word_length),
    }


def compute_sentiment_score(text: str) -> float:
    positive_words = {
        "amazing",
        "awesome",
        "best",
        "perfect",
        "excellent",
        "fantastic",
        "incredible",
        "love",
        "great",
        "superb",
        "wonderful",
    }
    negative_words = {
        "worst",
        "terrible",
        "awful",
        "bad",
        "horrible",
        "disappointed",
        "waste",
        "scam",
        "fake",
        "poor",
    }

    words = [w.strip(".,!?") for w in text.split() if w]
    if not words:
        return 0.0

    pos = sum(1 for w in words if w in positive_words)
    neg = sum(1 for w in words if w in negative_words)
    score = (pos - neg) / (len(words) + 1)
    return max(-1.0, min(1.0, score * 5.0))


def compute_repetition_score(text: str) -> float:
    words = [w for w in text.split() if w]
    if not words:
        return 0.0

    counts = Counter(words)
    most_common = counts.most_common(1)[0][1]
    if most_common <= 1:
        return 0.0

    raw_score = (most_common - 1) / len(words) * 4.0
    return max(0.0, min(1.0, raw_score))


def compute_exaggeration_score(text: str) -> float:
    lowered = text.lower()
    phrases = [
        "must buy",
        "life changing",
        "best ever",
        "highly recommend",
        "worth every penny",
        "once in a lifetime",
        "unbelievable",
        "mind blowing",
        "top notch",
    ]

    hits = sum(1 for phrase in phrases if phrase in lowered)
    if "!!!" in text or "????" in text:
        hits += 1

    if hits == 0:
        return 0.0

    return max(0.0, min(1.0, hits / 3.0))


def estimate_bot_likelihood(
    text: str,
    length_features: Dict[str, float],
    repetition_score: float,
    exaggeration_score: float,
) -> float:
    char_count = max(1.0, float(length_features.get("char_count", 0.0)))
    word_count = max(1.0, float(length_features.get("word_count", 0.0)))

    punctuation_chars = sum(1 for c in text if c in ".!?;")
    punctuation_density = punctuation_chars / char_count

    short_words = sum(1 for w in text.split() if len(w) <= 3)
    short_word_ratio = short_words / word_count

    score = 0.3 * repetition_score + 0.3 * exaggeration_score + 0.2 * (1.0 - punctuation_density) + 0.2 * short_word_ratio
    return max(0.0, min(1.0, score))
