import re
from typing import List


_PROMO_PHRASES = [
    "must buy",
    "life changing",
    "best ever",
    "highly recommend",
    "worth every penny",
    "money back guarantee",
    "once in a lifetime",
    "limited offer",
]

_POSITIVE_WORDS = [
    "amazing",
    "awesome",
    "perfect",
    "excellent",
    "fantastic",
    "incredible",
    "unbelievable",
]

_NEGATIVE_WORDS = [
    "worst",
    "terrible",
    "awful",
    "scam",
    "fake",
    "fraud",
]


def find_suspicious_words(text: str) -> List[str]:
    if not isinstance(text, str):
        return []

    lowered = text.lower()
    hits = set()

    for phrase in _PROMO_PHRASES:
        if phrase in lowered:
            hits.add(phrase)

    tokens = re.findall(r"[a-zA-Z']+", lowered)
    for token in tokens:
        if token in _POSITIVE_WORDS or token in _NEGATIVE_WORDS:
            hits.add(token)

    if "!!!" in text or "????" in text:
        hits.add("multiple exclamation/question marks")

    return sorted(hits)
