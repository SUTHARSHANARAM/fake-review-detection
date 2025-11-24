from typing import Dict, List


def build_explanation(label: str, probability: float, features: Dict, suspicious: List[str]) -> str:
    reasons: List[str] = []

    sentiment = float(features.get("sentiment_score", 0.0))
    exaggeration = float(features.get("exaggeration_score", 0.0))
    repetition = float(features.get("repetition_score", 0.0))
    bot_likelihood = float(features.get("bot_likelihood", 0.0))
    length_info = features.get("length", {}) or {}
    word_count = float(length_info.get("word_count", 0.0))

    if sentiment > 0.6:
        reasons.append("overly positive sentiment")
    if sentiment < -0.6:
        reasons.append("overly negative sentiment")
    if exaggeration > 0.6:
        reasons.append("exaggerated marketing phrases")
    if repetition > 0.6:
        reasons.append("repetitive wording")
    if bot_likelihood > 0.6:
        reasons.append("bot-like writing style")
    if word_count < 5:
        reasons.append("very short review with little detail")
    if suspicious:
        reasons.append("suspicious phrases: " + ", ".join(suspicious))

    if not reasons:
        reasons.append("language appears balanced with no strong fake indicators")

    base = f"Detected review is {label.upper()} with probability {probability:.2%}."
    return base + " Main signals: " + "; ".join(reasons) + "."
