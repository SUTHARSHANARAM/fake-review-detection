import re


def clean_text(text: str) -> str:
    """Basic text normalization for training pipeline."""
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^a-z\s!?,\.]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()
