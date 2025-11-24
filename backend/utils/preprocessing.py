import re


def clean_review_text(text: str) -> str:
    """Basic text normalization for reviews used at inference time."""
    if not isinstance(text, str):
        return ""

    cleaned = text.strip()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"<.*?>", " ", cleaned)
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^a-z\s!?,\.]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()
