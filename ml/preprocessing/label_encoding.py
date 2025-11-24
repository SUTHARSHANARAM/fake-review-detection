from typing import Iterable

import numpy as np
import pandas as pd


def encode_labels(labels: Iterable) -> pd.Series:
    """Encode labels to 0 (genuine) / 1 (fake).

    - Numeric labels > 0 become 1, else 0.
    - String labels like 'fake', 'spam', 'fraud' -> 1; 'real', 'genuine', 'legit' -> 0.
    Unrecognized values default to 0.
    """

    series = pd.Series(labels)

    if np.issubdtype(series.dtype, np.number):
        return (series > 0).astype(int)

    lowered = series.astype(str).str.lower().str.strip()

    fake_tokens = {"fake", "spam", "fraud", "deceptive", "1", "true", "yes"}
    genuine_tokens = {"real", "genuine", "legit", "truthful", "0", "false", "no"}

    def _map(value: str) -> int:
        if value in fake_tokens:
            return 1
        if value in genuine_tokens:
            return 0
        return 0

    return lowered.map(_map).astype(int)
