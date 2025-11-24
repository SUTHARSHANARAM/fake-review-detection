from typing import Literal

import pandas as pd
from sklearn.utils import resample


Strategy = Literal["undersample", "oversample", "none"]


def balance_dataset(df: pd.DataFrame, label_col: str, strategy: Strategy = "undersample") -> pd.DataFrame:
    """Balance binary class dataset using simple resampling.

    strategy="undersample" reduces the majority class to match the minority.
    strategy="oversample" increases the minority class to match the majority.
    strategy="none" leaves the dataset unchanged.
    """

    if strategy == "none":
        return df.copy()

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in DataFrame")

    value_counts = df[label_col].value_counts()
    print("DEBUG value_counts:", value_counts)
    print("DEBUG len(value_counts):", len(value_counts))
    if len(value_counts) != 2:
        print("DEBUG: not exactly 2 classes, returning unchanged")
        return df.copy()

    minority_label = value_counts.idxmin()
    majority_label = value_counts.idxmax()
    print("DEBUG minority_label:", minority_label, "majority_label:", majority_label)

    df_min = df[df[label_col] == minority_label]
    df_maj = df[df[label_col] == majority_label]

    if strategy == "undersample":
        df_maj_bal = resample(
            df_maj,
            replace=False,
            n_samples=len(df_min),
            random_state=42,
        )
        balanced = pd.concat([df_min, df_maj_bal], axis=0)
    elif strategy == "oversample":
        df_min_bal = resample(
            df_min,
            replace=True,
            n_samples=len(df_maj),
            random_state=42,
        )
        balanced = pd.concat([df_min_bal, df_maj], axis=0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    result = balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print("DEBUG final counts:", result[label_col].value_counts())
    return result