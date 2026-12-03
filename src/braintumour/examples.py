"""Held-out examples for the demo, shared by the API and the Streamlit app.

Each test image gets a neutral ID ("Slice 0001") that does not reveal its label. IDs follow an order shuffled by a
hash of the file path, so neighbouring numbers are not grouped by class.
"""
import hashlib
from functools import lru_cache

import pandas as pd

from .config import REPORTS
from .data import load_splits

FILTERS = ("all", "correct", "incorrect")


@lru_cache(maxsize=1)
def load_examples() -> pd.DataFrame:
    preds = REPORTS / "test_predictions.csv"
    if preds.exists():
        df = pd.read_csv(preds)
    else:
        df = load_splits().query("split == 'test'").copy()
        df["correct"] = pd.NA
    order = df.rel_path.map(lambda r: hashlib.sha256(r.encode()).hexdigest()).argsort()
    df = df.iloc[order].reset_index(drop=True)
    df["example_id"] = [f"Slice {i + 1:04d}" for i in range(len(df))]
    return df.set_index("example_id", drop=False)


def has_outcomes(df: pd.DataFrame) -> bool:
    return bool(df["correct"].notna().any())


def filter_examples(df: pd.DataFrame, which: str = "all") -> pd.DataFrame:
    """`which`: all | correct | incorrect (outcomes come from the recorded test evaluation)."""
    if which == "correct":
        return df[df.correct == True]  # noqa: E712
    if which == "incorrect":
        return df[df.correct == False]  # noqa: E712
    return df
