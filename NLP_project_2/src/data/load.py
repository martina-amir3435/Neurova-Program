from pathlib import Path

import pandas as pd

from src.config import LABELS


def load_data(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        matches = sorted(Path("/kaggle/input").rglob("train.csv*"))
        if not matches:
            raise FileNotFoundError(f"Put train.csv at {path}")
        path = matches[0]
    df = pd.read_csv(path)
    missing = {"comment_text", *LABELS} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df["comment_text"] = df["comment_text"].fillna("")
    return df
