import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import LABELS


def _stratify_key(df: pd.DataFrame) -> pd.Series:
    key = pd.Series("clean", index=df.index)
    for label in df[LABELS].sum().sort_values(ascending=False).index:
        key[df[label] == 1] = label
    return key


def split_data(df: pd.DataFrame, seed: int):
    train, temp = train_test_split(
        df, test_size=0.2, random_state=seed, stratify=_stratify_key(df))
    val, test = train_test_split(
        temp, test_size=0.5, random_state=seed, stratify=_stratify_key(temp))
    return train, val, test
