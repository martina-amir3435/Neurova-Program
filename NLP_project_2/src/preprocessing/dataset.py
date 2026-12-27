import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import DEVICE, LABELS, Config
from src.preprocessing.clean import tokenize
from src.preprocessing.vocab import encode


def make_loader(df: pd.DataFrame, vocab: dict, cfg: Config, shuffle: bool = False) -> DataLoader:
    ids, lengths = encode([tokenize(t) for t in df["comment_text"]], vocab, cfg.max_len)
    targets = torch.tensor(df[LABELS].values, dtype=torch.float32)
    return DataLoader(TensorDataset(ids, lengths, targets), batch_size=cfg.batch_size,
                      shuffle=shuffle, pin_memory=DEVICE.type == "cuda")
