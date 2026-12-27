import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class Config:
    data_path: str = str(ROOT / "data" / "raw" / "train.csv")
    output_dir: str = str(ROOT / "outputs")
    max_vocab: int = 50_000
    min_freq: int = 2
    max_len: int = 200
    embed_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    bidirectional: bool = True
    dropout: float = 0.3
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-5
    epochs: int = 8
    patience: int = 2
    grad_clip: float = 1.0
    seed: int = 42
    losses: tuple = ("bce", "weighted_bce", "focal")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
