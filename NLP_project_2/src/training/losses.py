import numpy as np
import torch
from torch import nn

from src.config import DEVICE, LABELS


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return ((1 - torch.exp(-bce)) ** self.gamma * bce).mean()


def build_loss(name: str, train_df) -> nn.Module:
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        positives = train_df[LABELS].sum().values
        weight = np.sqrt((len(train_df) - positives) / np.maximum(positives, 1))
        return nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(weight, dtype=torch.float32, device=DEVICE))
    if name == "focal":
        return FocalLoss()
    raise ValueError(f"Unknown loss: {name}")
