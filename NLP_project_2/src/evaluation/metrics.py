import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)

from src.config import LABELS


def tune_thresholds(y_true, probs) -> np.ndarray:
    """best-F1 threshold per label Use validation data only"""
    thresholds = []
    for i in range(len(LABELS)):
        precision, recall, candidates = precision_recall_curve(y_true[:, i], probs[:, i])
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        thresholds.append(candidates[f1[:-1].argmax()])
    return np.array(thresholds)


def evaluate(y_true, probs, thresholds) -> pd.DataFrame:
    thresholds = np.broadcast_to(thresholds, (len(LABELS),))
    preds = (probs >= thresholds).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, preds, average=None, zero_division=0)
    table = pd.DataFrame({
        "threshold": thresholds, "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc_auc_score(y_true, probs, average=None),
        "pr_auc": average_precision_score(y_true, probs, average=None),
        "support": support}, index=LABELS)
    table.loc["macro_avg"] = table.mean()
    table.loc["macro_avg", "support"] = support.sum()
    micro = precision_recall_fscore_support(y_true, preds, average="micro", zero_division=0)
    table.loc["micro_avg", ["precision", "recall", "f1", "support"]] = [*micro[:3], support.sum()]
    return table
