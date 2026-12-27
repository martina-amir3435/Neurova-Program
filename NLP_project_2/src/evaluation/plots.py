from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.config import LABELS


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history, name: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "pr_auc"]):
        history.plot(x="epoch", y=[f"train_{metric}", f"val_{metric}"],
                     ax=ax, marker="o", title=f"{name}: {metric}")
    _save(fig, out / f"history_{name}.png")


def plot_pr_curves(y_true, probs, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, (label, ax) in enumerate(zip(LABELS, axes.ravel())):
        precision, recall, _ = precision_recall_curve(y_true[:, i], probs[:, i])
        ax.plot(recall, precision)
        ax.axhline(y_true[:, i].mean(), ls="--", c="gray")
        ax.set(title=label, xlabel="Recall", ylabel="Precision")
    _save(fig, out / "pr_curves.png")


def plot_confusion(y_true, probs, thresholds, out: Path) -> None:
    preds = probs >= thresholds
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, (label, ax) in enumerate(zip(LABELS, axes.ravel())):
        matrix = confusion_matrix(y_true[:, i], preds[:, i], labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, value, ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black")
        ax.set(title=label, xlabel="Predicted", ylabel="True", xticks=[0, 1], yticks=[0, 1])
    _save(fig, out / "confusion_matrices.png")
