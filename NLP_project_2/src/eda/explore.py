from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import LABELS


def explore(df: pd.DataFrame, out: Path) -> None:
    counts = df[LABELS].sum()
    summary = pd.DataFrame({"count": counts, "percent": (100 * counts / len(df)).round(2)})
    summary.to_csv(out / "label_summary.csv")
    print(f"Rows: {len(df)} | duplicates: {df['comment_text'].duplicated().sum()}")
    print(summary)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    counts.plot.bar(ax=axes[0, 0], logy=True, title="Positives per label")
    df[LABELS].sum(axis=1).value_counts().sort_index().plot.bar(
        ax=axes[0, 1], logy=True, title="Labels per comment")
    df["comment_text"].str.split().str.len().clip(upper=600).plot.hist(
        ax=axes[1, 0], bins=60, title="Words per comment (clipped at 600)")
    image = axes[1, 1].imshow(df[LABELS].corr(), vmin=0, vmax=1, cmap="Blues")
    axes[1, 1].set_xticks(range(len(LABELS)), LABELS, rotation=45, ha="right")
    axes[1, 1].set_yticks(range(len(LABELS)), LABELS)
    axes[1, 1].set_title("Label correlation")
    fig.colorbar(image, ax=axes[1, 1])
    fig.tight_layout()
    fig.savefig(out / "eda.png", dpi=150)
    plt.close(fig)
