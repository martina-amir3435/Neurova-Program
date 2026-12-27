import pandas as pd

from src.config import LABELS


def error_analysis(test_df, y_true, probs, thresholds, n: int = 5) -> pd.DataFrame:
    rows = []
    for i, label in enumerate(LABELS):
        data = pd.DataFrame({"label": label, "text": test_df["comment_text"].values,
                             "true": y_true[:, i], "probability": probs[:, i]})
        positive = data["probability"] >= thresholds[i]
        rows.append(data[(data["true"] == 0) & positive].nlargest(n, "probability")
                    .assign(error="false_positive"))
        rows.append(data[(data["true"] == 1) & ~positive].nsmallest(n, "probability")
                    .assign(error="false_negative"))
    return pd.concat(rows, ignore_index=True)
