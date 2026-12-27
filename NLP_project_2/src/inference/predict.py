import gzip

import pandas as pd
import torch

from src.config import DEVICE, LABELS, Config
from src.models.lstm import ToxicLSTM
from src.preprocessing.clean import tokenize
from src.preprocessing.vocab import encode


@torch.no_grad()
def predict(texts: list, checkpoint_path: str) -> pd.DataFrame:
    if checkpoint_path.endswith(".gz"):
        with gzip.open(checkpoint_path, "rb") as checkpoint_file:
            checkpoint = torch.load(checkpoint_file, map_location=DEVICE, weights_only=True)
    else:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    cfg = Config(**checkpoint["config"])
    model = ToxicLSTM(len(checkpoint["vocab"]), cfg).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    ids, lengths = encode([tokenize(t) for t in texts], checkpoint["vocab"], cfg.max_len)
    probs = torch.sigmoid(model(ids.to(DEVICE), lengths)).cpu().numpy()
    table = pd.DataFrame(probs, columns=LABELS).round(3)
    table["predicted"] = [[l for l, p, t in zip(LABELS, row, checkpoint["thresholds"]) if p >= t]
                          for row in probs]
    table.insert(0, "text", texts)
    return table
