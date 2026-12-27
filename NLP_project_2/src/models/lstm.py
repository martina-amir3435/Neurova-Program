import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.config import LABELS, Config


class ToxicLSTM(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            cfg.embed_dim, cfg.hidden_dim, cfg.num_layers, batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0)
        out_dim = cfg.hidden_dim * (2 if cfg.bidirectional else 1)
        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(out_dim * 3, cfg.hidden_dim), nn.ReLU(),
            nn.Dropout(cfg.dropout), nn.Linear(cfg.hidden_dim, len(LABELS)))

    def forward(self, ids, lengths):
        embedded = self.dropout(self.embedding(ids))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        packed_out, (hidden, _) = self.lstm(packed)
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=ids.size(1))
        lengths = lengths.to(out.device)
        mask = (torch.arange(ids.size(1), device=out.device)[None, :]
                < lengths[:, None]).unsqueeze(-1)
        mean_pool = out.sum(1) / lengths[:, None]
        max_pool = out.masked_fill(~mask, float("-inf")).max(1).values
        last = (torch.cat([hidden[-2], hidden[-1]], dim=1)
                if self.lstm.bidirectional else hidden[-1])
        features = torch.cat([last, max_pool, mean_pool], dim=1)
        return self.classifier(self.dropout(features))  
