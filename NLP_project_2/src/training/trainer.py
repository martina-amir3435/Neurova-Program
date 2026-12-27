import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.config import DEVICE, Config


def run_epoch(model, loader, criterion, cfg: Config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, probs, truths = 0.0, [], []
    with torch.set_grad_enabled(training):
        for ids, lengths, targets in loader:
            ids, targets = ids.to(DEVICE), targets.to(DEVICE)
            logits = model(ids, lengths)
            loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            total += loss.item() * len(ids)
            probs.append(torch.sigmoid(logits).detach().cpu())
            truths.append(targets.cpu())
    return total / len(loader.dataset), torch.cat(probs).numpy(), torch.cat(truths).numpy()


def fit(model, train_loader, val_loader, criterion, cfg: Config, name: str):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=0)
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, cfg.epochs + 1):
        train_loss, p_tr, y_tr = run_epoch(model, train_loader, criterion, cfg, optimizer)
        val_loss, p_va, y_va = run_epoch(model, val_loader, criterion, cfg)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "train_pr_auc": average_precision_score(y_tr, p_tr, average="macro"),
               "val_pr_auc": average_precision_score(y_va, p_va, average="macro")}
        history.append(row)
        print(f"[{name}] " + " ".join(f"{k}={v:.4f}" for k, v in row.items()))
        scheduler.step(row["val_pr_auc"])
        if row["val_pr_auc"] > best:
            best, bad = row["val_pr_auc"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(history), best
