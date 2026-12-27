import argparse
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch

from src.config import DEVICE, LABELS, Config, set_seed
from src.data.load import load_data
from src.data.split import split_data
from src.eda.explore import explore
from src.evaluation.errors import error_analysis
from src.evaluation.metrics import evaluate, tune_thresholds
from src.evaluation.plots import plot_confusion, plot_history, plot_pr_curves
from src.models.lstm import ToxicLSTM
from src.preprocessing.clean import tokenize
from src.preprocessing.dataset import make_loader
from src.preprocessing.vocab import build_vocab
from src.training.losses import build_loss
from src.training.trainer import fit, run_epoch


def main() -> None:
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=cfg.data_path)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    args = parser.parse_args()
    cfg.data_path, cfg.epochs = args.data, args.epochs

    out = Path(cfg.output_dir)
    figures, models, reports = out / "figures", out / "models", out / "reports"
    for folder in (figures, models, reports):
        folder.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    df = load_data(cfg.data_path)
    explore(df, figures)
    train_df, val_df, test_df = split_data(df, cfg.seed)

    vocab = build_vocab((tokenize(t) for t in train_df["comment_text"]),
                        cfg.max_vocab, cfg.min_freq)
    val_loader = make_loader(val_df, vocab, cfg)
    test_loader = make_loader(test_df, vocab, cfg)

    best_score, best_model, best_name = -1.0, None, ""
    for name in cfg.losses:
        set_seed(cfg.seed)
        train_loader = make_loader(train_df, vocab, cfg, shuffle=True)
        model = ToxicLSTM(len(vocab), cfg).to(DEVICE)
        history, score = fit(model, train_loader, val_loader,
                             build_loss(name, train_df), cfg, name)
        history.to_json(reports / f"history_{name}.json", orient="records", indent=2)
        plot_history(history, name, figures)
        if score > best_score:
            best_score, best_model, best_name = score, model, name
    print(f"Selected loss: {best_name} (val PR-AUC {best_score:.4f})")

    criterion = build_loss(best_name, train_df)
    _, val_probs, val_true = run_epoch(best_model, val_loader, criterion, cfg)
    _, test_probs, test_true = run_epoch(best_model, test_loader, criterion, cfg)
    thresholds = tune_thresholds(val_true, val_probs)

    for tag, values in [("default", 0.5), ("tuned", thresholds)]:
        report = evaluate(test_true, test_probs, values)
        report.rename_axis("label").reset_index().to_json(
            reports / f"test_metrics_{tag}.json", orient="records", indent=2)
        print(f"\n{tag} thresholds\n{report.round(4).to_string()}")

    plot_pr_curves(test_true, test_probs, figures)
    plot_confusion(test_true, test_probs, thresholds, figures)
    error_analysis(test_df, test_true, test_probs, thresholds).to_json(
        reports / "errors.json", orient="records", indent=2, force_ascii=False)
    torch.save({"model": best_model.state_dict(), "vocab": vocab, "config": asdict(cfg),
                "thresholds": thresholds.tolist(), "labels": LABELS},
               models / "toxic_lstm.pt")


if __name__ == "__main__":
    main()
