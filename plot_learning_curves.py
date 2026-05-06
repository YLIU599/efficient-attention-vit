from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _training_log_path(metrics_path: str) -> Path:
    p = Path(metrics_path)
    return p.parent / "training_log.csv"


def _plot_metric(df: pd.DataFrame, dataset: str, metric: str, ylabel: str, out_path: Path) -> None:
    plt.figure(figsize=(8.5, 5.0))
    plotted = 0
    for _, row in df[df["dataset"] == dataset].iterrows():
        log_path = _training_log_path(str(row["metrics_path"]))
        if not log_path.exists():
            continue
        log = pd.read_csv(log_path)
        if "epoch" not in log.columns or metric not in log.columns:
            continue
        plt.plot(log["epoch"], log[metric], marker="o", label=row["model_variant"])
        plotted += 1
    if plotted == 0:
        plt.close()
        return
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{dataset.upper()} {ylabel} by epoch")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print("Saved", out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="outputs/summary_fair_main.csv")
    parser.add_argument("--out-dir", default="outputs/fair_figures")
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # CIFAR10 is the most informative curve because the variants run for 8 epochs.
    _plot_metric(df, "cifar10", "val_acc", "Validation accuracy", out_dir / "cifar10_val_accuracy_curve.png")
    _plot_metric(df, "cifar10", "train_loss", "Training loss", out_dir / "cifar10_training_loss_curve.png")

    # FashionMNIST is included as a fast, cleaner dataset.
    _plot_metric(df, "fashionmnist", "val_acc", "Validation accuracy", out_dir / "fashionmnist_val_accuracy_curve.png")


if __name__ == "__main__":
    main()
