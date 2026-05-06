from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd


DATASET_ORDER = ["mnist", "fashionmnist", "cifar10", "cifar100"]
POS_ORDER = ["learned", "rope2d", "circulant_string", "cayley_string", "none"]
ATTN_ORDER = ["softmax", "performer"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment metrics from outputs/*/metrics.json")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--out", type=str, default="outputs/summary.csv")
    return parser.parse_args()


def flatten_metrics(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        m = json.load(f)
    args = m.get("args", {})
    final = m.get("final_epoch", {})
    latency = m.get("latency", {})
    pos = args.get("pos_encoding")
    if pos is None or pos == "none":
        pos = "none"
    return {
        "run_name": m.get("run_name"),
        "dataset": args.get("dataset"),
        "attention": args.get("attention"),
        "epochs": args.get("epochs"),
        "batch_size": args.get("batch_size"),
        "embed_dim": args.get("embed_dim"),
        "depth": args.get("depth"),
        "heads": args.get("heads"),
        "performer_features": args.get("performer_features"),
        "pos_encoding": pos,
        "num_parameters": m.get("num_parameters"),
        "best_val_acc": m.get("best_val_acc"),
        "final_train_acc": final.get("train_acc"),
        "final_val_acc": final.get("val_acc"),
        "total_train_eval_time_sec": m.get("total_train_eval_time_sec"),
        "latency_ms_per_image": latency.get("latency_ms_per_image"),
        "device": m.get("device"),
        "metrics_path": str(path),
    }


def _sort_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["dataset", "attention", "pos_encoding"]:
        df[col] = df[col].fillna("none").astype(str)
        df[col] = df[col].replace({"nan": "none", "None": "none"})
    df["dataset_rank"] = df["dataset"].map({v: i for i, v in enumerate(DATASET_ORDER)}).fillna(99)
    df["attention_rank"] = df["attention"].map({v: i for i, v in enumerate(ATTN_ORDER)}).fillna(99)
    df["pos_rank"] = df["pos_encoding"].map({v: i for i, v in enumerate(POS_ORDER)}).fillna(99)
    df = df.sort_values(["dataset_rank", "attention_rank", "pos_rank", "performer_features", "run_name"])
    return df.drop(columns=["dataset_rank", "attention_rank", "pos_rank"])


def _plot_metric(df: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    plot_df = df.dropna(subset=[metric]).copy()
    if len(plot_df) == 0:
        return
    plot_df["dataset"] = plot_df["dataset"].fillna("unknown").astype(str)
    plot_df["attention"] = plot_df["attention"].fillna("unknown").astype(str)
    plot_df["pos_encoding"] = plot_df["pos_encoding"].fillna("none").astype(str).replace({"nan": "none", "None": "none"})
    plot_df["performer_features"] = plot_df["performer_features"].fillna(-1).astype(int).astype(str)
    plot_df["label"] = (
        plot_df["dataset"]
        + "\n" + plot_df["attention"]
        + "\n" + plot_df["pos_encoding"]
        + "\nrf=" + plot_df["performer_features"]
    ).astype(str)

    plt.figure(figsize=(max(9, len(plot_df) * 0.65), 5.5))
    plt.bar(plot_df["label"].tolist(), plot_df[metric].astype(float).tolist())
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f"Saved plot to {out_path}")


def main() -> None:
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    paths = sorted(outputs_dir.glob("*/metrics.json"))
    if not paths:
        raise SystemExit(f"No metrics.json found under {outputs_dir}")

    rows: List[Dict[str, Any]] = [flatten_metrics(p) for p in paths]
    df = _sort_df(pd.DataFrame(rows))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved summary to {out_path}")

    _plot_metric(df, "best_val_acc", "Best validation accuracy", out_path.parent / "best_val_accuracy.png")
    _plot_metric(df, "latency_ms_per_image", "Inference latency (ms/image)", out_path.parent / "latency_ms_per_image.png")
    _plot_metric(df, "total_train_eval_time_sec", "Total train/eval time (sec)", out_path.parent / "train_eval_time_sec.png")


if __name__ == "__main__":
    main()
