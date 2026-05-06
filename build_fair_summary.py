from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

DATASET_ORDER = ["mnist", "fashionmnist", "cifar10", "cifar100"]
VARIANT_ORDER = [
    "ViT-softmax",
    "Performer",
    "Performer+2D-RoPE",
    "Performer+Cayley-STRING-style",
    "Performer+Circulant-STRING-style",
]


def _get(d: Dict[str, Any], key: str, default: Any = None) -> Any:
    return d[key] if key in d and d[key] is not None else default


def _normalize_pos(args: Dict[str, Any], run_name: str) -> str:
    pos = args.get("pos_encoding")
    if pos is None:
        name = run_name.lower()
        if "rope2d" in name:
            return "rope2d"
        if "cayley_string" in name:
            return "cayley_string"
        if "circulant_string" in name:
            return "circulant_string"
        return "none"
    if str(pos).lower() in {"", "nan", "none"}:
        return "none"
    return str(pos).lower()


def _variant(attention: str, pos: str, rf: int) -> Optional[str]:
    if attention == "softmax":
        return "ViT-softmax"
    if attention != "performer":
        return None
    if pos in {"none", "learned"} and rf == 64:
        return "Performer"
    if pos == "rope2d" and rf == 64:
        return "Performer+2D-RoPE"
    if pos == "cayley_string" and rf == 64:
        return "Performer+Cayley-STRING-style"
    if pos == "circulant_string" and rf == 64:
        return "Performer+Circulant-STRING-style"
    return None


def _flatten(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        m = json.load(f)
    args = m.get("args", {})
    final = m.get("final_epoch", {})
    latency = m.get("latency", {})
    run_name = m.get("run_name") or path.parent.name

    dataset = str(_get(args, "dataset", "unknown")).lower()
    attention = str(_get(args, "attention", "unknown")).lower()
    pos = _normalize_pos(args, run_name)
    rf = int(_get(args, "performer_features", 64))
    variant = _variant(attention, pos, rf)

    return {
        "run_name": run_name,
        "dataset": dataset,
        "attention": attention,
        "model_variant": variant,
        "pos_encoding": pos,
        "epochs": int(_get(args, "epochs", -1)),
        "batch_size": int(_get(args, "batch_size", -1)),
        "embed_dim": int(_get(args, "embed_dim", -1)),
        "depth": int(_get(args, "depth", -1)),
        "heads": int(_get(args, "heads", -1)),
        "performer_features": rf,
        "limit_train": int(_get(args, "limit_train", 0) or 0),
        "limit_val": int(_get(args, "limit_val", 0) or 0),
        "lr": float(_get(args, "lr", 0.0)),
        "weight_decay": float(_get(args, "weight_decay", 0.0)),
        "num_parameters": m.get("num_parameters"),
        "best_val_acc": m.get("best_val_acc"),
        "final_train_acc": final.get("train_acc"),
        "final_val_acc": final.get("val_acc"),
        "train_eval_total_sec": m.get("total_train_eval_time_sec"),
        "train_eval_sec_per_epoch": (m.get("total_train_eval_time_sec") / max(int(_get(args, "epochs", 1)), 1)) if m.get("total_train_eval_time_sec") is not None else None,
        "latency_ms_per_image": latency.get("latency_ms_per_image"),
        "throughput_images_per_sec": (1000.0 / latency.get("latency_ms_per_image")) if latency.get("latency_ms_per_image") else None,
        "device": m.get("device"),
        "metrics_path": str(path),
    }


def _matches_protocol(row: pd.Series) -> bool:
    if row["model_variant"] is None or pd.isna(row["model_variant"]):
        return False
    common = (
        row["batch_size"] == 256
        and row["embed_dim"] == 128
        and row["depth"] == 4
        and row["heads"] == 4
        and row["performer_features"] == 64
    )
    if not common:
        return False
    d = row["dataset"]
    if d in {"mnist", "fashionmnist"}:
        return row["epochs"] == 5 and row["limit_train"] == 0 and row["limit_val"] == 0
    if d == "cifar10":
        return row["epochs"] == 8 and row["limit_train"] == 0 and row["limit_val"] == 0
    if d == "cifar100":
        return row["epochs"] == 5 and row["limit_train"] == 20000 and row["limit_val"] == 5000
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--out", default="outputs/summary_fair_main.csv")
    args = parser.parse_args()

    paths = sorted(Path(args.outputs_dir).glob("*/metrics.json"))
    if not paths:
        raise SystemExit(f"No metrics.json found under {args.outputs_dir}")

    all_df = pd.DataFrame([_flatten(p) for p in paths])
    all_out = Path(args.outputs_dir) / "summary_all_enriched.csv"
    all_df.to_csv(all_out, index=False)

    fair = all_df[all_df.apply(_matches_protocol, axis=1)].copy()
    if fair.empty:
        raise SystemExit("No rows matched the fair protocol. Check outputs/summary_all_enriched.csv.")

    fair["dataset_rank"] = fair["dataset"].map({v: i for i, v in enumerate(DATASET_ORDER)}).fillna(99)
    fair["variant_rank"] = fair["model_variant"].map({v: i for i, v in enumerate(VARIANT_ORDER)}).fillna(99)

    # Keep the latest run for each dataset/model variant. This automatically replaces old 5-epoch
    # CIFAR10 / 3-epoch CIFAR100 STRING-style rows after the fair reruns are completed.
    fair = fair.sort_values(["dataset_rank", "variant_rank", "run_name"])
    fair = fair.groupby(["dataset", "model_variant"], as_index=False, sort=False).tail(1)
    fair = fair.sort_values(["dataset_rank", "variant_rank"])
    fair = fair.drop(columns=["dataset_rank", "variant_rank"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fair.to_csv(out, index=False)

    print("Saved fair main summary to", out)
    print(fair[["dataset", "model_variant", "epochs", "limit_train", "limit_val", "best_val_acc", "train_eval_sec_per_epoch", "latency_ms_per_image", "run_name"]].to_string(index=False))

    # Separate RF ablation table for CIFAR10.
    rf = all_df[
        (all_df["dataset"] == "cifar10")
        & (all_df["attention"] == "performer")
        & (all_df["pos_encoding"].isin(["none", "learned"]))
        & (all_df["epochs"] == 8)
        & (all_df["batch_size"] == 256)
        & (all_df["embed_dim"] == 128)
        & (all_df["depth"] == 4)
        & (all_df["heads"] == 4)
        & (all_df["limit_train"] == 0)
        & (all_df["limit_val"] == 0)
    ].copy()
    if not rf.empty:
        rf = rf.sort_values(["performer_features", "run_name"]).groupby("performer_features", as_index=False).tail(1)
        rf = rf.sort_values("performer_features")
        rf_out = out.parent / "summary_rf_ablation_cifar10.csv"
        rf.to_csv(rf_out, index=False)
        print("Saved RF ablation summary to", rf_out)
        print(rf[["performer_features", "best_val_acc", "train_eval_sec_per_epoch", "latency_ms_per_image", "run_name"]].to_string(index=False))


if __name__ == "__main__":
    main()
