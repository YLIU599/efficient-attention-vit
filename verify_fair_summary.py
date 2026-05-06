from __future__ import annotations

import argparse
import pandas as pd

EXPECTED_VARIANTS = [
    "ViT-softmax",
    "Performer",
    "Performer+2D-RoPE",
    "Performer+Cayley-STRING-style",
    "Performer+Circulant-STRING-style",
]
EXPECTED_DATASETS = ["mnist", "fashionmnist", "cifar10", "cifar100"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="outputs/summary_fair_main.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    problems = []
    for dataset in EXPECTED_DATASETS:
        sub = df[df["dataset"] == dataset]
        for variant in EXPECTED_VARIANTS:
            row = sub[sub["model_variant"] == variant]
            if len(row) != 1:
                problems.append(f"{dataset}: expected 1 row for {variant}, found {len(row)}")
                continue
            r = row.iloc[0]
            if dataset in {"mnist", "fashionmnist"}:
                ok = r["epochs"] == 5 and r["limit_train"] == 0 and r["limit_val"] == 0
            elif dataset == "cifar10":
                ok = r["epochs"] == 8 and r["limit_train"] == 0 and r["limit_val"] == 0
            elif dataset == "cifar100":
                ok = r["epochs"] == 5 and r["limit_train"] == 20000 and r["limit_val"] == 5000
            else:
                ok = False
            if not ok:
                problems.append(
                    f"{dataset} / {variant}: unfair protocol "
                    f"epochs={r['epochs']}, limit_train={r['limit_train']}, limit_val={r['limit_val']}"
                )

    if problems:
        print("Fairness verification FAILED:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)

    print("Fairness verification OK.")
    print(f"Rows: {len(df)}")
    print(df.groupby("dataset")["model_variant"].count())


if __name__ == "__main__":
    main()
