from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from src.data import get_dataloaders
from src.models import TinyViT
from src.utils import (
    accuracy_from_logits,
    count_parameters,
    ensure_dir,
    get_device,
    now_stamp,
    save_csv,
    save_json,
    set_seed,
    synchronize_if_cuda,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny ViT / Performer-style ViT for Data Mining P1.")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashionmnist", "cifar10", "cifar100"])
    parser.add_argument("--attention", type=str, default="softmax", choices=["softmax", "performer"])
    parser.add_argument("--pos-encoding", type=str, default="learned", choices=["learned", "none", "rope2d", "cayley_string", "circulant_string"], help="Token position encoding: learned absolute, none, 2D RoPE, Cayley-STRING, or Circulant-STRING.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--mlp-ratio", type=float, default=2.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--performer-features", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--outputs-dir", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda")
    parser.add_argument("--num-workers", type=int, default=0, help="Use 0 on Windows to avoid multiprocessing issues.")
    parser.add_argument("--limit-train", type=int, default=0, help="Use >0 for smoke tests on a subset.")
    parser.add_argument("--limit-val", type=int, default=0, help="Use >0 for smoke tests on a subset.")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--latency-batches", type=int, default=20)
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    synchronize_if_cuda(device)
    start = time.perf_counter()

    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch_size
        pbar.set_postfix(loss=total_loss / total_count, acc=total_correct / total_count)

    synchronize_if_cuda(device)
    elapsed = time.perf_counter() - start
    return {
        "train_loss": total_loss / total_count,
        "train_acc": total_correct / total_count,
        "train_time_sec": elapsed,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    synchronize_if_cuda(device)
    start = time.perf_counter()

    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch_size

    synchronize_if_cuda(device)
    elapsed = time.perf_counter() - start
    return {
        "val_loss": total_loss / total_count,
        "val_acc": total_correct / total_count,
        "eval_time_sec": elapsed,
    }


@torch.inference_mode()
def measure_latency(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_batches: int,
) -> Dict[str, float]:
    model.eval()

    # Warmup
    for i, (images, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        _ = model(images)
        if i >= 2:
            break

    synchronize_if_cuda(device)
    start = time.perf_counter()
    total_images = 0
    batches = 0

    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        _ = model(images)
        total_images += images.size(0)
        batches += 1
        if batches >= max_batches:
            break

    synchronize_if_cuda(device)
    elapsed = time.perf_counter() - start
    return {
        "latency_total_sec": elapsed,
        "latency_batches": batches,
        "latency_images": total_images,
        "latency_ms_per_image": (elapsed / max(total_images, 1)) * 1000.0,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    train_loader, val_loader, info = get_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        limit_train=args.limit_train if args.limit_train > 0 else None,
        limit_val=args.limit_val if args.limit_val > 0 else None,
    )

    model = TinyViT(
        image_size=info.image_size,
        patch_size=args.patch_size,
        in_channels=info.in_channels,
        num_classes=info.num_classes,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        attention_type=args.attention,
        performer_features=args.performer_features,
        pos_encoding=args.pos_encoding,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_name = f"{now_stamp()}_{args.dataset}_{args.attention}_{args.pos_encoding}_rf{args.performer_features}_d{args.depth}_e{args.embed_dim}_h{args.heads}"
    out_dir = ensure_dir(Path(args.outputs_dir) / run_name)

    print("=" * 80)
    print(f"Run: {run_name}")
    print(f"Device: {device}")
    print(f"Dataset: {info.name}, image_size={info.image_size}, channels={info.in_channels}")
    print(f"Attention: {args.attention}")
    print(f"Position encoding: {args.pos_encoding}")
    print(f"Performer random features: {args.performer_features}")
    print(f"Train examples: {len(train_loader.dataset)} / original {info.train_size}")
    print(f"Val examples: {len(val_loader.dataset)} / original {info.val_size}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Output dir: {out_dir}")
    print("=" * 80)

    log_rows = []
    best_val_acc = -1.0
    total_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_metrics = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, **train_metrics, **val_metrics}
        log_rows.append(row)
        save_csv(out_dir / "training_log.csv", log_rows)

        best_val_acc = max(best_val_acc, val_metrics["val_acc"])
        print(
            f"epoch={epoch:02d} "
            f"train_acc={train_metrics['train_acc']:.4f} "
            f"val_acc={val_metrics['val_acc']:.4f} "
            f"train_time={train_metrics['train_time_sec']:.2f}s "
            f"eval_time={val_metrics['eval_time_sec']:.2f}s"
        )

    total_time = time.perf_counter() - total_start
    latency = measure_latency(model, val_loader, device, args.latency_batches)

    final_metrics = {
        "run_name": run_name,
        "args": vars(args),
        "dataset_info": info,
        "device": str(device),
        "num_parameters": count_parameters(model),
        "best_val_acc": best_val_acc,
        "final_epoch": log_rows[-1],
        "total_train_eval_time_sec": total_time,
        "latency": latency,
        "output_dir": str(out_dir),
    }
    save_json(out_dir / "metrics.json", final_metrics)

    if args.save_model:
        torch.save(model.state_dict(), out_dir / "model.pt")

    print("\nFinal summary")
    print("-" * 80)
    print(f"best_val_acc: {best_val_acc:.4f}")
    print(f"final_val_acc: {log_rows[-1]['val_acc']:.4f}")
    print(f"total_train_eval_time_sec: {total_time:.2f}")
    print(f"latency_ms_per_image: {latency['latency_ms_per_image']:.4f}")
    print(f"metrics_json: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
