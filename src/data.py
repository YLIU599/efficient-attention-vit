from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    image_size: int
    in_channels: int
    num_classes: int
    train_size: int
    val_size: int


def _make_subset(dataset: Dataset, limit: Optional[int], seed: int) -> Dataset:
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit].tolist()
    return Subset(dataset, indices)


def get_dataloaders(
    dataset_name: str,
    data_dir: str | Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    limit_train: Optional[int] = None,
    limit_val: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DatasetInfo]:
    """Build train/test dataloaders.

    For this course project, the test split is used as a validation split because
    MNIST and CIFAR-10 do not ship with a separate validation set in torchvision.
    """
    dataset_name = dataset_name.lower()
    data_dir = Path(data_dir)

    if dataset_name == "mnist":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        transform_val = transform_train
        train_ds = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform_train)
        val_ds = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform_val)
        info = DatasetInfo(
            name="mnist",
            image_size=28,
            in_channels=1,
            num_classes=10,
            train_size=len(train_ds),
            val_size=len(val_ds),
        )
    elif dataset_name in {"cifar10", "cifar100"}:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        if dataset_name == "cifar10":
            train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
            val_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_val)
            num_classes = 10
        else:
            train_ds = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform_train)
            val_ds = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform_val)
            num_classes = 100
        info = DatasetInfo(
            name=dataset_name,
            image_size=32,
            in_channels=3,
            num_classes=num_classes,
            train_size=len(train_ds),
            val_size=len(val_ds),
        )
    elif dataset_name == "fashionmnist":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ])
        transform_val = transform_train
        train_ds = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transform_train)
        val_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=transform_val)
        info = DatasetInfo(
            name="fashionmnist",
            image_size=28,
            in_channels=1,
            num_classes=10,
            train_size=len(train_ds),
            val_size=len(val_ds),
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Use mnist, fashionmnist, cifar10, or cifar100.")

    train_ds = _make_subset(train_ds, limit_train, seed)
    val_ds = _make_subset(val_ds, limit_val, seed + 1)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, info
