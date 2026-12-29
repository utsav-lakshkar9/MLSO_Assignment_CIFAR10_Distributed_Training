"""CIFAR-10 dataset preparation and data-loading utilities."""

import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms

from src.config import get_local_batch_size

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def get_transforms(train: bool = True) -> transforms.Compose:
    """Build training or evaluation transformations."""
    operations = []

    if train:
        operations.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )

    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                CIFAR10_MEAN,
                CIFAR10_STD,
            ),
        ]
    )

    return transforms.Compose(operations)


def get_datasets(
    config: dict[str, Any],
) -> tuple[Dataset, Dataset]:
    """Load the official CIFAR-10 training and test splits."""
    data_config = config["data"]

    train_dataset = datasets.CIFAR10(
        root=data_config["root"],
        train=True,
        download=data_config["download"],
        transform=get_transforms(train=True),
    )

    test_dataset = datasets.CIFAR10(
        root=data_config["root"],
        train=False,
        download=data_config["download"],
        transform=get_transforms(train=False),
    )

    return train_dataset, test_dataset


def seed_worker(_worker_id: int) -> None:
    """Seed Python and NumPy within a DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_train_loader(
    dataset: Dataset,
    config: dict[str, Any],
    *,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> DataLoader:
    """Create a baseline or distributed training loader."""
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError("Invalid rank or world size.")

    data_config = config["data"]
    training_config = config["training"]
    seed = config["project"]["seed"]

    batch_size = get_local_batch_size(
        training_config["global_batch_size"],
        world_size,
    )

    sampler = None

    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )

    generator = torch.Generator()
    generator.manual_seed(seed + rank)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=data_config["num_workers"],
        pin_memory=(data_config["pin_memory"] and device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def create_test_loader(
    dataset: Dataset,
    config: dict[str, Any],
    *,
    device: torch.device,
) -> DataLoader:
    """Create a complete, non-shuffled evaluation loader."""
    data_config = config["data"]

    return DataLoader(
        dataset,
        batch_size=config["training"]["global_batch_size"],
        shuffle=False,
        num_workers=data_config["num_workers"],
        pin_memory=(data_config["pin_memory"] and device.type == "cuda"),
        drop_last=False,
    )


def get_dataset_statistics(
    dataset: Dataset,
) -> dict[str, Any]:
    """Summarize CIFAR-10 class distribution."""
    labels = np.asarray(dataset.targets, dtype=np.int64)

    counts = np.bincount(
        labels,
        minlength=len(CIFAR10_CLASSES),
    )

    return {
        "total_samples": len(dataset),
        "num_classes": len(CIFAR10_CLASSES),
        "image_shape": [3, 32, 32],
        "class_distribution": {
            name: int(count)
            for name, count in zip(
                CIFAR10_CLASSES,
                counts,
                strict=True,
            )
        },
    }
