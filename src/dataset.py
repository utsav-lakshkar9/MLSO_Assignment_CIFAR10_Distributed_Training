"""CIFAR-10 dataset preparation and data-loading utilities."""

import random
from copy import copy
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms

from src.config import get_local_batch_size, is_validation_fraction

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


def get_test_dataset(
    config: dict[str, Any],
) -> Dataset:
    """Load the official CIFAR-10 test partition independently."""
    data_config = config["data"]

    return datasets.CIFAR10(
        root=data_config["root"],
        train=False,
        download=data_config["download"],
        transform=get_transforms(train=False),
    )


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

    test_dataset = get_test_dataset(config)

    return train_dataset, test_dataset


def seed_worker(_worker_id: int) -> None:
    """Seed Python and NumPy within a DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_num_workers(
    config: dict[str, Any],
    device: torch.device,
) -> int:
    """Resolve the configured DataLoader worker count."""
    setting = config["data"]["num_workers"]

    if setting == "auto":
        return 2 if device.type == "cuda" else 0

    return setting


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
        num_workers=resolve_num_workers(config, device),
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
        num_workers=resolve_num_workers(config, device),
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


def create_stratified_split(
    targets: list[int],
    validation_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Create reproducible, class-balanced dataset partitions."""
    if not is_validation_fraction(validation_fraction):
        raise ValueError("Invalid validation fraction.")

    labels = np.asarray(targets)

    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Targets must be a nonempty one-dimensional sequence.")

    generator = np.random.default_rng(seed)

    train_indices = []
    validation_indices = []

    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)

        generator.shuffle(indices)

        validation_count = int(len(indices) * validation_fraction)

        if not 0 < validation_count < len(indices):
            raise ValueError("Validation fraction produces an empty class partition.")

        validation_indices.extend(indices[:validation_count].tolist())

        train_indices.extend(indices[validation_count:].tolist())

    generator.shuffle(train_indices)
    generator.shuffle(validation_indices)

    return train_indices, validation_indices


def get_train_validation_datasets(
    config: dict[str, Any],
) -> tuple[Subset, Subset]:
    """Create training and validation subsets from CIFAR-10."""
    data_config = config["data"]

    train_dataset = datasets.CIFAR10(
        root=data_config["root"],
        train=True,
        download=data_config["download"],
        transform=get_transforms(train=True),
    )

    validation_dataset = copy(train_dataset)
    validation_dataset.transform = get_transforms(train=False)

    train_indices, validation_indices = create_stratified_split(
        train_dataset.targets,
        data_config.get("validation_fraction", 0.1),
        config["project"]["seed"],
    )

    return (
        Subset(train_dataset, train_indices),
        Subset(validation_dataset, validation_indices),
    )
