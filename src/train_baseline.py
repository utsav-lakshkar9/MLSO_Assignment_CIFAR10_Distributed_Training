"""Single-device baseline training for CIFAR-10."""

import argparse
import json
from itertools import islice
from time import perf_counter
from typing import Any

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.dataset import create_train_loader, get_datasets
from src.model import build_model
from src.utils import (
    get_device,
    set_seed,
    synchronize_device,
)


def build_optimizer(
    model: nn.Module,
    config: dict[str, Any],
) -> SGD:
    """Create the configured SGD optimizer."""
    settings = config["training"]

    if settings["optimizer"] != "sgd":
        raise ValueError("Unsupported optimizer.")

    return SGD(
        model.parameters(),
        lr=settings["learning_rate"],
        momentum=settings["momentum"],
        weight_decay=settings["weight_decay"],
    )


def build_scheduler(
    optimizer: SGD,
    config: dict[str, Any],
) -> CosineAnnealingLR:
    """Create the cosine annealing scheduler."""
    settings = config["training"]

    if settings["scheduler"] != "cosine_annealing":
        raise ValueError("Unsupported scheduler.")

    return CosineAnnealingLR(
        optimizer,
        T_max=settings["epochs"],
    )


def build_criterion(
    config: dict[str, Any],
) -> nn.Module:
    """Create the configured classification loss."""
    if config["training"]["loss_function"] != "cross_entropy":
        raise ValueError("Unsupported loss function.")

    return nn.CrossEntropyLoss()


def calculate_epoch_metrics(
    total_loss: torch.Tensor,
    total_correct: torch.Tensor,
    total_samples: int,
    total_batches: int,
    elapsed_time: float,
) -> dict[str, Any]:
    """Calculate sample-weighted epoch performance metrics."""
    if total_samples == 0:
        raise ValueError("No training samples processed.")

    return {
        "loss": total_loss.item() / total_samples,
        "accuracy": (100.0 * total_correct.item() / total_samples),
        "samples": total_samples,
        "batches": total_batches,
        "epoch_time_seconds": elapsed_time,
        "throughput_images_per_second": (total_samples / elapsed_time),
    }


# pylint: disable-next=too-many-arguments
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: SGD,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Train for one epoch and return measured metrics."""
    # The explicit training interface is shared with DDP.
    if max_batches is not None and max_batches <= 0:
        raise ValueError("Maximum batches must be positive.")

    model.train()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.long, device=device)

    total_samples = 0
    total_batches = 0

    synchronize_device(device)
    start_time = perf_counter()

    for images, labels in islice(loader, max_batches):
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.detach() * labels.size(0)
        total_correct += (outputs.detach().argmax(dim=1) == labels).sum()

        total_samples += labels.size(0)
        total_batches += 1

    synchronize_device(device)

    return calculate_epoch_metrics(
        total_loss,
        total_correct,
        total_samples,
        total_batches,
        perf_counter() - start_time,
    )


def run_training(
    config: dict[str, Any],
    *,
    smoke_test: bool = False,
) -> list[dict[str, Any]]:
    """Execute the single-device training workflow."""
    if config["distributed"]["world_size"] != 1:
        raise ValueError("Baseline training requires world size 1.")

    settings = config["training"]

    set_seed(
        config["project"]["seed"],
        deterministic=settings["deterministic"],
    )

    device = get_device(settings["device"])

    print("Training device:", device)

    train_dataset, _ = get_datasets(config)

    loader = create_train_loader(
        train_dataset,
        config,
        device=device,
    )

    model = build_model(config).to(device)

    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    criterion = build_criterion(config)

    epochs = config["smoke_test"]["epochs"] if smoke_test else settings["epochs"]

    max_batches = config["smoke_test"]["max_batches"] if smoke_test else None

    history = []

    for epoch in range(1, epochs + 1):
        metrics = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            device,
            max_batches=max_batches,
        )

        metrics["epoch"] = epoch
        metrics["learning_rate"] = optimizer.param_groups[0]["lr"]
        metrics["device"] = str(device)
        metrics["smoke_test"] = smoke_test

        history.append(metrics)

        scheduler.step()

        print(json.dumps(metrics, indent=2))

    return history


def main() -> None:
    """Parse command-line arguments and run training."""
    parser = argparse.ArgumentParser(description="CIFAR-10 baseline training")

    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    if args.device is not None:
        config["training"]["device"] = args.device

    run_training(
        config,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
