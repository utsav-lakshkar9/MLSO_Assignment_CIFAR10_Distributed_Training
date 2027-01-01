"""Model evaluation utilities for CIFAR-10."""

from itertools import islice
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.metrics import EpochMetrics, move_batch_to_device


@torch.inference_mode()
# pylint: disable-next=too-many-arguments
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_batches: int | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Evaluate classification accuracy and inference performance."""
    if max_batches is not None and max_batches <= 0:
        raise ValueError("Maximum batches must be positive.")

    if split not in {"test", "validation"}:
        raise ValueError("Unsupported evaluation split.")

    model.eval()

    accumulator = EpochMetrics(device)

    for images, labels in islice(loader, max_batches):
        images, labels = move_batch_to_device(images, labels, device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        accumulator.update(loss, outputs, labels)

    metrics = accumulator.finalize()

    return {
        f"{split}_loss": metrics["loss"],
        f"{split}_accuracy": metrics["accuracy"],
        f"{split}_samples": metrics["samples"],
        f"{split}_batches": metrics["batches"],
        "evaluation_time_seconds": metrics["epoch_time_seconds"],
        "inference_throughput_images_per_second": metrics[
            "throughput_images_per_second"
        ],
    }
