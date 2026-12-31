"""Shared training and evaluation metrics."""

import math
from time import perf_counter
from typing import Any

import torch

from src.utils import synchronize_device


def calculate_epoch_metrics(
    total_loss: torch.Tensor,
    total_correct: torch.Tensor,
    total_samples: int,
    total_batches: int,
    elapsed_time: float,
) -> dict[str, Any]:
    """Calculate and validate sample-weighted epoch metrics."""
    if total_samples <= 0:
        raise ValueError("No training samples processed.")

    if total_batches <= 0:
        raise ValueError("No batches processed.")

    if not math.isfinite(elapsed_time) or elapsed_time <= 0:
        raise ValueError("Elapsed time must be positive and finite.")

    loss = total_loss.item() / total_samples
    correct = total_correct.item()

    if not math.isfinite(loss) or loss < 0:
        raise ValueError("Epoch loss must be nonnegative and finite.")

    if not 0 <= correct <= total_samples:
        raise ValueError("Correct prediction count is invalid.")

    throughput = total_samples / elapsed_time

    if not math.isfinite(throughput) or throughput <= 0:
        raise ValueError("Throughput must be positive and finite.")

    return {
        "loss": loss,
        "accuracy": 100.0 * correct / total_samples,
        "samples": total_samples,
        "batches": total_batches,
        "epoch_time_seconds": elapsed_time,
        "throughput_images_per_second": throughput,
    }


class EpochMetrics:
    """Accumulate classification metrics and measure epoch time."""

    def __init__(self, device: torch.device):
        """Initialize metric accumulators on the selected device."""
        self.device = device
        self.total_loss = torch.zeros((), device=device)
        self.total_correct = torch.zeros((), dtype=torch.long, device=device)
        self.total_samples = 0
        self.total_batches = 0

        synchronize_device(device)
        self.start_time = perf_counter()

    def update(
        self,
        loss: torch.Tensor,
        outputs: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        """Accumulate detached batch metrics."""
        batch_size = labels.size(0)

        self.total_loss += loss.detach() * batch_size

        self.total_correct += (outputs.detach().argmax(dim=1) == labels).sum()

        self.total_samples += batch_size
        self.total_batches += 1

    def finalize(self) -> dict[str, Any]:
        """Synchronize the device and calculate final metrics."""
        synchronize_device(self.device)

        return calculate_epoch_metrics(
            self.total_loss,
            self.total_correct,
            self.total_samples,
            self.total_batches,
            perf_counter() - self.start_time,
        )


def move_batch_to_device(
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transfer a classification batch to the selected device."""
    non_blocking = device.type == "cuda"

    return (
        images.to(device, non_blocking=non_blocking),
        labels.to(device, non_blocking=non_blocking),
    )
