"""Unit tests for shared classification metrics."""

import pytest
import torch

from src.metrics import EpochMetrics, move_batch_to_device


def test_accumulator_initialization():
    """Verify initial accumulator state."""
    accumulator = EpochMetrics(torch.device("cpu"))

    assert accumulator.total_loss.item() == 0
    assert accumulator.total_correct.item() == 0
    assert accumulator.total_samples == 0
    assert accumulator.total_batches == 0


def test_accumulator_single_batch():
    """Verify metric accumulation for one batch."""
    accumulator = EpochMetrics(torch.device("cpu"))

    accumulator.update(
        torch.tensor(0.5),
        torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        torch.tensor([0, 1]),
    )

    metrics = accumulator.finalize()

    assert metrics["loss"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(100.0)
    assert metrics["samples"] == 2
    assert metrics["batches"] == 1
    assert metrics["epoch_time_seconds"] > 0


def test_accumulator_multiple_batches():
    """Verify sample-weighted metrics across unequal batches."""
    accumulator = EpochMetrics(torch.device("cpu"))

    accumulator.update(
        torch.tensor(0.5),
        torch.tensor([[3.0, 0.0], [0.0, 3.0]]),
        torch.tensor([0, 1]),
    )

    accumulator.update(
        torch.tensor(2.0),
        torch.tensor([[3.0, 0.0]]),
        torch.tensor([1]),
    )

    metrics = accumulator.finalize()

    assert metrics["loss"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(200.0 / 3)
    assert metrics["samples"] == 3
    assert metrics["batches"] == 2

    assert metrics["throughput_images_per_second"] == pytest.approx(
        3 / metrics["epoch_time_seconds"]
    )


def test_accumulator_detaches_gradients():
    """Verify metrics do not retain computation graphs."""
    accumulator = EpochMetrics(torch.device("cpu"))

    loss = torch.tensor(0.5, requires_grad=True)

    outputs = torch.tensor(
        [[3.0, 0.0]],
        requires_grad=True,
    )

    accumulator.update(
        loss,
        outputs,
        torch.tensor([0]),
    )

    assert not accumulator.total_loss.requires_grad
    assert accumulator.total_loss.grad_fn is None
    assert not accumulator.total_correct.requires_grad


def test_empty_accumulator():
    """Reject finalization without processed samples."""
    accumulator = EpochMetrics(torch.device("cpu"))

    with pytest.raises(
        ValueError,
        match="No training samples",
    ):
        accumulator.finalize()


def test_move_batch_to_cpu():
    """Verify device transfer preserves tensors."""
    images = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([0, 1])

    moved_images, moved_labels = move_batch_to_device(
        images,
        labels,
        torch.device("cpu"),
    )

    assert moved_images.device.type == "cpu"
    assert moved_labels.device.type == "cpu"
    assert torch.equal(images, moved_images)
    assert torch.equal(labels, moved_labels)
