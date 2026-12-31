"""Regression tests for numerical stability and metric validation."""

import pytest
import torch

from src.metrics import calculate_epoch_metrics


@pytest.mark.parametrize(
    "loss",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1.0,
    ],
)
def test_invalid_epoch_loss(loss):
    """Reject non-finite and negative classification losses."""
    with pytest.raises(ValueError, match="Epoch loss"):
        calculate_epoch_metrics(
            torch.tensor(loss),
            torch.tensor(5),
            10,
            2,
            1.0,
        )


@pytest.mark.parametrize(
    "elapsed_time",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_elapsed_time(elapsed_time):
    """Reject invalid epoch durations."""
    with pytest.raises(ValueError, match="Elapsed time"):
        calculate_epoch_metrics(
            torch.tensor(20.0),
            torch.tensor(5),
            10,
            2,
            elapsed_time,
        )


@pytest.mark.parametrize("correct", [-1, 11])
def test_invalid_correct_predictions(correct):
    """Reject impossible correct prediction counts."""
    with pytest.raises(
        ValueError,
        match="Correct prediction count",
    ):
        calculate_epoch_metrics(
            torch.tensor(20.0),
            torch.tensor(correct),
            10,
            2,
            1.0,
        )


@pytest.mark.parametrize("samples", [0, -1])
def test_invalid_sample_count(samples):
    """Reject empty and negative sample counts."""
    with pytest.raises(
        ValueError,
        match="No training samples",
    ):
        calculate_epoch_metrics(
            torch.tensor(20.0),
            torch.tensor(0),
            samples,
            2,
            1.0,
        )


@pytest.mark.parametrize("batches", [0, -1])
def test_invalid_batch_count(batches):
    """Reject empty and negative batch counts."""
    with pytest.raises(
        ValueError,
        match="No batches processed",
    ):
        calculate_epoch_metrics(
            torch.tensor(20.0),
            torch.tensor(5),
            10,
            batches,
            1.0,
        )


def test_nonfinite_throughput():
    """Reject throughput overflow."""
    with pytest.raises(ValueError, match="Throughput"):
        calculate_epoch_metrics(
            torch.tensor(20.0),
            torch.tensor(5),
            10,
            2,
            1e-320,
        )


@pytest.mark.parametrize(
    ("loss", "correct", "expected_accuracy"),
    [
        (0.0, 10, 100.0),
        (20.0, 0, 0.0),
        (20.0, 5, 50.0),
        (8000.0, 1, 10.0),
    ],
)
def test_valid_metric_boundaries(loss, correct, expected_accuracy):
    """Accept valid boundary values and large finite losses."""
    metrics = calculate_epoch_metrics(
        torch.tensor(loss),
        torch.tensor(correct),
        10,
        2,
        2.0,
    )

    assert metrics["loss"] == pytest.approx(loss / 10)
    assert metrics["accuracy"] == expected_accuracy
    assert metrics["samples"] == 10
    assert metrics["batches"] == 2
    assert metrics["epoch_time_seconds"] == 2.0
    assert metrics["throughput_images_per_second"] == 5.0
