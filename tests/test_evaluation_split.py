"""Tests for validation and test evaluation metric naming."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate_model


@pytest.fixture(name="evaluation_inputs")
def fixture_evaluation_inputs():
    """Provide deterministic synthetic evaluation inputs."""
    images = torch.eye(4)
    labels = torch.arange(4)

    model = nn.Identity()

    loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
        shuffle=False,
    )

    return (
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )


def test_default_test_metrics(evaluation_inputs):
    """Preserve the existing default test metric names."""
    metrics = evaluate_model(*evaluation_inputs)

    assert metrics["test_accuracy"] == 100.0
    assert metrics["test_samples"] == 4
    assert metrics["test_batches"] == 2
    assert metrics["test_loss"] > 0

    assert "validation_loss" not in metrics


def test_validation_metrics(evaluation_inputs):
    """Return validation-specific metric names."""
    metrics = evaluate_model(
        *evaluation_inputs,
        split="validation",
    )

    assert metrics["validation_accuracy"] == 100.0
    assert metrics["validation_samples"] == 4
    assert metrics["validation_batches"] == 2
    assert metrics["validation_loss"] > 0

    assert "test_loss" not in metrics


def test_equivalent_evaluation_results(evaluation_inputs):
    """Changing the split name must not change numerical results."""
    test = evaluate_model(
        *evaluation_inputs,
        split="test",
    )

    validation = evaluate_model(
        *evaluation_inputs,
        split="validation",
    )

    for key in ["loss", "accuracy", "samples", "batches"]:
        assert test[f"test_{key}"] == validation[f"validation_{key}"]


@pytest.mark.parametrize("split", ["test", "validation"])
def test_common_timing_metrics(evaluation_inputs, split):
    """Preserve timing and throughput metric names."""
    metrics = evaluate_model(
        *evaluation_inputs,
        split=split,
    )

    assert metrics["evaluation_time_seconds"] > 0
    assert metrics["inference_throughput_images_per_second"] > 0


@pytest.mark.parametrize("split", ["test", "validation"])
def test_partial_evaluation(evaluation_inputs, split):
    """Support partial evaluation for either dataset split."""
    metrics = evaluate_model(
        *evaluation_inputs,
        split=split,
        max_batches=1,
    )

    assert metrics[f"{split}_samples"] == 2
    assert metrics[f"{split}_batches"] == 1


@pytest.mark.parametrize(
    "split",
    ["train", "val", "", None, "unknown"],
)
def test_invalid_evaluation_split(evaluation_inputs, split):
    """Reject unsupported evaluation split names."""
    with pytest.raises(
        ValueError,
        match="Unsupported evaluation split",
    ):
        evaluate_model(
            *evaluation_inputs,
            split=split,
        )
