"""Unit tests for CIFAR-10 model evaluation."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate_model


@pytest.fixture(name="model")
def fixture_model():
    """Provide a lightweight classification model."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 10),
    )


@pytest.fixture(name="loader")
def fixture_loader():
    """Provide synthetic evaluation samples."""
    dataset = TensorDataset(
        torch.randn(10, 3, 32, 32),
        torch.arange(10),
    )

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )


def test_complete_evaluation(model, loader):
    """Verify metrics for complete evaluation."""
    metrics = evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert metrics["test_samples"] == 10
    assert metrics["test_batches"] == 3
    assert metrics["test_loss"] >= 0
    assert 0 <= metrics["test_accuracy"] <= 100
    assert metrics["evaluation_time_seconds"] > 0

    assert metrics["inference_throughput_images_per_second"] == pytest.approx(
        10 / metrics["evaluation_time_seconds"]
    )


def test_limited_evaluation(model, loader):
    """Verify evaluation batch limits."""
    metrics = evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
        max_batches=2,
    )

    assert metrics["test_samples"] == 8
    assert metrics["test_batches"] == 2


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_batch_limit(model, loader, limit):
    """Reject invalid evaluation batch limits."""
    with pytest.raises(
        ValueError,
        match="Maximum batches",
    ):
        evaluate_model(
            model,
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
            max_batches=limit,
        )


def test_empty_loader(model, empty_loader):
    """Reject evaluation without samples."""
    with pytest.raises(ValueError, match="No training samples processed"):
        evaluate_model(
            model,
            empty_loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )


def test_evaluation_mode(model, loader):
    """Verify the model switches to evaluation mode."""
    model.train()

    evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert not model.training


def test_parameters_unchanged(model, loader):
    """Verify evaluation does not update parameters."""
    original = [parameter.detach().clone() for parameter in model.parameters()]

    evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    for before, after in zip(
        original,
        model.parameters(),
        strict=True,
    ):
        assert torch.equal(before, after)


def test_no_gradients(model, loader):
    """Verify evaluation does not generate gradients."""
    evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert all(parameter.grad is None for parameter in model.parameters())


def test_inference_mode(model, loader):
    """Verify gradients are disabled during forward passes."""
    observed = []

    def check_inference(_module, _inputs):
        """Record inference-mode state."""
        observed.append(
            (
                torch.is_inference_mode_enabled(),
                torch.is_grad_enabled(),
            )
        )

    handle = model.register_forward_pre_hook(check_inference)

    try:
        evaluate_model(
            model,
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )
    finally:
        handle.remove()

    assert observed == [(True, False)] * 3


def test_batchnorm_statistics_unchanged(loader):
    """Verify BatchNorm running statistics remain unchanged."""
    batchnorm = nn.BatchNorm2d(3)

    model = nn.Sequential(
        batchnorm,
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 10),
    )

    mean_before = batchnorm.running_mean.clone()
    variance_before = batchnorm.running_var.clone()
    batches_before = batchnorm.num_batches_tracked.clone()

    evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
    )

    assert torch.equal(
        mean_before,
        batchnorm.running_mean,
    )

    assert torch.equal(
        variance_before,
        batchnorm.running_var,
    )

    assert torch.equal(
        batches_before,
        batchnorm.num_batches_tracked,
    )


def test_exact_accuracy_and_loss():
    """Verify exact accuracy and sample-weighted loss."""
    logits = torch.tensor(
        [
            [3.0, 0.0],
            [0.0, 3.0],
            [3.0, 0.0],
            [0.0, 3.0],
            [3.0, 0.0],
        ]
    )

    labels = torch.tensor([0, 1, 1, 1, 0])

    loader = DataLoader(
        TensorDataset(logits, labels),
        batch_size=2,
    )

    criterion = nn.CrossEntropyLoss()

    metrics = evaluate_model(
        nn.Identity(),
        loader,
        criterion,
        torch.device("cpu"),
    )

    assert metrics["test_accuracy"] == pytest.approx(80.0)
    assert metrics["test_samples"] == 5
    assert metrics["test_batches"] == 3

    assert metrics["test_loss"] == pytest.approx(criterion(logits, labels).item())
