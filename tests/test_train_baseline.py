"""Unit tests for baseline training utilities."""

import runpy
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.metrics import calculate_epoch_metrics
from src.train_baseline import (
    add_cumulative_times,
    build_criterion,
    build_optimizer,
    build_scheduler,
    main,
    run_training,
    train_one_epoch,
)


@pytest.fixture(name="config")
def fixture_config(tmp_path):
    """Provide an isolated lightweight training configuration."""
    settings = load_config()
    settings["data"]["num_workers"] = 0
    settings["training"]["global_batch_size"] = 4
    settings["training"]["device"] = "cpu"
    settings["training"]["epochs"] = 2
    settings["smoke_test"]["max_batches"] = 2

    settings["output"]["results_dir"] = str(tmp_path / "results")

    settings["output"]["checkpoint_dir"] = str(tmp_path / "checkpoints")

    return settings


@pytest.fixture(name="model")
def fixture_model():
    """Provide a lightweight classification model."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 10),
    )


@pytest.fixture(name="loader")
def fixture_loader():
    """Provide synthetic classification batches."""
    dataset = TensorDataset(
        torch.randn(16, 3, 32, 32),
        torch.arange(16) % 10,
    )

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )


def test_optimizer(config, model):
    """Verify SGD optimizer settings."""
    optimizer = build_optimizer(model, config)

    assert isinstance(optimizer, SGD)

    group = optimizer.param_groups[0]

    assert group["lr"] == 0.1
    assert group["momentum"] == 0.9
    assert group["weight_decay"] == 0.0005


def test_invalid_optimizer(config, model):
    """Reject unsupported optimizers."""
    config["training"]["optimizer"] = "invalid"

    with pytest.raises(ValueError, match="Unsupported optimizer"):
        build_optimizer(model, config)


def test_scheduler(config, model):
    """Verify cosine annealing configuration."""
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    assert isinstance(scheduler, CosineAnnealingLR)
    assert scheduler.T_max == 2

    optimizer.step()
    scheduler.step()

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_invalid_scheduler(config, model):
    """Reject unsupported schedulers."""
    config["training"]["scheduler"] = "invalid"

    optimizer = build_optimizer(model, config)

    with pytest.raises(ValueError, match="Unsupported scheduler"):
        build_scheduler(optimizer, config)


def test_criterion(config):
    """Verify cross-entropy loss selection."""
    assert isinstance(
        build_criterion(config),
        nn.CrossEntropyLoss,
    )


def test_invalid_criterion(config):
    """Reject unsupported loss functions."""
    config["training"]["loss_function"] = "invalid"

    with pytest.raises(ValueError, match="Unsupported loss"):
        build_criterion(config)


def test_complete_epoch(config, model, loader):
    """Verify metrics for a complete training epoch."""
    metrics = train_one_epoch(
        model,
        loader,
        build_optimizer(model, config),
        build_criterion(config),
        torch.device("cpu"),
    )

    assert metrics["samples"] == 16
    assert metrics["batches"] == 4
    assert metrics["loss"] >= 0
    assert 0 <= metrics["accuracy"] <= 100
    assert metrics["epoch_time_seconds"] > 0
    assert metrics["throughput_images_per_second"] > 0

    assert metrics["throughput_images_per_second"] == pytest.approx(
        16 / metrics["epoch_time_seconds"]
    )


def test_parameter_updates(config, model, loader):
    """Verify training updates model parameters."""
    original = [parameter.detach().clone() for parameter in model.parameters()]

    train_one_epoch(
        model,
        loader,
        build_optimizer(model, config),
        build_criterion(config),
        torch.device("cpu"),
    )

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            original,
            model.parameters(),
            strict=True,
        )
    )


def test_limited_batches(config, model, loader):
    """Verify smoke-test batch limits."""
    metrics = train_one_epoch(
        model,
        loader,
        build_optimizer(model, config),
        build_criterion(config),
        torch.device("cpu"),
        max_batches=2,
    )

    assert metrics["samples"] == 8
    assert metrics["batches"] == 2


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_batch_limit(config, model, loader, limit):
    """Reject non-positive batch limits."""
    with pytest.raises(ValueError, match="Maximum batches"):
        train_one_epoch(
            model,
            loader,
            build_optimizer(model, config),
            build_criterion(config),
            torch.device("cpu"),
            max_batches=limit,
        )


def test_empty_loader(config, model, empty_loader):
    """Reject epochs without training samples."""
    with pytest.raises(ValueError, match="No training samples"):
        train_one_epoch(
            model,
            empty_loader,
            build_optimizer(model, config),
            build_criterion(config),
            torch.device("cpu"),
        )


@pytest.mark.parametrize("smoke_test", [True, False])
def test_training_workflow(config, model, loader, smoke_test):
    """Verify complete and smoke-test training workflows."""
    with (
        patch(
            "src.train_baseline.get_datasets",
            return_value=(loader.dataset, loader.dataset),
        ),
        patch(
            "src.train_baseline.build_model",
            return_value=model,
        ),
    ):
        history = run_training(
            config,
            smoke_test=smoke_test,
        )

    expected_epochs = 1 if smoke_test else 2
    expected_samples = 8 if smoke_test else 16

    assert len(history) == expected_epochs

    for metrics in history:
        assert metrics["samples"] == expected_samples
        assert metrics["test_samples"] == expected_samples
        assert metrics["device"] == "cpu"
        assert metrics["smoke_test"] is smoke_test
        assert 0 <= metrics["test_accuracy"] <= 100
        assert metrics["test_loss"] >= 0
        assert metrics["evaluation_time_seconds"] > 0

    assert history[0]["learning_rate"] == 0.1

    if not smoke_test:
        assert history[1]["learning_rate"] == pytest.approx(0.05)


def test_invalid_world_size(config):
    """Prevent distributed execution through the baseline."""
    config["distributed"]["world_size"] = 2

    with pytest.raises(ValueError, match="world size 1"):
        run_training(config)


def test_exact_epoch_metrics():
    """Verify exact sample-weighted metric calculations."""
    metrics = calculate_epoch_metrics(
        total_loss=torch.tensor(20.0),
        total_correct=torch.tensor(6),
        total_samples=10,
        total_batches=2,
        elapsed_time=5.0,
    )

    assert metrics["loss"] == pytest.approx(2.0)
    assert metrics["accuracy"] == pytest.approx(60.0)
    assert metrics["samples"] == 10
    assert metrics["batches"] == 2
    assert metrics["epoch_time_seconds"] == 5.0
    assert metrics["throughput_images_per_second"] == pytest.approx(2.0)


def test_cli_default_arguments(monkeypatch):
    """Verify default command-line configuration."""
    monkeypatch.setattr(
        "sys.argv",
        ["train_baseline"],
    )

    with patch("src.train_baseline.run_training") as mocked_training:
        main()

    args, kwargs = mocked_training.call_args

    assert args[0]["training"]["device"] == "auto"
    assert kwargs["smoke_test"] is False


def test_cli_device_override(monkeypatch):
    """Verify device override and smoke-test arguments."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_baseline",
            "--device",
            "cpu",
            "--smoke-test",
        ],
    )

    with patch("src.train_baseline.run_training") as mocked_training:
        main()

    args, kwargs = mocked_training.call_args

    assert args[0]["training"]["device"] == "cpu"
    assert kwargs["smoke_test"] is True


def test_cli_custom_config(monkeypatch, tmp_path):
    """Verify loading a custom configuration path."""
    custom_config = tmp_path / "custom.yaml"

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_baseline",
            "--config",
            str(custom_config),
        ],
    )

    with (
        patch(
            "src.train_baseline.load_config",
            return_value=load_config(),
        ) as mocked_config,
        patch("src.train_baseline.run_training"),
    ):
        main()

    mocked_config.assert_called_once_with(str(custom_config))


def test_module_entry_point(monkeypatch):
    """Verify the executable module entry point."""
    monkeypatch.setattr(
        "sys.argv",
        ["train_baseline", "--help"],
    )

    monkeypatch.delitem(
        sys.modules,
        "src.train_baseline",
        raising=False,
    )

    with pytest.raises(SystemExit) as error:
        runpy.run_module(
            "src.train_baseline",
            run_name="__main__",
        )

    assert error.value.code == 0


def test_cumulative_times_first_epoch():
    """Verify cumulative timing for the first epoch."""
    metrics = {
        "epoch_time_seconds": 10.0,
        "evaluation_time_seconds": 2.0,
    }

    add_cumulative_times(metrics, [])

    assert metrics["cumulative_training_time_seconds"] == 10.0

    assert metrics["cumulative_evaluation_time_seconds"] == 2.0

    assert metrics["cumulative_epoch_time_seconds"] == 12.0


def test_cumulative_times_multiple_epochs():
    """Verify cumulative timing across multiple epochs."""
    history = [
        {
            "cumulative_training_time_seconds": 10.0,
            "cumulative_evaluation_time_seconds": 2.0,
            "cumulative_epoch_time_seconds": 12.0,
        }
    ]

    metrics = {
        "epoch_time_seconds": 8.0,
        "evaluation_time_seconds": 3.0,
    }

    add_cumulative_times(metrics, history)

    assert metrics["cumulative_training_time_seconds"] == 18.0

    assert metrics["cumulative_evaluation_time_seconds"] == 5.0

    assert metrics["cumulative_epoch_time_seconds"] == 23.0
