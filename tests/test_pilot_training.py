"""Integration tests for validation-based pilot training."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.checkpoint import load_checkpoint
from src.config import load_config, validate_config
from src.train_baseline import main, run_training
from tests.helpers import (
    create_smoke_experiment_config,
    make_dataset,
    mock_model_builder,
)


@pytest.fixture(name="pilot_config")
def fixture_pilot_config(tmp_path):
    """Create an isolated pilot experiment configuration."""
    config = create_smoke_experiment_config(tmp_path)

    config["training"]["pilot"] = True

    return config


@pytest.fixture(name="pilot_loaders")
def fixture_pilot_loaders(monkeypatch):
    """Provide synthetic datasets without accessing the test set."""
    train = make_dataset(16)

    validation = make_dataset(12)

    split_loader = Mock(return_value=(train, validation))

    official_loader = Mock(
        side_effect=AssertionError("Pilot mode must not access the official test set.")
    )

    monkeypatch.setattr(
        "src.train_baseline.get_train_validation_datasets",
        split_loader,
    )

    monkeypatch.setattr(
        "src.train_baseline.get_datasets",
        official_loader,
    )

    mock_model_builder(monkeypatch)

    return split_loader, official_loader


def get_pilot_run_directory(config):
    """Locate the single persisted pilot experiment."""
    directories = list((Path(config["output"]["results_dir"]) / "baseline").iterdir())

    assert len(directories) == 1

    return directories[0]


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "true", "false", [], {}],
)
def test_invalid_pilot_configuration(value):
    """Reject non-Boolean pilot configuration values."""
    config = load_config()
    config["training"]["pilot"] = value

    with pytest.raises(ValueError, match="training.pilot"):
        validate_config(config)


@pytest.mark.parametrize("value", [True, False])
def test_valid_pilot_configuration(value):
    """Accept explicit Boolean pilot settings."""
    config = load_config()
    config["training"]["pilot"] = value

    validate_config(config)


def test_pilot_dataset_isolation(pilot_config, pilot_loaders):
    """Use only training and validation datasets in pilot mode."""
    split_loader, official_loader = pilot_loaders

    history = run_training(pilot_config)

    split_loader.assert_called_once()
    official_loader.assert_not_called()

    assert len(history) == 2

    for metrics in history:
        assert metrics["samples"] == 16
        assert metrics["validation_samples"] == 12
        assert metrics["evaluation_split"] == "validation"
        assert metrics["evaluation_is_partial"] is False


def test_pilot_metric_names(pilot_config, pilot_loaders):
    """Persist validation metrics without misleading test labels."""
    history = run_training(pilot_config)

    pilot_loaders[1].assert_not_called()

    for metrics in history:
        for name in ["loss", "accuracy", "samples", "batches"]:
            assert f"validation_{name}" in metrics
            assert f"test_{name}" not in metrics

        assert metrics["evaluation_time_seconds"] > 0
        assert metrics["cumulative_evaluation_time_seconds"] > 0


def test_pilot_smoke_evaluation(pilot_config, pilot_loaders):
    """Identify partial validation during pilot smoke testing."""
    history = run_training(
        pilot_config,
        smoke_test=True,
    )

    pilot_loaders[1].assert_not_called()

    assert len(history) == 1

    metrics = history[0]

    assert metrics["samples"] == 8
    assert metrics["validation_samples"] == 8
    assert metrics["validation_batches"] == 2
    assert metrics["evaluation_is_partial"] is True
    assert metrics["evaluation_split"] == "validation"
    assert metrics["smoke_test"] is True


def test_pilot_artifact_persistence(pilot_config, pilot_loaders):
    """Record pilot mode and validation metrics in run artifacts."""
    history = run_training(pilot_config)

    pilot_loaders[1].assert_not_called()

    run_dir = get_pilot_run_directory(pilot_config)

    saved_config = yaml.safe_load((run_dir / "config.yaml").read_text())

    summary = json.loads((run_dir / "summary.json").read_text())

    saved_history = json.loads((run_dir / "metrics.json").read_text())

    assert saved_config["training"]["pilot"] is True
    assert summary["status"] == "completed"
    assert summary["epochs_completed"] == 2
    assert saved_history == history
    assert summary["final_metrics"] == history[-1]


def test_pilot_checkpoint(pilot_config, pilot_loaders):
    """Preserve validation metrics in the final checkpoint."""
    history = run_training(pilot_config)

    pilot_loaders[1].assert_not_called()

    run_dir = get_pilot_run_directory(pilot_config)

    checkpoint_path = (
        Path(pilot_config["output"]["checkpoint_dir"])
        / "baseline"
        / run_dir.name
        / "latest.pt"
    )

    checkpoint = load_checkpoint(checkpoint_path)

    assert checkpoint["epoch"] == 2
    assert checkpoint["metrics"] == history[-1]
    assert checkpoint["metrics"]["evaluation_split"] == "validation"


def test_pilot_cli(monkeypatch):
    """Enable pilot mode through the command-line interface."""
    runner = Mock()

    monkeypatch.setattr(
        "src.train_baseline.run_training",
        runner,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_baseline.py",
            "--device",
            "cpu",
            "--pilot",
            "--smoke-test",
        ],
    )

    main()

    runner.assert_called_once()

    config = runner.call_args.args[0]

    assert config["training"]["pilot"] is True
    assert config["training"]["device"] == "cpu"
    assert runner.call_args.kwargs["smoke_test"] is True
