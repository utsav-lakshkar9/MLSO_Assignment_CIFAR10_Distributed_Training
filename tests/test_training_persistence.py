"""Integration tests for persistent baseline experiments."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.checkpoint import load_checkpoint
from src.train_baseline import run_training
from tests.helpers import (
    create_experiment_config,
    get_run_directory,
    read_summary,
    run_mock_experiment,
)


@pytest.fixture(name="config")
def fixture_config(tmp_path):
    """Provide an isolated lightweight experiment."""
    config = create_experiment_config(tmp_path)

    config["smoke_test"]["epochs"] = 1
    config["smoke_test"]["max_batches"] = 2

    return config


@pytest.fixture(name="dataset")
def fixture_dataset():
    """Provide synthetic classification data."""
    return TensorDataset(
        torch.randn(16, 3, 32, 32),
        torch.arange(16) % 10,
    )


@pytest.fixture(name="model")
def fixture_model():
    """Provide a lightweight classification model."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 10),
    )


def test_complete_experiment(config, dataset, model):
    """Verify complete experiment artifact persistence."""
    history = run_mock_experiment(config, dataset, model)

    run_directory = get_run_directory(config)

    for filename in (
        "config.yaml",
        "system_info.json",
        "metrics.csv",
        "metrics.json",
        "summary.json",
    ):
        assert (run_directory / filename).is_file()

    persisted_history = json.loads(
        (run_directory / "metrics.json").read_text(encoding="utf-8")
    )

    assert persisted_history == history

    summary = read_summary(run_directory)

    assert summary["status"] == "completed"
    assert summary["epochs_completed"] == 2
    assert summary["final_metrics"] == history[-1]

    assert summary["total_runtime_seconds"] >= (
        history[-1]["cumulative_epoch_time_seconds"]
    )

    assert history[-1]["evaluation_is_partial"] is False


def test_checkpoint_persistence(config, dataset, model):
    """Verify the latest checkpoint matches the final epoch."""
    history = run_mock_experiment(config, dataset, model)

    run_directory = get_run_directory(config)

    checkpoint_path = (
        Path(config["output"]["checkpoint_dir"])
        / "baseline"
        / run_directory.name
        / "latest.pt"
    )

    assert checkpoint_path.is_file()

    checkpoint = load_checkpoint(checkpoint_path)

    assert checkpoint["epoch"] == 2
    assert checkpoint["metrics"] == history[-1]

    assert len(list(checkpoint_path.parent.glob("*.pt"))) == 1


def test_checkpoint_disabled(config, dataset, model):
    """Verify checkpoint persistence can be disabled."""
    config["output"]["save_checkpoint"] = False

    run_mock_experiment(config, dataset, model)

    assert not Path(config["output"]["checkpoint_dir"]).exists()

    summary = read_summary(get_run_directory(config))

    assert summary["status"] == "completed"


def test_smoke_test_persistence(config, dataset, model):
    """Verify partial evaluation and smoke-test metadata."""
    history = run_mock_experiment(
        config,
        dataset,
        model,
        smoke_test=True,
    )

    assert len(history) == 1
    assert history[0]["test_samples"] == 8
    assert history[0]["evaluation_is_partial"] is True

    summary = read_summary(get_run_directory(config))

    assert summary["smoke_test"] is True
    assert summary["epochs_completed"] == 1


def test_failed_experiment(config):
    """Verify failed experiments are finalized."""
    with (
        patch(
            "src.train_baseline.get_datasets",
            side_effect=RuntimeError("Dataset failure"),
        ),
        pytest.raises(
            RuntimeError,
            match="Dataset failure",
        ),
    ):
        run_training(config)

    summary = read_summary(get_run_directory(config))

    assert summary["status"] == "failed"
    assert summary["epochs_completed"] == 0
    assert summary["final_metrics"] is None


def test_interrupted_experiment(config):
    """Verify interrupted experiments are finalized."""
    with (
        patch(
            "src.train_baseline.get_datasets",
            side_effect=KeyboardInterrupt,
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        run_training(config)

    summary = read_summary(get_run_directory(config))

    assert summary["status"] == "interrupted"
    assert summary["epochs_completed"] == 0


@pytest.mark.parametrize(
    "original_error",
    [
        RuntimeError("Training failure"),
        KeyboardInterrupt(),
    ],
)
@pytest.mark.parametrize(
    "finalization_error_type",
    [OSError, ValueError, TypeError, RuntimeError],
)
def test_original_exception_preserved(config, original_error, finalization_error_type):
    """Preserve the original error when finalization also fails."""
    with (
        patch(
            "src.train_baseline.execute_training",
            side_effect=original_error,
        ),
        patch(
            "src.train_baseline.ExperimentLogger.finalize",
            side_effect=finalization_error_type("Finalization failure"),
        ),
        pytest.raises(type(original_error)) as captured,
    ):
        assert captured is not None
        run_training(config)

    assert captured.value is original_error

    assert captured.value.__notes__[-1] == (
        "Experiment finalization failed: Finalization failure"
    )


def test_successful_training_finalization_failure(config):
    """Propagate finalization errors after successful training."""
    with (
        patch(
            "src.train_baseline.execute_training",
            return_value=[],
        ),
        patch(
            "src.train_baseline.ExperimentLogger.finalize",
            side_effect=OSError("Disk unavailable"),
        ),
        pytest.raises(OSError, match="Disk unavailable"),
    ):
        run_training(config)
