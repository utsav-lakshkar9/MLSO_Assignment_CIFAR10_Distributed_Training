"""Tests for runtime experiment configuration validation."""

from unittest.mock import patch

import pytest

from src.config import load_config
from src.train_baseline import run_training


@pytest.fixture(name="runtime_config")
def fixture_runtime_config(tmp_path):
    """Provide an isolated experiment configuration."""
    config = load_config()

    config["output"]["results_dir"] = str(tmp_path / "results")

    config["output"]["checkpoint_dir"] = str(tmp_path / "checkpoints")

    return config


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("training", "learning_rate", float("nan")),
        ("training", "learning_rate", float("inf")),
        ("training", "epochs", 0),
        ("training", "global_batch_size", 0),
        ("training", "momentum", -0.1),
        ("training", "device", "invalid"),
        ("data", "num_workers", -1),
        ("model", "name", "invalid"),
        ("distributed", "world_size", 0),
        ("distributed", "backend", "invalid"),
        ("smoke_test", "epochs", 0),
        ("smoke_test", "max_batches", 0),
        ("output", "save_checkpoint", "yes"),
    ],
)
def test_invalid_runtime_configuration(runtime_config, section, key, value):
    """Reject invalid modifications before initialization."""
    runtime_config[section][key] = value

    with (
        patch("src.train_baseline.ExperimentLogger") as logger,
        patch("src.train_baseline.BaselineTrainer") as trainer,
        pytest.raises(ValueError),
    ):
        run_training(
            runtime_config,
            smoke_test=True,
        )

    logger.assert_not_called()
    trainer.assert_not_called()


def test_invalid_runtime_creates_no_artifacts(runtime_config, tmp_path):
    """Prevent artifact creation for invalid configurations."""
    runtime_config["training"]["learning_rate"] = float("nan")

    with pytest.raises(ValueError, match="Learning rate"):
        run_training(runtime_config, smoke_test=True)

    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "checkpoints").exists()


def test_baseline_rejects_distributed_configuration(runtime_config, tmp_path):
    """Reject valid DDP configurations at the baseline entry."""
    runtime_config["distributed"]["world_size"] = 2

    with pytest.raises(ValueError, match="world size 1"):
        run_training(runtime_config)

    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "checkpoints").exists()
