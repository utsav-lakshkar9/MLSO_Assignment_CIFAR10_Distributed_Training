"""Reusable utilities for baseline experiment integration tests."""

import json
from pathlib import Path
from unittest.mock import patch

from src.config import load_config
from src.train_baseline import run_training


def create_experiment_config(tmp_path):
    """Create an isolated lightweight CPU experiment configuration."""
    config = load_config()

    config["training"]["device"] = "cpu"
    config["training"]["epochs"] = 2
    config["training"]["global_batch_size"] = 4
    config["data"]["num_workers"] = 0

    config["output"]["results_dir"] = str(tmp_path / "results")

    config["output"]["checkpoint_dir"] = str(tmp_path / "checkpoints")

    config["output"]["save_checkpoint"] = True

    return config


def get_run_directory(config):
    """Locate the single baseline experiment directory."""
    directory = Path(config["output"]["results_dir"]) / "baseline"

    runs = list(directory.iterdir())

    assert len(runs) == 1

    return runs[0]


def read_summary(run_directory):
    """Read the persisted experiment summary."""
    return json.loads((run_directory / "summary.json").read_text(encoding="utf-8"))


def run_mock_experiment(
    config,
    dataset,
    model,
    *,
    smoke_test=False,
):
    """Execute training with lightweight test resources."""
    with (
        patch(
            "src.train_baseline.get_datasets",
            return_value=(dataset, dataset),
        ),
        patch(
            "src.train_baseline.build_model",
            return_value=model,
        ),
    ):
        return run_training(
            config,
            smoke_test=smoke_test,
        )
