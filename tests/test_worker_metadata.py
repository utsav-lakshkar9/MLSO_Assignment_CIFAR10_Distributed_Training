"""Integration tests for effective DataLoader worker metadata."""

import json

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from tests.helpers import (
    create_experiment_config,
    get_run_directory,
    read_summary,
    run_mock_experiment,
)


@pytest.mark.parametrize("setting", ["auto", 0])
def test_effective_worker_metadata(tmp_path, setting):
    """Persist resolved workers in experiment artifacts."""
    config = create_experiment_config(tmp_path)
    config["data"]["num_workers"] = setting

    dataset = TensorDataset(
        torch.zeros(16, 3, 32, 32),
        torch.arange(16) % 10,
    )

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3072, 10),
    )

    history = run_mock_experiment(
        config,
        dataset,
        model,
    )

    for metrics in history:
        assert metrics["train_num_workers"] == 0
        assert metrics["evaluation_num_workers"] == 0

    run_dir = get_run_directory(config)

    persisted = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert persisted == history

    summary = read_summary(run_dir)

    assert summary["final_metrics"]["train_num_workers"] == 0
    assert summary["final_metrics"]["evaluation_num_workers"] == 0

    assert config["data"]["num_workers"] == setting
