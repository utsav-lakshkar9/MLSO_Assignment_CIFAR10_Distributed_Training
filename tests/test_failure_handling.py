"""Integration tests for numerical experiment failures."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.checkpoint import load_checkpoint, save_checkpoint
from tests.helpers import (
    create_experiment_config,
    get_run_directory,
    read_summary,
    run_mock_experiment,
)


@pytest.fixture(name="failure_config")
def fixture_failure_config(tmp_path):
    """Provide an isolated CPU experiment configuration."""
    return create_experiment_config(tmp_path)


class ControlledFailureModel(nn.Module):
    """Produce non-finite outputs at a controlled forward pass."""

    def __init__(self, fail_at):
        super().__init__()

        self.classifier = nn.Linear(3 * 32 * 32, 10)
        self.forward_calls = 0
        self.fail_at = fail_at

    def forward(self, images):
        """Return valid logits until the configured failure."""
        self.forward_calls += 1

        logits = self.classifier(images.flatten(start_dim=1))

        if self.forward_calls == self.fail_at:
            return logits * float("nan")

        return logits


def execute_failing_experiment(config, fail_at):
    """Execute a synthetic experiment with numerical failure."""
    dataset = TensorDataset(
        torch.zeros(8, 3, 32, 32),
        torch.arange(8) % 10,
    )

    model = ControlledFailureModel(fail_at)

    with pytest.raises(ValueError, match="Epoch loss"):
        run_mock_experiment(config, dataset, model)

    return get_run_directory(config)


def read_failure_summary(run_dir):
    """Read the persisted failure summary."""
    summary = read_summary(run_dir)

    assert summary["status"] == "failed"

    return summary


@pytest.mark.parametrize("fail_at", [1, 3])
def test_first_epoch_numerical_failure(failure_config, fail_at):
    """Reject numerical failures before any epoch is persisted."""
    run_dir = execute_failing_experiment(failure_config, fail_at)

    summary = read_failure_summary(run_dir)

    assert summary["epochs_completed"] == 0
    assert summary["final_metrics"] is None

    assert not (run_dir / "metrics.json").exists()
    assert not (run_dir / "metrics.csv").exists()

    assert not Path(failure_config["output"]["checkpoint_dir"]).exists()


@pytest.mark.parametrize("fail_at", [5, 7])
def test_second_epoch_numerical_failure(failure_config, fail_at):
    """Preserve the completed epoch after numerical failure."""
    run_dir = execute_failing_experiment(failure_config, fail_at)

    summary = read_failure_summary(run_dir)

    history = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert summary["epochs_completed"] == 1
    assert len(history) == 1
    assert history[0]["epoch"] == 1
    assert summary["final_metrics"] == history[0]

    checkpoint_path = (
        Path(failure_config["output"]["checkpoint_dir"])
        / "baseline"
        / run_dir.name
        / "latest.pt"
    )

    checkpoint = load_checkpoint(checkpoint_path)

    assert checkpoint["epoch"] == 1
    assert checkpoint["metrics"] == history[0]

    for parameter in checkpoint["model_state_dict"].values():
        assert torch.isfinite(parameter).all()


def test_checkpoint_write_failure_preserves_previous(
    tmp_path,
):
    """Preserve an existing checkpoint after a failed write."""
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    destination = tmp_path / "latest.pt"

    save_checkpoint(
        destination,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics={"epoch": 1, "loss": 2.0},
    )

    original_content = destination.read_bytes()

    def fail_save(_state, path):
        """Simulate a partial write followed by a disk error."""
        Path(path).write_bytes(b"incomplete checkpoint")
        raise OSError("Simulated checkpoint write failure")

    with (
        patch(
            "src.checkpoint.torch.save",
            side_effect=fail_save,
        ),
        pytest.raises(
            OSError,
            match="Simulated checkpoint write failure",
        ),
    ):
        save_checkpoint(
            destination,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            metrics={"epoch": 2, "loss": 1.0},
        )

    assert destination.read_bytes() == original_content
    assert not destination.with_suffix(".pt.tmp").exists()

    checkpoint = load_checkpoint(destination)

    assert checkpoint["epoch"] == 1
    assert checkpoint["metrics"]["loss"] == 2.0
