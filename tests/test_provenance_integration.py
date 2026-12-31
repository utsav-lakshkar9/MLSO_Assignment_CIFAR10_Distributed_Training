"""Tests for Git provenance persistence in experiment logs."""

import json
from unittest.mock import Mock

import pytest

from src.config import load_config
from src.experiment_logger import ExperimentLogger


@pytest.fixture(name="provenance_config")
def fixture_provenance_config(tmp_path):
    """Provide isolated experiment output paths."""
    config = load_config()
    config["output"]["results_dir"] = str(tmp_path / "results")
    return config


@pytest.fixture(name="git_metadata")
def fixture_git_metadata():
    """Provide deterministic Git provenance."""
    return {
        "available": True,
        "commit": "a" * 40,
        "branch": "test-branch",
        "dirty": False,
    }


def read_summary(logger):
    """Read the persisted experiment summary."""
    return json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))


def test_initial_provenance(
    provenance_config,
    git_metadata,
    monkeypatch,
):
    """Persist Git provenance during initialization."""
    collector = Mock(return_value=git_metadata)

    monkeypatch.setattr(
        "src.experiment_logger.get_git_info",
        collector,
    )

    logger = ExperimentLogger(provenance_config)

    assert logger.metadata["git"] == git_metadata
    assert read_summary(logger)["git"] == git_metadata
    assert read_summary(logger)["status"] == "running"

    collector.assert_called_once_with()


@pytest.mark.parametrize(
    "status",
    ["completed", "failed", "interrupted"],
)
def test_finalization_preserves_provenance(
    provenance_config,
    git_metadata,
    monkeypatch,
    status,
):
    """Preserve initial provenance in final summaries."""
    collector = Mock(return_value=git_metadata)

    monkeypatch.setattr(
        "src.experiment_logger.get_git_info",
        collector,
    )

    logger = ExperimentLogger(provenance_config)

    if status == "completed":
        logger.log_epoch({"epoch": 1, "loss": 2.0})

    collector.return_value = {
        **git_metadata,
        "commit": "b" * 40,
        "dirty": True,
    }

    logger.finalize(
        elapsed_time_seconds=1.0,
        status=status,
    )

    summary = read_summary(logger)

    assert summary["status"] == status
    assert summary["git"] == git_metadata

    collector.assert_called_once_with()


def test_unavailable_provenance(
    provenance_config,
    monkeypatch,
):
    """Allow experiments without available Git metadata."""
    unavailable = {
        "available": False,
        "commit": None,
        "branch": None,
        "dirty": None,
    }

    monkeypatch.setattr(
        "src.experiment_logger.get_git_info",
        lambda: unavailable,
    )

    logger = ExperimentLogger(provenance_config)

    logger.log_epoch({"epoch": 1, "loss": 2.0})

    logger.finalize(elapsed_time_seconds=1.0)

    summary = read_summary(logger)

    assert summary["git"] == unavailable
    assert summary["status"] == "completed"
    assert summary["epochs_completed"] == 1


def test_capture_before_directory_creation(
    provenance_config,
    git_metadata,
    monkeypatch,
    tmp_path,
):
    """Capture provenance before creating run artifacts."""
    results_root = tmp_path / "results"

    def collect_provenance():
        """Verify that experiment output does not yet exist."""
        assert not results_root.exists()
        return git_metadata

    monkeypatch.setattr(
        "src.experiment_logger.get_git_info",
        collect_provenance,
    )

    logger = ExperimentLogger(provenance_config)

    assert logger.run_dir.exists()
    assert read_summary(logger)["git"] == git_metadata


def test_distributed_provenance(
    provenance_config,
    git_metadata,
    monkeypatch,
):
    """Persist provenance for distributed experiments."""
    monkeypatch.setattr(
        "src.experiment_logger.get_git_info",
        lambda: git_metadata,
    )

    logger = ExperimentLogger(
        provenance_config,
        experiment_type="distributed",
    )

    summary = read_summary(logger)

    assert summary["experiment_type"] == "distributed"
    assert summary["git"] == git_metadata
    assert logger.run_dir.parent.name == "distributed"
