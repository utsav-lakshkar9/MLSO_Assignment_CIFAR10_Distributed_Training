"""Tests for scheduled official test evaluation logging."""

import json

import pytest

from src.experiment_logger import ExperimentLogger
from tests.helpers import create_experiment_config


@pytest.mark.parametrize(
    "experiment_type",
    ["baseline", "distributed"],
)
def test_scheduled_test_history(tmp_path, experiment_type):
    """Persist ordered test evaluations for both experiment types."""
    config = create_experiment_config(tmp_path)

    logger = ExperimentLogger(
        config,
        experiment_type=experiment_type,
    )

    history = [
        {
            "epoch": 4,
            "test_accuracy": 70.0,
            "test_samples": 10000,
        },
        {
            "epoch": 8,
            "test_accuracy": 80.0,
            "test_samples": 10000,
        },
    ]

    for metrics in history:
        logger.log_test_evaluation(metrics)

    logger.log_final_test(history[-1])

    logger.finalize(
        elapsed_time_seconds=100.0,
        status="completed",
    )

    saved = json.loads(
        (logger.run_dir / "test_history.json").read_text(encoding="utf-8")
    )

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert saved == history
    assert logger.test_history == history
    assert summary["test_evaluations_completed"] == 2
    assert summary["final_test_metrics"] == history[-1]


def test_invalid_scheduled_test_metrics(tmp_path):
    """Reject invalid metrics without changing saved history."""
    logger = ExperimentLogger(create_experiment_config(tmp_path))

    valid = {
        "epoch": 4,
        "test_accuracy": 70.0,
    }

    logger.log_test_evaluation(valid)

    path = logger.run_dir / "test_history.json"
    original = path.read_bytes()

    with pytest.raises(ValueError):
        logger.log_test_evaluation(
            {
                "epoch": 8,
                "test_accuracy": float("nan"),
            }
        )

    assert logger.test_history == [valid]
    assert path.read_bytes() == original


def test_no_scheduled_test_history(tmp_path):
    """Preserve summary compatibility without scheduled testing."""
    logger = ExperimentLogger(create_experiment_config(tmp_path))

    logger.finalize(elapsed_time_seconds=1.0)

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert logger.test_history == []
    assert "test_evaluations_completed" not in summary
    assert not (logger.run_dir / "test_history.json").exists()
