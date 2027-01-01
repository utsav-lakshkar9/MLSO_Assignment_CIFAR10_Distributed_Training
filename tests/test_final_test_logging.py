"""Tests for final official test metric persistence."""

import json

import pytest

from src.experiment_logger import ExperimentLogger
from tests.helpers import create_experiment_config


@pytest.mark.parametrize(
    "experiment_type",
    ["baseline", "distributed"],
)
def test_final_test_persistence(tmp_path, experiment_type):
    """Persist final test metrics for both experiment types."""
    config = create_experiment_config(tmp_path)

    logger = ExperimentLogger(
        config,
        experiment_type=experiment_type,
    )

    metrics = {
        "test_accuracy": 90.0,
        "test_loss": 0.3,
        "test_samples": 10000,
        "evaluation_is_partial": False,
    }

    logger.log_final_test(metrics)

    logger.finalize(
        elapsed_time_seconds=10.0,
        status="completed",
    )

    saved = json.loads(
        (logger.run_dir / "test_metrics.json").read_text(encoding="utf-8")
    )

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert saved == metrics
    assert summary["final_test_metrics"] == metrics
    assert summary["status"] == "completed"


def test_summary_without_final_test(tmp_path):
    """Preserve summaries without final test evaluation."""
    logger = ExperimentLogger(create_experiment_config(tmp_path))

    logger.finalize(elapsed_time_seconds=1.0)

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert "final_test_metrics" not in summary
    assert not (logger.run_dir / "test_metrics.json").exists()


def test_invalid_final_test_metrics(tmp_path):
    """Reject nonfinite test metrics without updating state."""
    logger = ExperimentLogger(create_experiment_config(tmp_path))

    with pytest.raises(ValueError):
        logger.log_final_test({"test_accuracy": float("nan")})

    assert logger.final_test_metrics is None
    assert not (logger.run_dir / "test_metrics.json").exists()
