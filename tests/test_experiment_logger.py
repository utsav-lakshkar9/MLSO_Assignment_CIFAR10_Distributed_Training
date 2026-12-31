"""Tests for persistent experiment logging."""

import csv
import json

import pytest
import yaml

from src.config import load_config
from src.experiment_logger import (
    ExperimentLogger,
    generate_run_id,
    write_json,
)


@pytest.fixture(name="logger_config")
def fixture_logger_config(tmp_path):
    """Provide an isolated experiment configuration."""
    config = load_config()

    config["output"]["results_dir"] = str(tmp_path / "results")

    return config


@pytest.fixture(name="logger")
def fixture_logger(logger_config):
    """Provide an isolated experiment logger."""
    return ExperimentLogger(logger_config)


def test_unique_run_ids():
    """Verify experiment identifiers are unique."""
    identifiers = {generate_run_id() for _ in range(100)}

    assert len(identifiers) == 100


def test_write_json(tmp_path):
    """Verify atomic JSON persistence."""
    path = tmp_path / "example.json"

    write_json(path, {"value": 42})

    assert json.loads(path.read_text(encoding="utf-8")) == {"value": 42}

    assert not path.with_suffix(".json.tmp").exists()


def test_non_finite_json(tmp_path):
    """Reject non-finite JSON values."""
    with pytest.raises(ValueError):
        write_json(
            tmp_path / "invalid.json",
            {"loss": float("nan")},
        )


def test_logger_initialization(logger):
    """Verify initial experiment artifacts."""
    assert logger.run_dir.is_dir()

    for filename in (
        "config.yaml",
        "system_info.json",
        "summary.json",
    ):
        assert (logger.run_dir / filename).is_file()

    assert logger.history == []
    assert logger.metadata["status"] == "running"


def test_configuration_snapshot(logger, logger_config):
    """Verify the saved configuration matches the input."""
    snapshot = yaml.safe_load(
        (logger.run_dir / "config.yaml").read_text(encoding="utf-8")
    )

    assert snapshot == logger_config


def test_distributed_logger(logger_config):
    """Verify distributed experiment directory selection."""
    logger = ExperimentLogger(
        logger_config,
        experiment_type="distributed",
    )

    assert logger.run_dir.parent.name == "distributed"


def test_invalid_experiment_type(logger_config):
    """Reject unsupported experiment types."""
    with pytest.raises(
        ValueError,
        match="Unsupported experiment type",
    ):
        ExperimentLogger(
            logger_config,
            experiment_type="invalid",
        )


def test_smoke_test_metadata(logger_config):
    """Verify smoke-test experiments are identified."""
    logger = ExperimentLogger(
        logger_config,
        smoke_test=True,
    )

    assert logger.metadata["smoke_test"] is True


def test_multiple_epoch_logging(logger):
    """Verify JSON and CSV history persistence."""
    logger.log_epoch({"epoch": 1, "loss": 2.0})

    logger.log_epoch({"epoch": 2, "loss": 1.5})

    history = json.loads((logger.run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert len(history) == 2
    assert history[1]["loss"] == 1.5

    with (logger.run_dir / "metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["epoch"] == "1"
    assert rows[1]["loss"] == "1.5"


def test_additional_metric_fields(logger):
    """Support additional metrics in later epochs."""
    logger.log_epoch({"epoch": 1, "loss": 2.0})

    logger.log_epoch({"epoch": 2, "loss": 1.5, "accuracy": 40.0})

    with (logger.run_dir / "metrics.csv").open(
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["accuracy"] == ""
    assert rows[1]["accuracy"] == "40.0"


def test_metrics_snapshot(logger):
    """Verify subsequent mutations do not change history."""
    metrics = {"epoch": 1, "loss": 2.0}

    logger.log_epoch(metrics)

    metrics["loss"] = 1.0

    assert logger.history[0]["loss"] == 2.0


def test_finalize_completed(logger):
    """Verify successful experiment finalization."""
    logger.log_epoch({"epoch": 1, "loss": 2.0})

    logger.finalize(elapsed_time_seconds=5.0)

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["status"] == "completed"
    assert summary["epochs_completed"] == 1
    assert summary["total_runtime_seconds"] == 5.0
    assert summary["final_metrics"]["loss"] == 2.0


def test_finalize_failed(logger):
    """Verify unsuccessful experiment finalization."""
    logger.finalize(
        elapsed_time_seconds=1.0,
        status="failed",
    )

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["status"] == "failed"
    assert summary["epochs_completed"] == 0
    assert summary["final_metrics"] is None


def test_csv_line_endings(logger):
    """Verify CSV files use consistent LF line endings."""
    logger.log_epoch({"epoch": 1, "loss": 2.0})

    content = (logger.run_dir / "metrics.csv").read_bytes()

    assert b"\r" not in content
    assert content == b"epoch,loss\n1,2.0\n"


@pytest.mark.parametrize(
    "invalid_loss",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        {"nested_loss": float("nan")},
    ],
)
@pytest.mark.parametrize("has_history", [True, False])
def test_invalid_metrics_preserve_history(logger, invalid_loss, has_history):
    """Reject invalid metrics without corrupting history."""
    if has_history:
        logger.log_epoch({"epoch": 1, "loss": 2.0})

    previous_history = list(logger.history)

    metrics_path = logger.run_dir / "metrics.json"
    csv_path = logger.run_dir / "metrics.csv"

    previous_files = {
        path: path.read_bytes() for path in (metrics_path, csv_path) if path.exists()
    }

    with pytest.raises(ValueError):
        logger.log_epoch({"epoch": 2, "loss": invalid_loss})

    assert logger.history == previous_history

    for path in (metrics_path, csv_path):
        if path in previous_files:
            assert path.read_bytes() == previous_files[path]
        else:
            assert not path.exists()

    logger.finalize(
        elapsed_time_seconds=1.0,
        status="failed",
    )

    summary = json.loads((logger.run_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["status"] == "failed"
    assert summary["epochs_completed"] == len(previous_history)
    assert summary["final_metrics"] == (
        previous_history[-1] if previous_history else None
    )


def test_logging_after_invalid_metrics(logger):
    """Allow valid logging after a rejected metric record."""
    logger.log_epoch({"epoch": 1, "loss": 2.0})

    with pytest.raises(ValueError):
        logger.log_epoch({"epoch": 2, "loss": float("nan")})

    logger.log_epoch({"epoch": 2, "loss": 1.5})

    expected = [
        {"epoch": 1, "loss": 2.0},
        {"epoch": 2, "loss": 1.5},
    ]

    assert logger.history == expected

    persisted = json.loads(
        (logger.run_dir / "metrics.json").read_text(encoding="utf-8")
    )

    assert persisted == expected
