"""Integration tests for final official test evaluation."""

import json
from unittest.mock import Mock

import pytest

from src.train_baseline import (
    BaselineTrainer,
    evaluate_final_test,
    run_training,
)
from tests.helpers import (
    create_smoke_experiment_config,
    get_run_directory,
    make_dataset,
    mock_model_builder,
    read_summary,
)


@pytest.fixture(name="formal_config")
def fixture_formal_config(tmp_path):
    """Create an isolated formal benchmark configuration."""
    config = create_smoke_experiment_config(tmp_path)

    config["training"]["pilot"] = False
    config["training"]["formal_benchmark"] = True

    return config


@pytest.fixture(name="formal_loaders")
def fixture_formal_loaders(monkeypatch):
    """Replace real datasets and models with lightweight inputs."""
    train = make_dataset(16)
    validation = make_dataset(12)
    test = make_dataset(20)

    split_loader = Mock(return_value=(train, validation))
    test_loader = Mock(return_value=test)
    legacy_loader = Mock(return_value=(train, test))

    monkeypatch.setattr(
        "src.train_baseline.get_train_validation_datasets",
        split_loader,
    )

    monkeypatch.setattr(
        "src.train_baseline.get_test_dataset",
        test_loader,
    )

    monkeypatch.setattr(
        "src.train_baseline.get_datasets",
        legacy_loader,
    )

    mock_model_builder(monkeypatch)

    return split_loader, test_loader, legacy_loader


def test_complete_formal_run(formal_config, formal_loaders):
    """Evaluate the full test set after successful training."""
    history = run_training(formal_config)

    formal_loaders[0].assert_called_once()
    formal_loaders[1].assert_called_once()
    formal_loaders[2].assert_not_called()

    assert len(history) == 2

    run_dir = get_run_directory(formal_config)

    metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))

    assert metrics["test_samples"] == 20
    assert metrics["test_batches"] == 5
    assert metrics["epoch"] == 2
    assert metrics["evaluation_split"] == "test"
    assert metrics["evaluation_is_partial"] is False
    assert metrics["num_workers"] == 0

    assert metrics["cumulative_training_time_seconds"] == (
        history[-1]["cumulative_training_time_seconds"]
    )

    summary = read_summary(run_dir)

    assert summary["status"] == "completed"
    assert summary["final_test_metrics"] == metrics
    assert summary["final_metrics"] == history[-1]

    assert summary["total_runtime_seconds"] >= (
        history[-1]["cumulative_epoch_time_seconds"]
        + metrics["evaluation_time_seconds"]
    )

    for epoch in history:
        assert "validation_accuracy" in epoch
        assert "test_accuracy" not in epoch


@pytest.mark.parametrize(
    ("pilot", "formal", "smoke"),
    [
        (True, False, False),
        (False, False, False),
        (False, True, True),
    ],
)
def test_modes_without_final_test(
    formal_config,
    formal_loaders,
    pilot,
    formal,
    smoke,
):
    """Skip separate final testing outside full formal runs."""
    formal_config["training"]["pilot"] = pilot
    formal_config["training"]["formal_benchmark"] = formal

    run_training(
        formal_config,
        smoke_test=smoke,
    )

    formal_loaders[1].assert_not_called()

    run_dir = get_run_directory(formal_config)

    assert not (run_dir / "test_metrics.json").exists()
    assert "final_test_metrics" not in read_summary(run_dir)


def test_training_failure_skips_final_test(
    formal_config,
    formal_loaders,
):
    """Avoid final test evaluation after failed training."""
    formal_loaders[0].side_effect = RuntimeError("Training dataset failure")

    with pytest.raises(RuntimeError, match="Training dataset"):
        run_training(formal_config)

    formal_loaders[1].assert_not_called()

    summary = read_summary(get_run_directory(formal_config))

    assert summary["status"] == "failed"


def test_final_test_failure(formal_config, formal_loaders):
    """Preserve completed epochs if final test loading fails."""
    formal_loaders[1].side_effect = RuntimeError("Test dataset failure")

    with pytest.raises(RuntimeError, match="Test dataset"):
        run_training(formal_config)

    run_dir = get_run_directory(formal_config)
    summary = read_summary(run_dir)

    assert summary["status"] == "failed"
    assert summary["epochs_completed"] == 2
    assert "final_test_metrics" not in summary
    assert not (run_dir / "test_metrics.json").exists()


def test_reject_partial_final_test(
    formal_config,
    formal_loaders,
    monkeypatch,
):
    """Reject incomplete official test evaluation."""
    trainer = BaselineTrainer(formal_config)

    formal_loaders[1].assert_not_called()

    monkeypatch.setattr(
        "src.train_baseline.evaluate_model",
        Mock(return_value={"test_samples": 4}),
    )

    with pytest.raises(ValueError, match="must be complete"):
        evaluate_final_test(
            trainer,
            formal_config,
            [],
        )


@pytest.mark.parametrize(
    ("epochs", "interval", "expected"),
    [
        (4, 2, [2, 4]),
        (5, 2, [2, 4, 5]),
        (3, 1, [1, 2, 3]),
        (3, 0, [3]),
        (3, 10, [3]),
    ],
)
def test_periodic_test_evaluation(
    formal_config,
    formal_loaders,
    epochs,
    interval,
    expected,
):
    """Evaluate only at scheduled epochs and reuse the dataset."""
    formal_config["training"]["epochs"] = epochs
    formal_config["benchmark"]["test_interval_epochs"] = interval

    history = run_training(formal_config)

    formal_loaders[0].assert_called_once()
    formal_loaders[1].assert_called_once()
    formal_loaders[2].assert_not_called()

    run_dir = get_run_directory(formal_config)

    test_history = json.loads(
        (run_dir / "test_history.json").read_text(encoding="utf-8")
    )

    final_metrics = json.loads(
        (run_dir / "test_metrics.json").read_text(encoding="utf-8")
    )

    assert [item["epoch"] for item in test_history] == expected
    assert final_metrics == test_history[-1]
    assert len(history) == epochs

    for item in test_history:
        epoch_metrics = history[item["epoch"] - 1]

        assert item["test_samples"] == 20
        assert item["test_batches"] == 5
        assert item["evaluation_is_partial"] is False
        assert item["cumulative_training_time_seconds"] == (
            epoch_metrics["cumulative_training_time_seconds"]
        )

    summary = read_summary(run_dir)

    assert summary["status"] == "completed"
    assert summary["test_evaluations_completed"] == len(expected)
    assert summary["final_test_metrics"] == final_metrics

    assert summary["total_runtime_seconds"] >= (
        history[-1]["cumulative_epoch_time_seconds"]
        + sum(item["evaluation_time_seconds"] for item in test_history)
    )


@pytest.mark.parametrize(
    ("pilot", "formal", "smoke"),
    [
        (True, False, False),
        (False, False, False),
        (False, True, True),
    ],
)
def test_periodic_evaluation_isolation(
    formal_config,
    formal_loaders,
    pilot,
    formal,
    smoke,
):
    """Disable scheduled test evaluation in excluded modes."""
    formal_config["training"]["pilot"] = pilot
    formal_config["training"]["formal_benchmark"] = formal
    formal_config["benchmark"]["test_interval_epochs"] = 1

    run_training(
        formal_config,
        smoke_test=smoke,
    )

    formal_loaders[1].assert_not_called()

    run_dir = get_run_directory(formal_config)

    assert not (run_dir / "test_history.json").exists()
    assert not (run_dir / "test_metrics.json").exists()

    summary = read_summary(run_dir)

    assert "test_evaluations_completed" not in summary
    assert "final_test_metrics" not in summary
