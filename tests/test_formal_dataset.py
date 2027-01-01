"""Tests for formal benchmark dataset integration."""

from unittest.mock import Mock

import pytest
from torchvision import transforms

from src.config import load_config
from src.dataset import get_test_dataset
from src.train_baseline import BaselineTrainer
from tests.helpers import (
    create_experiment_config,
    make_dataset,
    mock_model_builder,
)


@pytest.mark.parametrize("download", [True, False])
def test_independent_test_dataset(monkeypatch, download):
    """Load only the official test partition."""
    dataset = Mock()
    loader = Mock(return_value=dataset)

    monkeypatch.setattr(
        "src.dataset.datasets.CIFAR10",
        loader,
    )

    config = load_config()
    config["data"]["download"] = download

    result = get_test_dataset(config)

    assert result is dataset

    loader.assert_called_once()

    arguments = loader.call_args.kwargs

    assert arguments["train"] is False
    assert arguments["download"] is download
    assert arguments["root"] == config["data"]["root"]

    assert [type(operation) for operation in arguments["transform"].transforms] == [
        transforms.ToTensor,
        transforms.Normalize,
    ]


@pytest.fixture(name="dataset_loaders")
def fixture_dataset_loaders(monkeypatch):
    """Provide isolated synthetic datasets for each mode."""
    train = make_dataset(16)

    validation = make_dataset(12)

    test = make_dataset(20)

    legacy_loader = Mock(return_value=(train, test))
    split_loader = Mock(return_value=(train, validation))
    official_loader = Mock(return_value=test)

    monkeypatch.setattr(
        "src.train_baseline.get_datasets",
        legacy_loader,
    )

    monkeypatch.setattr(
        "src.train_baseline.get_train_validation_datasets",
        split_loader,
    )

    monkeypatch.setattr(
        "src.dataset.datasets.CIFAR10",
        official_loader,
    )

    mock_model_builder(monkeypatch)

    return legacy_loader, split_loader, official_loader


@pytest.mark.parametrize(
    ("pilot", "formal", "expected_split", "expected_samples"),
    [
        (False, False, "test", 20),
        (True, False, "validation", 12),
        (False, True, "validation", 12),
    ],
)
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def test_training_mode_partitions(
    tmp_path,
    dataset_loaders,
    pilot,
    formal,
    expected_split,
    expected_samples,
):
    """Select the correct evaluation partition for each mode."""
    config = create_experiment_config(tmp_path)

    config["training"]["pilot"] = pilot
    config["training"]["formal_benchmark"] = formal

    trainer = BaselineTrainer(config)

    assert trainer.evaluation_split == expected_split
    assert len(trainer.train_loader.dataset) == 16
    assert len(trainer.test_loader.dataset) == expected_samples

    legacy_loader, split_loader, official_loader = dataset_loaders

    if pilot or formal:
        split_loader.assert_called_once()
        legacy_loader.assert_not_called()
    else:
        legacy_loader.assert_called_once()
        split_loader.assert_not_called()

    official_loader.assert_not_called()


def test_formal_epoch_metrics(tmp_path, dataset_loaders):
    """Use validation metrics during formal training."""
    config = create_experiment_config(tmp_path)

    config["training"]["pilot"] = False
    config["training"]["formal_benchmark"] = True

    trainer = BaselineTrainer(config)

    metrics = trainer.run_epoch(1)

    assert metrics["samples"] == 16
    assert metrics["validation_samples"] == 12
    assert metrics["validation_batches"] == 3
    assert "test_accuracy" not in metrics
    assert "test_loss" not in metrics

    dataset_loaders[0].assert_not_called()
    dataset_loaders[1].assert_called_once()
    dataset_loaders[2].assert_not_called()
