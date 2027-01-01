"""Tests for reproducible training-validation dataset splits."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from torchvision import transforms

from src.config import load_config, validate_config
from src.dataset import (
    create_stratified_split,
    get_train_validation_datasets,
)


@pytest.fixture(name="targets")
def fixture_targets():
    """Provide balanced synthetic class labels."""
    return [label for label in range(10) for _ in range(100)]


@pytest.mark.parametrize(
    "fraction",
    [
        0,
        1,
        -0.1,
        1.1,
        True,
        False,
        None,
        "0.1",
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_config_fraction(fraction):
    """Reject invalid validation fractions."""
    config = load_config()
    config["data"]["validation_fraction"] = fraction

    with pytest.raises(ValueError, match="validation_fraction"):
        validate_config(config)


def test_default_validation_fraction():
    """Verify the configured validation fraction."""
    assert load_config()["data"]["validation_fraction"] == 0.1


def test_legacy_configuration():
    """Support configurations created before validation splitting."""
    config = load_config()
    config["data"].pop("validation_fraction")

    validate_config(config)


@pytest.mark.parametrize(
    "fraction",
    [0.1, 0.2, 0.25],
)
def test_partition_sizes(targets, fraction):
    """Verify training and validation partition sizes."""
    train, validation = create_stratified_split(targets, fraction, 42)

    expected_validation = int(100 * fraction) * 10

    assert len(validation) == expected_validation
    assert len(train) == len(targets) - expected_validation


def test_partition_integrity(targets):
    """Verify complete coverage without duplicate indices."""
    train, validation = create_stratified_split(targets, 0.1, 42)

    assert len(set(train)) == len(train)
    assert len(set(validation)) == len(validation)
    assert not set(train) & set(validation)
    assert set(train) | set(validation) == set(range(len(targets)))


def test_class_balance(targets):
    """Preserve class proportions in both partitions."""
    train, validation = create_stratified_split(targets, 0.1, 42)

    train_counts = Counter(targets[i] for i in train)
    validation_counts = Counter(targets[i] for i in validation)

    assert train_counts == dict.fromkeys(range(10), 90)
    assert validation_counts == dict.fromkeys(range(10), 10)


def test_same_seed(targets):
    """Generate identical partitions with the same seed."""
    assert create_stratified_split(targets, 0.1, 42) == create_stratified_split(
        targets, 0.1, 42
    )


def test_different_seed(targets):
    """Generate different partition membership with another seed."""
    _, first = create_stratified_split(targets, 0.1, 42)
    _, second = create_stratified_split(targets, 0.1, 43)

    assert set(first) != set(second)


def test_global_random_state(targets):
    """Avoid changing the global NumPy random state."""
    before = np.random.get_state()

    create_stratified_split(targets, 0.1, 42)

    after = np.random.get_state()

    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize(
    "fraction",
    [0, 1, -0.1, True, float("nan")],
)
def test_invalid_split_fraction(targets, fraction):
    """Reject invalid fractions at the dataset interface."""
    with pytest.raises(ValueError, match="Invalid validation fraction"):
        create_stratified_split(targets, fraction, 42)


@pytest.mark.parametrize(
    "invalid_targets",
    [[], [[0, 1], [0, 1]], 42],
)
def test_invalid_targets(invalid_targets):
    """Reject empty or incorrectly shaped labels."""
    with pytest.raises(ValueError, match="one-dimensional"):
        create_stratified_split(invalid_targets, 0.1, 42)


@pytest.mark.parametrize(
    "small_targets",
    [[0], [0, 0, 1, 1]],
)
def test_empty_class_partition(small_targets):
    """Reject splits that would leave a class partition empty."""
    with pytest.raises(ValueError, match="empty class partition"):
        create_stratified_split(small_targets, 0.1, 42)


@pytest.fixture(name="mock_cifar")
def fixture_mock_cifar(targets, monkeypatch):
    """Replace CIFAR-10 loading with an isolated synthetic dataset."""
    dataset = SimpleNamespace(
        targets=targets,
        data=np.zeros((len(targets), 32, 32, 3), dtype=np.uint8),
        transform=None,
    )

    def load_dataset(**kwargs):
        """Simulate CIFAR-10 initialization."""
        dataset.transform = kwargs["transform"]
        return dataset

    loader = Mock(side_effect=load_dataset)

    monkeypatch.setattr("src.dataset.datasets.CIFAR10", loader)

    return loader


def test_dataset_partitions(mock_cifar):
    """Construct separate training and validation subsets."""
    config = load_config()

    train, validation = get_train_validation_datasets(config)

    assert len(train) == 900
    assert len(validation) == 100
    assert not set(train.indices) & set(validation.indices)

    mock_cifar.assert_called_once()
    assert mock_cifar.call_args.kwargs["train"] is True


def test_shared_image_storage(mock_cifar):
    """Share image storage without sharing dataset objects."""
    train, validation = get_train_validation_datasets(load_config())

    assert mock_cifar.call_count == 1
    assert train.dataset is not validation.dataset
    assert train.dataset.data is validation.dataset.data
    assert train.dataset.targets is validation.dataset.targets


def test_independent_transforms(mock_cifar):
    """Apply augmentation exclusively to training images."""
    train, validation = get_train_validation_datasets(load_config())

    assert mock_cifar.call_count == 1

    train_ops = train.dataset.transform.transforms
    validation_ops = validation.dataset.transform.transforms

    assert [type(op) for op in train_ops] == [
        transforms.RandomCrop,
        transforms.RandomHorizontalFlip,
        transforms.ToTensor,
        transforms.Normalize,
    ]

    assert [type(op) for op in validation_ops] == [
        transforms.ToTensor,
        transforms.Normalize,
    ]


def test_legacy_dataset_configuration(mock_cifar):
    """Use the default split for historical configurations."""
    config = load_config()
    config["data"].pop("validation_fraction")

    train, validation = get_train_validation_datasets(config)

    assert mock_cifar.call_count == 1
    assert len(train) == 900
    assert len(validation) == 100


def test_custom_dataset_fraction(mock_cifar):
    """Respect a custom validation fraction."""
    config = load_config()
    config["data"]["validation_fraction"] = 0.2

    train, validation = get_train_validation_datasets(config)

    assert mock_cifar.call_count == 1
    assert len(train) == 800
    assert len(validation) == 200
