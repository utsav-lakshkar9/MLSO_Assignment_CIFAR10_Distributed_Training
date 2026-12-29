"""Tests for configuration loading and validation."""

import pytest

from src.config import (
    get_local_batch_size,
    load_config,
    validate_config,
)


def test_load_config():
    """Verify that the default configuration loads."""
    config = load_config()

    assert config["data"]["num_classes"] == 10
    assert config["model"]["name"] == "resnet18"
    assert config["training"]["global_batch_size"] == 128


def test_missing_config_file(tmp_path):
    """Reject a nonexistent configuration file."""
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_invalid_config_type():
    """Reject a configuration that is not a dictionary."""
    with pytest.raises(ValueError):
        validate_config(None)


def test_missing_config_sections():
    """Reject incomplete configurations."""
    with pytest.raises(ValueError):
        validate_config({})


@pytest.mark.parametrize(
    ("global_batch", "world_size", "expected"),
    [
        (128, 1, 128),
        (128, 2, 64),
        (128, 4, 32),
        (256, 8, 32),
    ],
)
def test_local_batch_size(global_batch, world_size, expected):
    """Verify local batch size across worker counts."""
    assert get_local_batch_size(global_batch, world_size) == expected


@pytest.mark.parametrize(
    ("global_batch", "world_size"),
    [
        (127, 2),
        (128, 0),
        (0, 1),
        (-128, 2),
        (128, -1),
    ],
)
def test_invalid_batch_size(global_batch, world_size):
    """Reject invalid batch-size configurations."""
    with pytest.raises(ValueError):
        get_local_batch_size(global_batch, world_size)


def test_invalid_epochs():
    """Reject nonpositive epoch counts."""
    config = load_config()
    config["training"]["epochs"] = 0

    with pytest.raises(ValueError):
        validate_config(config)


def test_invalid_class_count():
    """Reject an incorrect CIFAR-10 class count."""
    config = load_config()
    config["data"]["num_classes"] = 100

    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("training", "global_batch_size", 0, "Global batch size"),
        ("training", "learning_rate", 0, "Learning rate"),
        ("distributed", "world_size", 0, "World size"),
        ("data", "num_workers", -1, "DataLoader workers"),
        ("data", "image_size", 64, "CIFAR-10 image size"),
        ("training", "device", "invalid", "Unsupported device"),
        ("training", "precision", "fp16", "Only FP32"),
    ],
)
def test_invalid_configuration_values(section, key, value, message):
    """Reject unsupported configuration parameter values."""
    config = load_config()
    config[section][key] = value

    with pytest.raises(ValueError, match=message):
        validate_config(config)
