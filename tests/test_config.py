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


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("project", "name", ""),
        ("project", "seed", -1),
        ("project", "seed", 2**32),
        ("project", "seed", True),
        ("project", "seed", 1.5),
        ("data", "root", ""),
        ("data", "dataset", "UNKNOWN"),
        ("data", "num_workers", 1.5),
        ("data", "num_workers", True),
        ("data", "num_classes", 10.0),
        ("data", "image_size", 32.0),
        ("data", "download", "yes"),
        ("data", "pin_memory", 1),
        ("model", "name", "unknown_model"),
        ("model", "pretrained", True),
        ("model", "pretrained", 0),
        ("training", "epochs", 2.5),
        ("training", "epochs", True),
        ("training", "global_batch_size", 128.0),
        ("training", "global_batch_size", 128.5),
        ("training", "learning_rate", float("nan")),
        ("training", "learning_rate", float("inf")),
        ("training", "learning_rate", float("-inf")),
        ("training", "learning_rate", True),
        ("training", "learning_rate", "0.1"),
        ("training", "momentum", -0.9),
        ("training", "momentum", 1.1),
        ("training", "momentum", float("nan")),
        ("training", "weight_decay", -0.01),
        ("training", "weight_decay", float("inf")),
        ("training", "optimizer", "unknown_optimizer"),
        ("training", "scheduler", "unknown_scheduler"),
        ("training", "loss_function", "unknown_loss"),
        ("training", "deterministic", "false"),
        ("distributed", "world_size", 2.5),
        ("distributed", "world_size", True),
        ("distributed", "backend", "unknown_backend"),
        ("distributed", "strategy", "unknown_strategy"),
        ("benchmark", "repetitions", 0),
        ("benchmark", "warmup_epochs", -1),
        ("benchmark", "profile_communication", "yes"),
        ("smoke_test", "epochs", 0),
        ("smoke_test", "max_batches", 0),
        ("output", "results_dir", ""),
        ("output", "checkpoint_dir", " "),
        ("output", "save_checkpoint", "yes"),
        ("output", "log_interval", 0),
    ],
)
def test_extended_configuration_validation(section, key, value):
    """Reject invalid configuration types and values."""
    config = load_config()
    config[section][key] = value

    with pytest.raises(
        ValueError,
        match=rf"{section}\.{key}",
    ):
        validate_config(config)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("project", "seed"),
        ("data", "root"),
        ("model", "name"),
        ("training", "learning_rate"),
        ("distributed", "backend"),
        ("benchmark", "repetitions"),
        ("smoke_test", "max_batches"),
        ("output", "results_dir"),
    ],
)
def test_missing_configuration_fields(section, key):
    """Reject missing fields within required sections."""
    config = load_config()
    del config[section][key]

    with pytest.raises(
        ValueError,
        match="Missing configuration field",
    ):
        validate_config(config)


@pytest.mark.parametrize(
    "value",
    [None, [], "invalid", 42],
)
def test_invalid_configuration_section(value):
    """Reject malformed configuration sections."""
    config = load_config()
    config["training"] = value

    with pytest.raises(
        ValueError,
        match="must be a dictionary",
    ):
        validate_config(config)


@pytest.mark.parametrize(
    ("global_batch", "world_size"),
    [
        (128.0, 2),
        (128, 2.0),
        (True, 1),
        (128, True),
        ("128", 2),
        (128, None),
    ],
)
def test_invalid_batch_size_types(global_batch, world_size):
    """Reject noninteger batch sizes and worker counts."""
    with pytest.raises(ValueError):
        get_local_batch_size(
            global_batch,
            world_size,
        )


@pytest.mark.parametrize(
    ("device", "backend", "world_size"),
    [
        ("cpu", "gloo", 2),
        ("cuda", "nccl", 2),
        ("cuda", "nccl", 4),
        ("auto", "auto", 1),
        ("mps", "auto", 1),
    ],
)
def test_supported_platform_configurations(device, backend, world_size):
    """Validate platform-independent configurations."""
    config = load_config()

    config["training"]["device"] = device
    config["distributed"]["backend"] = backend
    config["distributed"]["world_size"] = world_size

    validate_config(config)


def test_valid_configuration_boundaries():
    """Accept supported numerical boundary values."""
    config = load_config()

    config["project"]["seed"] = 2**32 - 1
    config["data"]["num_workers"] = 0
    config["training"]["epochs"] = 1
    config["training"]["learning_rate"] = 1
    config["training"]["momentum"] = 0
    config["training"]["weight_decay"] = 0
    config["benchmark"]["warmup_epochs"] = 0
    config["benchmark"]["repetitions"] = 1

    validate_config(config)


def test_additional_configuration_fields():
    """Allow additional fields for future extensions."""
    config = load_config()

    config["training"]["future_option"] = True

    validate_config(config)


def test_invalid_global_batch_divisibility():
    """Reject unequal per-worker batch allocations."""
    config = load_config()
    config["distributed"]["world_size"] = 3

    with pytest.raises(
        ValueError,
        match="divisible by world size",
    ):
        validate_config(config)
