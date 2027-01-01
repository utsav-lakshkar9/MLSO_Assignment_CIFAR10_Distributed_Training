"""Tests for formal benchmark configuration validation."""

import pytest

from src.config import load_config, validate_config


@pytest.mark.parametrize(
    "value",
    [0, 1, 2, 4, 8, "auto"],
)
def test_valid_worker_settings(value):
    """Accept explicit and automatic worker settings."""
    config = load_config()
    config["data"]["num_workers"] = value

    validate_config(config)


@pytest.mark.parametrize(
    "value",
    [-1, -10, True, False, None, 1.5, "2", "AUTO", [], {}],
)
def test_invalid_worker_settings(value):
    """Reject unsupported DataLoader worker settings."""
    config = load_config()
    config["data"]["num_workers"] = value

    with pytest.raises(ValueError, match="data.num_workers"):
        validate_config(config)


@pytest.mark.parametrize(
    "value",
    [True, False],
)
def test_valid_formal_benchmark_settings(value):
    """Accept Boolean formal benchmark settings."""
    config = load_config()
    config["training"]["pilot"] = False
    config["training"]["formal_benchmark"] = value

    validate_config(config)


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "true", "false", [], {}],
)
def test_invalid_formal_benchmark_settings(value):
    """Reject non-Boolean formal benchmark settings."""
    config = load_config()
    config["training"]["formal_benchmark"] = value

    with pytest.raises(
        ValueError,
        match="training.formal_benchmark",
    ):
        validate_config(config)


@pytest.mark.parametrize(
    ("pilot", "formal"),
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_valid_training_modes(pilot, formal):
    """Accept the three supported training modes."""
    config = load_config()
    config["training"]["pilot"] = pilot
    config["training"]["formal_benchmark"] = formal

    validate_config(config)


def test_conflicting_training_modes():
    """Reject simultaneous pilot and formal modes."""
    config = load_config()
    config["training"]["pilot"] = True
    config["training"]["formal_benchmark"] = True

    with pytest.raises(
        ValueError,
        match="mutually exclusive",
    ):
        validate_config(config)


def test_legacy_configuration_compatibility():
    """Preserve configurations without explicit mode flags."""
    config = load_config()

    config["training"].pop("pilot", None)
    config["training"].pop("formal_benchmark", None)

    validate_config(config)
