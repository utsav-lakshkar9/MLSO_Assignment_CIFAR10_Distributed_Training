"""Tests for the formal test evaluation schedule."""

import pytest

from src.config import (
    load_config,
    should_evaluate_test,
    validate_config,
)


@pytest.fixture(name="formal_config")
def fixture_formal_config():
    """Create a 24-epoch formal benchmark configuration."""
    config = load_config()
    config["training"]["pilot"] = False
    config["training"]["formal_benchmark"] = True
    config["training"]["epochs"] = 24

    return config


@pytest.mark.parametrize("value", [0, 1, 4, 6, 24, 30])
def test_valid_test_interval(formal_config, value):
    """Accept nonnegative integer evaluation intervals."""
    formal_config["benchmark"]["test_interval_epochs"] = value

    validate_config(formal_config)


@pytest.mark.parametrize(
    "value",
    [-1, True, False, None, 1.5, "4", [], {}],
)
def test_invalid_test_interval(formal_config, value):
    """Reject invalid evaluation intervals."""
    formal_config["benchmark"]["test_interval_epochs"] = value

    with pytest.raises(
        ValueError,
        match="benchmark.test_interval_epochs",
    ):
        validate_config(formal_config)


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        (0, [24]),
        (4, [4, 8, 12, 16, 20, 24]),
        (5, [5, 10, 15, 20, 24]),
        (6, [6, 12, 18, 24]),
        (30, [24]),
    ],
)
def test_formal_schedule(formal_config, interval, expected):
    """Evaluate at scheduled intervals and the final epoch."""
    formal_config["benchmark"]["test_interval_epochs"] = interval

    actual = [
        epoch for epoch in range(1, 25) if should_evaluate_test(formal_config, epoch)
    ]

    assert actual == expected


def test_default_final_only_schedule(formal_config):
    """Preserve final-only evaluation when interval is absent."""
    formal_config["benchmark"].pop("test_interval_epochs", None)

    actual = [
        epoch for epoch in range(1, 25) if should_evaluate_test(formal_config, epoch)
    ]

    assert actual == [24]


@pytest.mark.parametrize(
    ("pilot", "formal", "smoke"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, True),
    ],
)
def test_disabled_test_schedule(
    formal_config,
    pilot,
    formal,
    smoke,
):
    """Disable scheduled testing outside full formal runs."""
    formal_config["training"]["pilot"] = pilot
    formal_config["training"]["formal_benchmark"] = formal
    formal_config["benchmark"]["test_interval_epochs"] = 4

    assert not any(
        should_evaluate_test(
            formal_config,
            epoch,
            smoke_test=smoke,
        )
        for epoch in range(1, 25)
    )
