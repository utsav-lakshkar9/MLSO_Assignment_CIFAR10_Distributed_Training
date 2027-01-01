"""Tests for hardware-specific DataLoader worker resolution."""

import pytest
import torch
from torch.utils.data import TensorDataset

from src.config import load_config
from src.dataset import (
    create_test_loader,
    create_train_loader,
    resolve_num_workers,
)


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("cpu", 0),
        ("mps", 0),
        ("cuda", 2),
        ("cuda:0", 2),
        ("cuda:1", 2),
    ],
)
def test_automatic_worker_resolution(device_name, expected):
    """Resolve automatic workers using the actual device."""
    config = load_config()
    config["data"]["num_workers"] = "auto"

    assert (
        resolve_num_workers(
            config,
            torch.device(device_name),
        )
        == expected
    )


@pytest.mark.parametrize("workers", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("device_name", ["cpu", "mps", "cuda"])
def test_explicit_worker_resolution(workers, device_name):
    """Preserve explicit worker settings on every device."""
    config = load_config()
    config["data"]["num_workers"] = workers

    assert (
        resolve_num_workers(
            config,
            torch.device(device_name),
        )
        == workers
    )


@pytest.fixture(name="dataset")
def fixture_dataset():
    """Provide lightweight synthetic classification data."""
    return TensorDataset(
        torch.zeros(32, 3, 32, 32),
        torch.arange(32) % 10,
    )


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("cpu", 0),
        ("mps", 0),
        ("cuda", 2),
    ],
)
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_training_loader_auto_workers(
    dataset,
    device_name,
    expected,
    world_size,
):
    """Apply automatic worker settings to training loaders."""
    config = load_config()
    config["data"]["num_workers"] = "auto"
    config["training"]["global_batch_size"] = 8

    loader = create_train_loader(
        dataset,
        config,
        device=torch.device(device_name),
        rank=0,
        world_size=world_size,
    )

    assert loader.num_workers == expected
    assert loader.batch_size == 8 // world_size
    assert loader.drop_last is True


@pytest.mark.parametrize(
    ("device_name", "expected"),
    [
        ("cpu", 0),
        ("mps", 0),
        ("cuda", 2),
    ],
)
def test_evaluation_loader_auto_workers(
    dataset,
    device_name,
    expected,
):
    """Apply automatic worker settings to evaluation loaders."""
    config = load_config()
    config["data"]["num_workers"] = "auto"

    loader = create_test_loader(
        dataset,
        config,
        device=torch.device(device_name),
    )

    assert loader.num_workers == expected
    assert loader.drop_last is False


def test_worker_resolution_preserves_config():
    """Resolve workers without modifying the supplied configuration."""
    config = load_config()
    config["data"]["num_workers"] = "auto"

    resolve_num_workers(config, torch.device("mps"))

    assert config["data"]["num_workers"] == "auto"


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_explicit_loader_workers(dataset, workers):
    """Preserve explicit settings in both loader factories."""
    config = load_config()
    config["data"]["num_workers"] = workers

    device = torch.device("cpu")

    train_loader = create_train_loader(
        dataset,
        config,
        device=device,
    )

    evaluation_loader = create_test_loader(
        dataset,
        config,
        device=device,
    )

    assert train_loader.num_workers == workers
    assert evaluation_loader.num_workers == workers
