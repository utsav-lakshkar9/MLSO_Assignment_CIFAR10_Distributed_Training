"""Unit tests for CIFAR-10 data-loading utilities."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import (
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

from src.config import load_config
from src.dataset import (
    CIFAR10_CLASSES,
    create_test_loader,
    create_train_loader,
    get_dataset_statistics,
    get_datasets,
    get_transforms,
    seed_worker,
)


@pytest.fixture(name="config")
def fixture_config():
    """Provide a lightweight configuration for tests."""
    settings = load_config()
    settings["data"]["num_workers"] = 0
    settings["training"]["global_batch_size"] = 8

    return settings


@pytest.fixture(name="dummy_dataset")
def fixture_dummy_dataset():
    """Create synthetic CIFAR-10-shaped samples."""
    images = torch.zeros(32, 3, 32, 32)
    labels = torch.arange(32) % 10

    return TensorDataset(images, labels)


def test_class_names():
    """Verify the CIFAR-10 class count."""
    assert len(CIFAR10_CLASSES) == 10
    assert len(set(CIFAR10_CLASSES)) == 10


def test_training_transforms():
    """Verify training augmentation and normalization."""
    pipeline = get_transforms(train=True)

    assert len(pipeline.transforms) == 4
    assert isinstance(
        pipeline.transforms[0],
        transforms.RandomCrop,
    )
    assert isinstance(
        pipeline.transforms[1],
        transforms.RandomHorizontalFlip,
    )


def test_evaluation_transforms():
    """Verify evaluation excludes random augmentation."""
    pipeline = get_transforms(train=False)

    assert len(pipeline.transforms) == 2
    assert isinstance(
        pipeline.transforms[0],
        transforms.ToTensor,
    )
    assert isinstance(
        pipeline.transforms[1],
        transforms.Normalize,
    )


@pytest.mark.parametrize("train", [True, False])
def test_transform_output_shape(train):
    """Verify transformed images have valid tensor shapes."""
    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))

    output = get_transforms(train=train)(image)

    assert output.shape == (3, 32, 32)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()


def test_get_datasets(config):
    """Verify official split arguments without downloading."""
    with patch("src.dataset.datasets.CIFAR10") as mocked:
        mocked.side_effect = ["train", "test"]

        train, test = get_datasets(config)

        assert train == "train"
        assert test == "test"
        assert mocked.call_count == 2

        calls = mocked.call_args_list

        assert calls[0].kwargs["train"] is True
        assert calls[1].kwargs["train"] is False


def test_baseline_loader(config, dummy_dataset):
    """Verify single-worker training loader."""
    loader = create_train_loader(
        dummy_dataset,
        config,
        device=torch.device("cpu"),
    )

    assert loader.batch_size == 8
    assert isinstance(loader.sampler, RandomSampler)
    assert loader.drop_last is True
    assert loader.pin_memory is False
    assert len(loader) == 4

    images, labels = next(iter(loader))

    assert images.shape == (8, 3, 32, 32)
    assert labels.shape == (8,)


@pytest.mark.parametrize("world_size", [2, 4])
def test_distributed_loader(config, dummy_dataset, world_size):
    """Verify distributed local batch sizes."""
    loader = create_train_loader(
        dummy_dataset,
        config,
        device=torch.device("cpu"),
        rank=0,
        world_size=world_size,
    )

    assert isinstance(
        loader.sampler,
        DistributedSampler,
    )
    assert loader.batch_size == 8 // world_size
    assert len(loader) == 4


def test_distributed_partitions(config, dummy_dataset):
    """Verify ranks receive disjoint sample partitions."""
    partitions = []

    for rank in range(2):
        loader = create_train_loader(
            dummy_dataset,
            config,
            device=torch.device("cpu"),
            rank=rank,
            world_size=2,
        )

        partitions.append(set(loader.sampler))

    assert not partitions[0] & partitions[1]
    assert len(partitions[0] | partitions[1]) == 32


@pytest.mark.parametrize(
    ("rank", "world_size"),
    [(-1, 2), (2, 2), (0, 0)],
)
def test_invalid_rank(config, dummy_dataset, rank, world_size):
    """Reject invalid distributed configurations."""
    with pytest.raises(ValueError, match="Invalid rank"):
        create_train_loader(
            dummy_dataset,
            config,
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
        )


def test_test_loader(config, dummy_dataset):
    """Verify deterministic evaluation sample ordering."""
    loader = create_test_loader(
        dummy_dataset,
        config,
        device=torch.device("cpu"),
    )

    assert isinstance(loader.sampler, SequentialSampler)
    assert loader.drop_last is False
    assert loader.pin_memory is False
    assert loader.batch_size == 8


def test_incomplete_test_batch(config):
    """Verify evaluation preserves incomplete batches."""
    dataset = TensorDataset(
        torch.zeros(10, 3, 32, 32),
        torch.zeros(10, dtype=torch.long),
    )

    loader = create_test_loader(
        dataset,
        config,
        device=torch.device("cpu"),
    )

    assert len(loader) == 2
    assert sum(len(labels) for _, labels in loader) == 10


def test_cuda_pin_memory(config, dummy_dataset):
    """Verify CUDA loaders enable configured pinning."""
    device = torch.device("cuda")

    train_loader = create_train_loader(
        dummy_dataset,
        config,
        device=device,
    )

    test_loader = create_test_loader(
        dummy_dataset,
        config,
        device=device,
    )

    assert train_loader.pin_memory is True
    assert test_loader.pin_memory is True


def test_disabled_pin_memory(config, dummy_dataset):
    """Verify pinning can be explicitly disabled."""
    config["data"]["pin_memory"] = False

    train_loader = create_train_loader(
        dummy_dataset,
        config,
        device=torch.device("cuda"),
    )

    test_loader = create_test_loader(
        dummy_dataset,
        config,
        device=torch.device("cuda"),
    )

    assert train_loader.pin_memory is False
    assert test_loader.pin_memory is False


def test_seed_worker():
    """Verify worker seed initialization."""
    with (
        patch("src.dataset.np.random.seed") as numpy_seed,
        patch("src.dataset.random.seed") as python_seed,
        patch(
            "src.dataset.torch.initial_seed",
            return_value=42,
        ),
    ):
        seed_worker(0)

        numpy_seed.assert_called_once_with(42)
        python_seed.assert_called_once_with(42)


def test_dataset_statistics():
    """Verify class distribution calculation."""

    class MockDataset(SimpleNamespace):
        """Minimal dataset supporting length and targets."""

        def __len__(self):
            return len(self.targets)

    dataset = MockDataset(
        targets=list(range(10)) * 5,
    )

    statistics = get_dataset_statistics(dataset)

    assert statistics["total_samples"] == 50
    assert statistics["num_classes"] == 10
    assert statistics["image_shape"] == [3, 32, 32]
    assert all(count == 5 for count in statistics["class_distribution"].values())
