"""Development diagnostic for DataLoader reproducibility."""

from copy import deepcopy
from itertools import islice

import torch

from src.config import load_config
from src.dataset import (
    create_test_loader,
    create_train_loader,
    get_datasets,
)
from src.utils import set_seed


def capture_batches(dataset, config, *, training=True):
    """Capture three batches using the configured random seed."""
    set_seed(config["project"]["seed"])

    factory = create_train_loader if training else create_test_loader

    loader = factory(
        dataset,
        config,
        device=torch.device("cpu"),
    )

    return [(images.clone(), labels.clone()) for images, labels in islice(loader, 3)]


def batches_equal(first, second):
    """Compare image tensors and labels exactly."""
    return len(first) == len(second) and all(
        torch.equal(images_a, images_b) and torch.equal(labels_a, labels_b)
        for (images_a, labels_a), (images_b, labels_b) in zip(
            first, second, strict=True
        )
    )


def check_baseline(dataset, config):
    """Verify training shuffle and augmentation reproducibility."""
    first = capture_batches(dataset, config)
    second = capture_batches(dataset, config)

    assert batches_equal(first, second)

    print("Same-seed training batches: PASSED")

    different = deepcopy(config)
    different["project"]["seed"] += 1

    third = capture_batches(dataset, different)

    assert not batches_equal(first, third)

    print("Different-seed training batches: PASSED")


def get_rank_sampler(dataset, config, rank, world_size):
    """Construct the distributed sampler for a rank."""
    loader = create_train_loader(
        dataset,
        config,
        device=torch.device("cpu"),
        rank=rank,
        world_size=world_size,
    )

    return loader.sampler


def check_distributed(dataset, config, world_size):
    """Verify distributed partitioning and epoch shuffling."""
    samplers = [
        get_rank_sampler(dataset, config, rank, world_size)
        for rank in range(world_size)
    ]

    first = [list(sampler) for sampler in samplers]

    repeated = [
        list(get_rank_sampler(dataset, config, rank, world_size))
        for rank in range(world_size)
    ]

    assert first == repeated

    partitions = [set(indices) for indices in first]

    assert len({len(indices) for indices in first}) == 1

    assert sum(map(len, partitions)) == len(set().union(*partitions))

    expected = (len(dataset) // world_size) * world_size

    assert len(set().union(*partitions)) == expected

    print(f"\nWorld size: {world_size}")
    print("Samples per rank:", len(first[0]))
    print("Total unique samples:", expected)
    print("Repeatable rank partitions: PASSED")
    print("Equal partition sizes: PASSED")
    print("Non-overlapping partitions: PASSED")

    for sampler in samplers:
        sampler.set_epoch(1)

    next_epoch = [list(sampler) for sampler in samplers]

    assert all(
        previous != current for previous, current in zip(first, next_epoch, strict=True)
    )

    assert sum(len(set(indices)) for indices in next_epoch) == len(
        set().union(*map(set, next_epoch))
    )

    for sampler in samplers:
        sampler.set_epoch(0)

    assert first == [list(sampler) for sampler in samplers]

    print("Epoch-dependent shuffling: PASSED")
    print("Epoch reset reproducibility: PASSED")


def check_evaluation(dataset, config):
    """Verify seed-independent evaluation batches."""
    first = capture_batches(dataset, config, training=False)

    different = deepcopy(config)
    different["project"]["seed"] += 1

    second = capture_batches(dataset, different, training=False)

    assert batches_equal(first, second)

    print("\nEvaluation batch reproducibility: PASSED")
    print("Seed-independent evaluation: PASSED")


def main():
    """Run the DataLoader reproducibility diagnostic."""
    config = load_config()

    config["data"]["download"] = False

    train_dataset, test_dataset = get_datasets(config)

    print("=" * 60)
    print("DATALOADER REPRODUCIBILITY VALIDATION")
    print("=" * 60)

    print("Seed:", config["project"]["seed"])
    print("Workers:", config["data"]["num_workers"])
    print("Training samples:", len(train_dataset))
    print("Evaluation samples:", len(test_dataset))

    check_baseline(train_dataset, config)

    for world_size in (2, 4):
        check_distributed(train_dataset, config, world_size)

    check_evaluation(test_dataset, config)

    print("\nALL DATALOADER CHECKS: PASSED")


if __name__ == "__main__":
    main()
