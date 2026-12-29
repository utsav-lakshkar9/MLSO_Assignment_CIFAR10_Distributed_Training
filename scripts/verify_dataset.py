"""Download CIFAR-10 and verify the dataset pipeline."""

import json
from pathlib import Path

from src.config import load_config
from src.dataset import (
    create_test_loader,
    create_train_loader,
    get_dataset_statistics,
    get_datasets,
)
from src.utils import get_device, set_seed


def main() -> None:
    """Validate real CIFAR-10 datasets and data loaders."""
    config = load_config()
    device = get_device()

    set_seed(config["project"]["seed"])

    print("Selected device:", device)
    print("Loading CIFAR-10 datasets...")

    train_dataset, test_dataset = get_datasets(config)

    train_stats = get_dataset_statistics(train_dataset)
    test_stats = get_dataset_statistics(test_dataset)

    print("\nTraining dataset:")
    print(json.dumps(train_stats, indent=2))

    print("\nTest dataset:")
    print(json.dumps(test_stats, indent=2))

    train_loader = create_train_loader(
        train_dataset,
        config,
        device=device,
    )

    test_loader = create_test_loader(
        test_dataset,
        config,
        device=device,
    )

    images, labels = next(iter(train_loader))

    print("\nTraining batch shape:", images.shape)
    print("Training label shape:", labels.shape)
    print("Training batches:", len(train_loader))
    print("Test batches:", len(test_loader))

    assert len(train_dataset) == 50000
    assert len(test_dataset) == 10000
    assert images.shape == (128, 3, 32, 32)
    assert labels.shape == (128,)

    output = {
        "training": train_stats,
        "test": test_stats,
        "global_batch_size": (config["training"]["global_batch_size"]),
        "training_batches": len(train_loader),
        "test_batches": len(test_loader),
        "training_batch_shape": list(images.shape),
        "training_samples_per_epoch": (len(train_loader) * train_loader.batch_size),
    }

    output_path = Path("results/dataset_summary.json")

    output_path.write_text(
        json.dumps(output, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nDataset verification successful.")
    print("Statistics saved to:", output_path)


if __name__ == "__main__":
    main()
