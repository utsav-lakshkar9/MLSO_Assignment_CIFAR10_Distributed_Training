"""Load and validate experiment configurations."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """Load a YAML configuration and validate its contents."""
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    validate_config(config)

    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate required sections and training parameters."""
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")

    required_sections = {
        "project",
        "data",
        "model",
        "training",
        "distributed",
        "benchmark",
        "smoke_test",
        "output",
    }

    missing_sections = required_sections - config.keys()

    if missing_sections:
        raise ValueError(
            f"Missing configuration sections: " f"{sorted(missing_sections)}"
        )

    training = config["training"]
    distributed = config["distributed"]
    data = config["data"]

    if training["epochs"] <= 0:
        raise ValueError("Epochs must be positive.")

    if training["global_batch_size"] <= 0:
        raise ValueError("Global batch size must be positive.")

    if training["learning_rate"] <= 0:
        raise ValueError("Learning rate must be positive.")

    if distributed["world_size"] <= 0:
        raise ValueError("World size must be positive.")

    if data["num_workers"] < 0:
        raise ValueError("DataLoader workers cannot be negative.")

    if data["num_classes"] != 10:
        raise ValueError("CIFAR-10 requires exactly 10 classes.")

    if data["image_size"] != 32:
        raise ValueError("CIFAR-10 image size must be 32.")

    if training["device"] not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("Unsupported device.")

    if training["precision"] != "fp32":
        raise ValueError("Only FP32 is supported in the initial baseline.")

    get_local_batch_size(
        training["global_batch_size"],
        distributed["world_size"],
    )


def get_local_batch_size(
    global_batch_size: int,
    world_size: int,
) -> int:
    """Calculate per-worker batch size for strong scaling."""
    if global_batch_size <= 0:
        raise ValueError("Global batch size must be positive.")

    if world_size <= 0:
        raise ValueError("World size must be positive.")

    if global_batch_size % world_size != 0:
        raise ValueError("Global batch size must be divisible by world size.")

    return global_batch_size // world_size
