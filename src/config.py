"""Load and validate experiment configurations."""

import math
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def is_positive_integer(value: Any) -> bool:
    """Check for a strictly positive integer."""
    return (isinstance(value, int) and not isinstance(value, bool)) and value > 0


def is_nonnegative_integer(value: Any) -> bool:
    """Check for a nonnegative integer."""
    return (isinstance(value, int) and not isinstance(value, bool)) and value >= 0


def is_worker_setting(value: Any) -> bool:
    """Check for an automatic or explicit worker count."""
    return value == "auto" or is_nonnegative_integer(value)


def is_finite_number(value: Any) -> bool:
    """Check for a finite real number excluding Booleans."""
    if isinstance(value, int) and not isinstance(value, bool):
        return True

    return isinstance(value, float) and math.isfinite(value)


def is_positive_number(value: Any) -> bool:
    """Check for a positive finite number."""
    return is_finite_number(value) and value > 0


def is_nonnegative_number(value: Any) -> bool:
    """Check for a nonnegative finite number."""
    return is_finite_number(value) and value >= 0


def is_nonempty_string(value: Any) -> bool:
    """Check for a nonempty string."""
    return isinstance(value, str) and bool(value.strip())


def is_boolean(value: Any) -> bool:
    """Check for an actual Boolean value."""
    return isinstance(value, bool)


def is_seed(value: Any) -> bool:
    """Check for a NumPy-compatible random seed."""
    return is_nonnegative_integer(value) and value <= 2**32 - 1


def is_validation_fraction(value: Any) -> bool:
    """Check for a valid training-validation split fraction."""
    return is_finite_number(value) and 0 < value < 1


def is_momentum(value: Any) -> bool:
    """Check for a valid finite SGD momentum."""
    return is_finite_number(value) and 0 <= value <= 1


def one_of(*allowed):
    """Create a validator for supported values."""
    return lambda value: value in allowed


CONFIG_SCHEMA = {
    "project": {
        "name": (
            is_nonempty_string,
            "Project name must be nonempty.",
        ),
        "seed": (
            is_seed,
            "Seed must be an integer between 0 and 2**32 - 1.",
        ),
    },
    "data": {
        "root": (
            is_nonempty_string,
            "Dataset root must be nonempty.",
        ),
        "dataset": (
            one_of("CIFAR10"),
            "Only CIFAR10 is supported.",
        ),
        "num_classes": (
            lambda value: (isinstance(value, int) and not isinstance(value, bool))
            and value == 10,
            "CIFAR-10 requires exactly 10 classes.",
        ),
        "image_size": (
            lambda value: (isinstance(value, int) and not isinstance(value, bool))
            and value == 32,
            "CIFAR-10 image size must be 32.",
        ),
        "num_workers": (
            is_worker_setting,
            "DataLoader workers must be nonnegative integers or auto.",
        ),
        "download": (
            is_boolean,
            "Download must be Boolean.",
        ),
        "pin_memory": (
            is_boolean,
            "Pin memory must be Boolean.",
        ),
    },
    "model": {
        "name": (
            one_of("resnet18"),
            "Unsupported model architecture.",
        ),
        "pretrained": (
            lambda value: value is False,
            "Pretrained weights are not supported.",
        ),
    },
    "training": {
        "epochs": (
            is_positive_integer,
            "Epochs must be positive integers.",
        ),
        "global_batch_size": (
            is_positive_integer,
            "Global batch size must be a positive integer.",
        ),
        "learning_rate": (
            is_positive_number,
            "Learning rate must be positive and finite.",
        ),
        "momentum": (
            is_momentum,
            "Momentum must be finite and between 0 and 1.",
        ),
        "weight_decay": (
            is_nonnegative_number,
            "Weight decay must be nonnegative and finite.",
        ),
        "optimizer": (
            one_of("sgd"),
            "Unsupported optimizer.",
        ),
        "scheduler": (
            one_of("cosine_annealing"),
            "Unsupported scheduler.",
        ),
        "loss_function": (
            one_of("cross_entropy"),
            "Unsupported loss function.",
        ),
        "precision": (
            one_of("fp32"),
            "Only FP32 is supported in the initial baseline.",
        ),
        "device": (
            one_of("auto", "cpu", "mps", "cuda"),
            "Unsupported device.",
        ),
        "deterministic": (
            is_boolean,
            "Deterministic must be Boolean.",
        ),
    },
    "distributed": {
        "world_size": (
            is_positive_integer,
            "World size must be a positive integer.",
        ),
        "backend": (
            one_of("auto", "gloo", "nccl"),
            "Unsupported distributed backend.",
        ),
        "strategy": (
            one_of("ddp"),
            "Unsupported distributed strategy.",
        ),
    },
    "benchmark": {
        "repetitions": (
            is_positive_integer,
            "Benchmark repetitions must be positive integers.",
        ),
        "warmup_epochs": (
            is_nonnegative_integer,
            "Warmup epochs must be nonnegative integers.",
        ),
        "profile_communication": (
            is_boolean,
            "Communication profiling must be Boolean.",
        ),
    },
    "smoke_test": {
        "epochs": (
            is_positive_integer,
            "Smoke-test epochs must be positive integers.",
        ),
        "max_batches": (
            is_positive_integer,
            "Smoke-test batches must be positive integers.",
        ),
    },
    "output": {
        "results_dir": (
            is_nonempty_string,
            "Results directory must be nonempty.",
        ),
        "checkpoint_dir": (
            is_nonempty_string,
            "Checkpoint directory must be nonempty.",
        ),
        "save_checkpoint": (
            is_boolean,
            "Save checkpoint must be Boolean.",
        ),
        "log_interval": (
            is_positive_integer,
            "Log interval must be a positive integer.",
        ),
    },
}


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


def validate_section(
    section_name: str,
    section: dict[str, Any],
) -> None:
    """Validate required fields in a configuration section."""
    if not isinstance(section, dict):
        raise ValueError(
            f"Configuration section {section_name} " "must be a dictionary."
        )

    for key, (validator, message) in CONFIG_SCHEMA[section_name].items():
        if key not in section:
            raise ValueError(f"Missing configuration field: " f"{section_name}.{key}")

        if not validator(section[key]):
            raise ValueError(f"{section_name}.{key}: {message}")


def validate_config(config: dict[str, Any]) -> None:
    """Validate configuration structure and parameter values."""
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary.")

    missing_sections = CONFIG_SCHEMA.keys() - config.keys()

    if missing_sections:
        raise ValueError(
            "Missing configuration sections: " f"{sorted(missing_sections)}"
        )

    for section_name in CONFIG_SCHEMA:
        validate_section(
            section_name,
            config[section_name],
        )

    if not is_boolean(config["training"].get("pilot", False)):
        raise ValueError("training.pilot: Pilot mode must be Boolean.")

    formal = config["training"].get("formal_benchmark", False)

    if not is_boolean(formal):
        raise ValueError(
            "training.formal_benchmark: Formal benchmark mode must be Boolean."
        )

    if formal and config["training"].get("pilot", False):
        raise ValueError("Pilot and formal benchmark modes are mutually exclusive.")

    interval = config["benchmark"].get("test_interval_epochs", 0)

    if not is_nonnegative_integer(interval):
        raise ValueError(
            "benchmark.test_interval_epochs: Must be a nonnegative integer."
        )

    fraction = config["data"].get("validation_fraction", 0.1)

    if not is_validation_fraction(fraction):
        raise ValueError(
            "data.validation_fraction: Must be finite and between 0 and 1."
        )

    get_local_batch_size(
        config["training"]["global_batch_size"],
        config["distributed"]["world_size"],
    )


def should_evaluate_test(
    config: dict[str, Any],
    epoch: int,
    *,
    smoke_test: bool = False,
) -> bool:
    """Determine whether a formal test evaluation is scheduled."""
    if smoke_test or not config["training"].get("formal_benchmark", False):
        return False

    if epoch == config["training"]["epochs"]:
        return True

    interval = config["benchmark"].get("test_interval_epochs", 0)

    return interval > 0 and epoch % interval == 0


def get_local_batch_size(
    global_batch_size: int,
    world_size: int,
) -> int:
    """Calculate per-worker batch size for strong scaling."""
    if not is_positive_integer(global_batch_size):
        raise ValueError("Global batch size must be a positive integer.")

    if not is_positive_integer(world_size):
        raise ValueError("World size must be a positive integer.")

    if global_batch_size % world_size != 0:
        raise ValueError("Global batch size must be divisible by world size.")

    return global_batch_size // world_size
