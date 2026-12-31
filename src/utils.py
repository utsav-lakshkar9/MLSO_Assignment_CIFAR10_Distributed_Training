"""Shared utilities for training and benchmarking."""

import platform
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(
    seed: int = 42,
    deterministic: bool = False,
) -> None:
    """Seed random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_device(
    requested_device: str = "auto",
) -> torch.device:
    """Select an available training device."""
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")

        if torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

    elif requested_device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is not available.")

    elif requested_device != "cpu":
        raise ValueError(f"Unsupported device: {requested_device}")

    return torch.device(requested_device)


def synchronize_device(device: torch.device) -> None:
    """Wait for asynchronous device operations to finish."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()


def get_system_info() -> dict[str, Any]:
    """Collect basic hardware and software information."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "torch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_devices": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ],
        "mps_available": torch.backends.mps.is_available(),
        "distributed_available": (torch.distributed.is_available()),
        "gloo_available": (torch.distributed.is_gloo_available()),
        "nccl_available": (torch.distributed.is_nccl_available()),
    }


def _run_git(directory: Path, *arguments: str) -> str:
    """Execute a read-only Git command with a bounded timeout."""
    result = subprocess.run(
        ["git", "-C", str(directory), *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    return result.stdout.strip()


def get_git_info(
    repository: Path | None = None,
) -> dict[str, Any]:
    """Collect Git provenance without requiring Git availability."""
    directory = (
        repository if repository is not None else Path(__file__).resolve().parents[1]
    )

    try:
        commit = _run_git(directory, "rev-parse", "HEAD")
        branch = _run_git(directory, "branch", "--show-current")
        status = _run_git(
            directory,
            "status",
            "--porcelain",
            "--untracked-files=normal",
        )
    except (OSError, subprocess.SubprocessError):
        return {
            "available": False,
            "commit": None,
            "branch": None,
            "dirty": None,
        }

    return {
        "available": True,
        "commit": commit,
        "branch": branch or None,
        "dirty": bool(status),
    }
