"""Model checkpoint persistence utilities."""

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler,
    metrics: dict[str, Any],
) -> Path:
    """Persist model and training states atomically."""
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    state = {
        "format_version": 1,
        "epoch": metrics["epoch"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "metrics": dict(metrics),
    }

    temporary = path.with_suffix(path.suffix + ".tmp")

    try:
        torch.save(state, temporary)
        temporary.replace(path)

    except BaseException as error:
        try:
            temporary.unlink(missing_ok=True)

        except OSError as cleanup_error:
            error.add_note(f"Checkpoint cleanup failed: {cleanup_error}")

        raise

    return path


def load_checkpoint(
    path: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Load a trusted training checkpoint."""
    return torch.load(
        path,
        map_location=device,
        weights_only=True,
    )
