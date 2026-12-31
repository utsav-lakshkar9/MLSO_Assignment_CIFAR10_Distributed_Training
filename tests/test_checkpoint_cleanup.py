"""Tests for checkpoint cleanup after persistence failures."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from src.checkpoint import save_checkpoint


@pytest.fixture(name="checkpoint_components")
def fixture_checkpoint_components():
    """Provide lightweight checkpoint training components."""
    model = nn.Linear(4, 2)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)

    return {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "metrics": {"epoch": 1},
    }


@pytest.mark.parametrize(
    "error_type",
    [OSError, RuntimeError, KeyboardInterrupt],
)
def test_failed_initial_write_cleanup(tmp_path, checkpoint_components, error_type):
    """Remove partial files after unsuccessful initial writes."""
    destination = tmp_path / "latest.pt"

    def fail_save(_state, path):
        """Simulate an incomplete checkpoint write."""
        Path(path).write_bytes(b"incomplete")
        raise error_type("Checkpoint failure")

    with (
        patch(
            "src.checkpoint.torch.save",
            side_effect=fail_save,
        ),
        pytest.raises(error_type, match="Checkpoint failure"),
    ):
        save_checkpoint(
            destination,
            **checkpoint_components,
        )

    assert not destination.exists()
    assert not destination.with_suffix(".pt.tmp").exists()


def test_failure_before_temporary_creation(tmp_path, checkpoint_components):
    """Handle failures before a temporary file exists."""
    destination = tmp_path / "latest.pt"

    with (
        patch(
            "src.checkpoint.torch.save",
            side_effect=OSError("Write unavailable"),
        ),
        pytest.raises(OSError, match="Write unavailable"),
    ):
        save_checkpoint(
            destination,
            **checkpoint_components,
        )

    assert not destination.exists()
    assert not destination.with_suffix(".pt.tmp").exists()


def test_checkpoint_replacement_failure(tmp_path, checkpoint_components):
    """Preserve the previous checkpoint if replacement fails."""
    destination = tmp_path / "latest.pt"

    save_checkpoint(
        destination,
        **checkpoint_components,
    )

    original_content = destination.read_bytes()

    with (
        patch.object(
            Path,
            "replace",
            side_effect=OSError("Replacement failed"),
        ),
        pytest.raises(OSError, match="Replacement failed"),
    ):
        save_checkpoint(
            destination,
            **checkpoint_components,
        )

    assert destination.read_bytes() == original_content
    assert not destination.with_suffix(".pt.tmp").exists()


def test_cleanup_failure_preserves_original_error(tmp_path, checkpoint_components):
    """Preserve the write error if temporary cleanup fails."""
    destination = tmp_path / "latest.pt"
    original_error = OSError("Original write failure")

    def fail_save(_state, path):
        """Create a partial file before raising the write error."""
        Path(path).write_bytes(b"incomplete")
        raise original_error

    with (
        patch(
            "src.checkpoint.torch.save",
            side_effect=fail_save,
        ),
        patch.object(
            Path,
            "unlink",
            side_effect=PermissionError("Cleanup denied"),
        ),
        pytest.raises(OSError) as captured,
    ):
        save_checkpoint(
            destination,
            **checkpoint_components,
        )

    assert captured.value is original_error

    assert captured.value.__notes__ == ["Checkpoint cleanup failed: Cleanup denied"]

    assert not destination.exists()
    assert destination.with_suffix(".pt.tmp").exists()
