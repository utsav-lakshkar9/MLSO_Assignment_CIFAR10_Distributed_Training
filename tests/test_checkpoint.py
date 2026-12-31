"""Tests for model checkpoint persistence."""

import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)


def test_checkpoint_roundtrip(tmp_path):
    """Verify model, optimizer and scheduler persistence."""
    model = nn.Linear(4, 2)

    optimizer = SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=10,
    )

    inputs = torch.randn(3, 4)
    labels = torch.tensor([0, 1, 0])

    loss = nn.CrossEntropyLoss()(
        model(inputs),
        labels,
    )

    loss.backward()
    optimizer.step()
    scheduler.step()

    metrics = {
        "epoch": 1,
        "loss": loss.item(),
        "accuracy": 50.0,
    }

    path = tmp_path / "checkpoints" / "latest.pt"

    assert (
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            metrics=metrics,
        )
        == path
    )
    assert path.is_file()
    assert not path.with_suffix(".pt.tmp").exists()

    checkpoint = load_checkpoint(path)

    assert checkpoint["format_version"] == 1
    assert checkpoint["epoch"] == 1
    assert checkpoint["metrics"] == metrics

    restored_model = nn.Linear(4, 2)

    restored_model.load_state_dict(checkpoint["model_state_dict"])

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
        strict=True,
    ):
        assert torch.equal(original, restored)

    restored_optimizer = SGD(
        restored_model.parameters(),
        lr=0.1,
        momentum=0.9,
    )

    restored_scheduler = CosineAnnealingLR(
        restored_optimizer,
        T_max=10,
    )

    restored_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    restored_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    assert restored_scheduler.state_dict() == (scheduler.state_dict())

    assert restored_optimizer.param_groups[0]["lr"] == (optimizer.param_groups[0]["lr"])

    for original, restored in zip(
        optimizer.state.values(),
        restored_optimizer.state.values(),
        strict=True,
    ):
        assert torch.equal(
            original["momentum_buffer"],
            restored["momentum_buffer"],
        )


def test_checkpoint_replacement(tmp_path):
    """Verify latest checkpoint replacement."""
    model = nn.Linear(4, 2)
    optimizer = SGD(model.parameters(), lr=0.1)

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=10,
    )

    path = tmp_path / "latest.pt"

    for epoch in (1, 2):
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            metrics={"epoch": epoch},
        )

    checkpoint = load_checkpoint(
        path,
        device="cpu",
    )

    assert checkpoint["epoch"] == 2
    assert len(list(tmp_path.glob("*.pt"))) == 1
    assert not path.with_suffix(".pt.tmp").exists()
