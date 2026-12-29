"""Verify CIFAR-10 model execution on available devices."""

import json
from pathlib import Path

import torch
from torch import nn

from src.config import load_config
from src.model import build_model, get_model_statistics
from src.utils import (
    get_device,
    get_system_info,
    set_seed,
    synchronize_device,
)


def verify_device(config, device):
    """Verify forward and backward execution on a device."""
    set_seed(config["project"]["seed"])

    model = build_model(config).to(device)
    model.train()

    images = torch.randn(
        4,
        3,
        32,
        32,
        device=device,
    )

    labels = torch.tensor(
        [0, 1, 2, 3],
        device=device,
    )

    criterion = nn.CrossEntropyLoss()

    outputs = model(images)
    loss = criterion(outputs, labels)

    loss.backward()
    synchronize_device(device)

    assert outputs.shape == (4, 10)
    assert torch.isfinite(outputs).all()
    assert torch.isfinite(loss)

    gradients_valid = all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert gradients_valid

    result = {
        "device": str(device),
        "input_shape": list(images.shape),
        "output_shape": list(outputs.shape),
        "loss": float(loss.item()),
        "forward_pass": "passed",
        "backward_pass": "passed",
        "gradients_valid": gradients_valid,
    }

    print(json.dumps(result, indent=2))

    return result


def main():
    """Verify model architecture and device compatibility."""
    config = load_config()
    model = build_model(config)

    statistics = get_model_statistics(model)

    print("Model statistics:")
    print(json.dumps(statistics, indent=2))

    devices = [torch.device("cpu")]
    selected_device = get_device()

    if selected_device.type != "cpu":
        devices.append(selected_device)

    verification_results = []

    for device in devices:
        print(f"\nVerifying model on {device}:")

        verification_results.append(verify_device(config, device))

    output = {
        "model": statistics,
        "verification": verification_results,
        "system": get_system_info(),
    }

    output_path = Path("results/model_summary.json")

    output_path.write_text(
        json.dumps(output, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nModel verification successful.")
    print("Statistics saved to:", output_path)


if __name__ == "__main__":
    main()
