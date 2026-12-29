"""CIFAR-10 model architecture and model statistics."""

from typing import Any

from torch import nn
from torchvision.models import resnet18


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build a ResNet-18 model adapted for CIFAR-10."""
    model_config = config["model"]
    data_config = config["data"]

    if model_config["name"] != "resnet18":
        raise ValueError("Unsupported model architecture.")

    if model_config["pretrained"]:
        raise ValueError("Pretrained weights are not supported.")

    model = resnet18(
        weights=None,
        num_classes=data_config["num_classes"],
    )

    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False,
    )

    model.maxpool = nn.Identity()

    nn.init.kaiming_normal_(
        model.conv1.weight,
        mode="fan_out",
        nonlinearity="relu",
    )

    return model


def count_parameters(
    model: nn.Module,
    trainable_only: bool = False,
) -> int:
    """Count total or trainable model parameters."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )


def get_model_statistics(
    model: nn.Module,
) -> dict[str, Any]:
    """Collect model parameter and memory statistics."""
    total_parameters = count_parameters(model)

    trainable_parameters = count_parameters(
        model,
        trainable_only=True,
    )

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )

    buffer_bytes = sum(
        buffer.numel() * buffer.element_size() for buffer in model.buffers()
    )

    return {
        "architecture": model.__class__.__name__,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "non_trainable_parameters": (total_parameters - trainable_parameters),
        "parameter_memory_bytes": parameter_bytes,
        "parameter_memory_mib": (parameter_bytes / (1024**2)),
        "buffer_memory_bytes": buffer_bytes,
        "model_state_memory_mib": ((parameter_bytes + buffer_bytes) / (1024**2)),
    }
