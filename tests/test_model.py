"""Unit tests for the CIFAR-10 ResNet-18 model."""

import pytest
import torch
from torch import nn

from src.config import load_config
from src.model import (
    build_model,
    count_parameters,
    get_model_statistics,
)


@pytest.fixture(name="model")
def fixture_model():
    """Provide a fresh CIFAR-10 ResNet-18 model."""
    return build_model(load_config())


def test_model_creation(model):
    """Verify successful model construction."""
    assert isinstance(model, nn.Module)


def test_initial_convolution(model):
    """Verify the CIFAR-10 convolutional stem."""
    assert model.conv1.in_channels == 3
    assert model.conv1.out_channels == 64
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)
    assert model.conv1.bias is None


def test_maxpool_removed(model):
    """Verify the initial max-pooling layer is removed."""
    assert isinstance(model.maxpool, nn.Identity)


def test_residual_layers(model):
    """Verify the ResNet-18 residual block structure."""
    assert len(model.layer1) == 2
    assert len(model.layer2) == 2
    assert len(model.layer3) == 2
    assert len(model.layer4) == 2


def test_classifier(model):
    """Verify the ten-class classification head."""
    assert model.fc.in_features == 512
    assert model.fc.out_features == 10


def test_parameter_count(model):
    """Verify the expected number of parameters."""
    assert count_parameters(model) == 11173962


def test_trainable_parameter_count(model):
    """Verify all parameters are initially trainable."""
    assert count_parameters(
        model,
        trainable_only=True,
    ) == count_parameters(model)


def test_frozen_parameters(model):
    """Verify frozen parameters are excluded when requested."""
    model.conv1.weight.requires_grad_(False)

    assert count_parameters(
        model,
        trainable_only=True,
    ) == (count_parameters(model) - model.conv1.weight.numel())


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_forward_pass(model, batch_size):
    """Verify output dimensions for different batch sizes."""
    model.eval()

    images = torch.randn(batch_size, 3, 32, 32)

    with torch.no_grad():
        outputs = model(images)

    assert outputs.shape == (batch_size, 10)
    assert torch.isfinite(outputs).all()


def test_backward_pass(model):
    """Verify loss computation and gradient propagation."""
    model.train()

    images = torch.randn(2, 3, 32, 32)
    labels = torch.tensor([0, 1])

    criterion = nn.CrossEntropyLoss()

    outputs = model(images)
    loss = criterion(outputs, labels)

    assert torch.isfinite(loss)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_model_statistics(model):
    """Verify model parameter and memory statistics."""
    statistics = get_model_statistics(model)

    assert statistics["architecture"] == "ResNet"
    assert statistics["total_parameters"] == 11173962
    assert statistics["trainable_parameters"] == 11173962
    assert statistics["non_trainable_parameters"] == 0

    assert statistics["parameter_memory_bytes"] == (11173962 * 4)

    assert statistics["parameter_memory_mib"] > 0
    assert statistics["buffer_memory_bytes"] > 0

    assert statistics["model_state_memory_mib"] > statistics["parameter_memory_mib"]


def test_unsupported_architecture():
    """Reject unsupported model architectures."""
    config = load_config()
    config["model"]["name"] = "invalid"

    with pytest.raises(
        ValueError,
        match="Unsupported model",
    ):
        build_model(config)


def test_pretrained_weights_rejected():
    """Reject pretrained weights in the initial experiment."""
    config = load_config()
    config["model"]["pretrained"] = True

    with pytest.raises(
        ValueError,
        match="Pretrained weights",
    ):
        build_model(config)
