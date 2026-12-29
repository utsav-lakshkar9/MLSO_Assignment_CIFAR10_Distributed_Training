"""Tests for common training utilities."""

import random

import numpy as np
import pytest
import torch

from src.utils import (
    get_device,
    get_system_info,
    set_seed,
    synchronize_device,
)


def test_cpu_device():
    """Verify explicit CPU selection."""
    assert get_device("cpu").type == "cpu"


def test_auto_device():
    """Verify automatic device selection."""
    assert get_device("auto").type in {"cpu", "mps", "cuda"}


def test_invalid_device():
    """Reject unsupported device names."""
    with pytest.raises(ValueError):
        get_device("invalid")


def test_seed_reproducibility():
    """Verify repeatable random numbers after reseeding."""
    set_seed(42)

    first_python = random.random()
    first_numpy = np.random.rand()
    first_torch = torch.rand(3)

    set_seed(42)

    assert random.random() == first_python
    assert np.random.rand() == first_numpy
    assert torch.equal(torch.rand(3), first_torch)


def test_cpu_synchronization():
    """Verify CPU synchronization is a safe no-op."""
    synchronize_device(torch.device("cpu"))


def test_system_info():
    """Verify essential environment metadata exists."""
    info = get_system_info()

    assert "python_version" in info
    assert "torch_version" in info
    assert "cuda_available" in info
    assert "mps_available" in info


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is unavailable.",
)
def test_mps_device():
    """Verify MPS selection on supported machines."""
    assert get_device("mps").type == "mps"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable.",
)
def test_cuda_device():
    """Verify CUDA selection on supported machines."""
    assert get_device("cuda").type == "cuda"


def test_auto_cpu_fallback(monkeypatch):
    """Select CPU when accelerators are unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert get_device("auto").type == "cpu"


def test_auto_cuda_selection(monkeypatch):
    """Prefer CUDA when it is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert get_device("auto").type == "cuda"


def test_cuda_unavailable(monkeypatch):
    """Reject explicit CUDA selection when unavailable."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        get_device("cuda")


def test_mps_unavailable(monkeypatch):
    """Reject explicit MPS selection when unavailable."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="MPS"):
        get_device("mps")


def test_mocked_cuda_device(monkeypatch):
    """Verify CUDA device selection without physical hardware."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert get_device("cuda").type == "cuda"


def test_cuda_synchronization(monkeypatch):
    """Verify CUDA synchronization dispatch."""
    calls = []

    monkeypatch.setattr(torch.cuda, "synchronize", calls.append)

    device = torch.device("cuda")
    synchronize_device(device)

    assert calls == [device]


def test_mps_synchronization(monkeypatch):
    """Verify MPS synchronization dispatch."""
    calls = []

    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(True))

    synchronize_device(torch.device("mps"))

    assert calls == [True]


def test_cuda_seed(monkeypatch):
    """Verify CUDA random seed initialization."""
    calls = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", calls.append)

    set_seed(42)

    assert 42 in calls


def test_deterministic_mode():
    """Verify deterministic execution configuration."""
    try:
        set_seed(42, deterministic=True)

        assert torch.are_deterministic_algorithms_enabled()
        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
    finally:
        set_seed(42, deterministic=False)


def test_system_info_with_mocked_gpu(monkeypatch):
    """Verify GPU metadata collection without physical CUDA."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "Mock GPU")

    info = get_system_info()

    assert info["cuda_device_count"] == 1
    assert info["cuda_devices"] == ["Mock GPU"]
