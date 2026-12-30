"""Shared fixtures for training and evaluation tests."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture(name="empty_loader")
def fixture_empty_loader():
    """Provide a DataLoader containing no samples."""
    dataset = TensorDataset(
        torch.empty(0, 3, 32, 32),
        torch.empty(0, dtype=torch.long),
    )

    return DataLoader(dataset, batch_size=4)
