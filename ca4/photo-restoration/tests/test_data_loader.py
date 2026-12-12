"""Basic unit tests for the photo restoration data loader."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Ensure project root is on sys.path when pytest is launched from any cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.data_loader import create_dataloaders


@pytest.fixture(scope="module")
def loaders():
    """Create DataLoaders once for all tests in this module."""
    return create_dataloaders(
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        validation_size=config.VALIDATION_SIZE,
        seed=config.RANDOM_SEED,
        num_workers=0,
    )


def test_create_dataloaders_returns_three_loaders(loaders) -> None:
    train_loader, validation_loader, test_loader = loaders

    assert train_loader is not None
    assert validation_loader is not None
    assert test_loader is not None
    assert len(train_loader.dataset) > 0
    assert len(validation_loader.dataset) > 0
    assert len(test_loader.dataset) > 0


def test_batch_shapes_channels_and_value_range(loaders) -> None:
    train_loader, validation_loader, test_loader = loaders

    for loader_name, loader in (
        ("train", train_loader),
        ("validation", validation_loader),
        ("test", test_loader),
    ):
        batch = next(iter(loader))
        damaged = batch["damaged"]
        target = batch["target"]

        assert damaged.shape == target.shape, f"{loader_name}: shapes differ"
        assert damaged.ndim == 4
        assert damaged.shape[1] == 3, f"{loader_name}: expected 3 channels"
        assert damaged.shape[2] == config.IMAGE_SIZE
        assert damaged.shape[3] == config.IMAGE_SIZE
        assert torch.all((damaged >= 0.0) & (damaged <= 1.0))
        assert torch.all((target >= 0.0) & (target <= 1.0))


def test_validation_size_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        create_dataloaders(validation_size=1.5)
