"""Unit tests for the U-Net restoration model."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.model import UNetRestoration


def test_model_output_shape() -> None:
    """Input [2, 3, 256, 256] should produce output [2, 3, 256, 256]."""
    model = UNetRestoration()
    model.eval()
    x = torch.randn(2, 3, 256, 256)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 3, 256, 256)


def test_model_output_range() -> None:
    """Sigmoid output must lie in [0, 1]."""
    model = UNetRestoration()
    model.eval()
    x = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        y = model(x)

    assert torch.all(y >= 0.0)
    assert torch.all(y <= 1.0)


def test_model_supports_different_image_sizes() -> None:
    """Model should preserve spatial size for 128 and 256 inputs."""
    model = UNetRestoration()
    model.eval()

    for size in (128, 256):
        x = torch.randn(1, 3, size, size)
        with torch.no_grad():
            y = model(x)
        assert y.shape == x.shape


def test_model_backward_pass() -> None:
    """A dummy MSE loss should backpropagate gradients into model parameters."""
    model = UNetRestoration()
    model.train()

    x = torch.randn(1, 3, 128, 128)
    target = torch.rand(1, 3, 128, 128)
    criterion = nn.MSELoss()

    output = model(x)
    loss = criterion(output, target)
    loss.backward()

    has_grad = any(
        param.grad is not None and torch.any(param.grad != 0)
        for param in model.parameters()
        if param.requires_grad
    )
    assert has_grad


def test_model_rejects_invalid_channels() -> None:
    """Wrong channel count should raise a clear ValueError."""
    model = UNetRestoration(in_channels=3)
    x = torch.randn(1, 1, 256, 256)

    with pytest.raises(ValueError, match="input channels"):
        model(x)


def test_model_has_trainable_parameters() -> None:
    """The model must expose trainable parameters."""
    model = UNetRestoration()
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    assert trainable > 0


def test_output_contains_no_nan_or_inf() -> None:
    """Model output must be finite."""
    model = UNetRestoration()
    model.eval()
    x = torch.randn(1, 3, 256, 256)

    with torch.no_grad():
        y = model(x)

    assert torch.isfinite(y).all()
