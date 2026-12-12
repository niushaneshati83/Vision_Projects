"""Unit tests for image quality metrics."""

from __future__ import annotations

import math

import pytest
import torch

from src.metrics import (
    calculate_mae,
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)


def _random_images(batch_size: int = 2, size: int = 32) -> torch.Tensor:
    return torch.rand(batch_size, 3, size, size)


def test_identical_images_have_zero_mse() -> None:
    images = _random_images()
    mse = calculate_mse(images, images.clone())
    assert torch.allclose(mse, torch.zeros_like(mse), atol=1e-8)


def test_identical_images_have_zero_mae() -> None:
    images = _random_images()
    mae = calculate_mae(images, images.clone())
    assert torch.allclose(mae, torch.zeros_like(mae), atol=1e-8)


def test_identical_images_have_ssim_near_one() -> None:
    images = _random_images(size=32)
    ssim = calculate_ssim(images, images.clone())
    assert torch.all(ssim > 0.99)


def test_identical_images_have_high_or_infinite_psnr() -> None:
    images = _random_images()
    psnr = calculate_psnr(images, images.clone())
    for value in psnr.tolist():
        assert math.isinf(value) or value > 80.0


def test_metrics_return_one_value_per_image() -> None:
    prediction = _random_images(batch_size=4, size=32)
    target = _random_images(batch_size=4, size=32)

    assert calculate_mse(prediction, target).shape == (4,)
    assert calculate_mae(prediction, target).shape == (4,)
    assert calculate_psnr(prediction, target).shape == (4,)
    assert calculate_ssim(prediction, target).shape == (4,)


def test_metrics_reject_mismatched_shapes() -> None:
    prediction = _random_images(batch_size=2, size=32)
    target = _random_images(batch_size=2, size=64)
    with pytest.raises(ValueError, match="Shape mismatch"):
        calculate_mse(prediction, target)


def test_metrics_reject_invalid_range() -> None:
    prediction = _random_images()
    target = _random_images()
    prediction = prediction.clone()
    prediction[0, 0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="prediction values must be in"):
        calculate_mae(prediction, target)

    target_bad = target.clone()
    target_bad[0, 0, 0, 0] = -0.1
    with pytest.raises(ValueError, match="target values must be in"):
        calculate_psnr(prediction.clamp(0, 1), target_bad)


def test_metrics_do_not_return_nan() -> None:
    prediction = _random_images(batch_size=3, size=32)
    target = _random_images(batch_size=3, size=32)
    for metric_fn in (calculate_mse, calculate_mae, calculate_psnr, calculate_ssim):
        values = metric_fn(prediction, target)
        assert torch.isfinite(values).all()


def test_worse_prediction_has_lower_psnr() -> None:
    target = _random_images(batch_size=1, size=32)
    good = (target + 0.01).clamp(0, 1)
    bad = (target + 0.25).clamp(0, 1)
    good_psnr = calculate_psnr(good, target)
    bad_psnr = calculate_psnr(bad, target)
    assert float(good_psnr[0]) > float(bad_psnr[0])


def test_worse_prediction_has_lower_ssim() -> None:
    target = _random_images(batch_size=1, size=32)
    good = (0.9 * target + 0.1 * torch.rand_like(target)).clamp(0, 1)
    noise = torch.rand_like(target)
    bad = (0.2 * target + 0.8 * noise).clamp(0, 1)
    good_ssim = calculate_ssim(good, target)
    bad_ssim = calculate_ssim(bad, target)
    assert float(good_ssim[0]) > float(bad_ssim[0])
