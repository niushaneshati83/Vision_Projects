"""Image quality metrics for photo restoration evaluation (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_prediction_target(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
) -> None:
    """Validate shapes, finiteness, and value range of prediction/target tensors.

    Args:
        prediction: Predicted images of shape ``[B, C, H, W]``.
        target: Ground-truth images of shape ``[B, C, H, W]``.
        data_range: Expected maximum pixel value (inclusive lower bound is 0).

    Raises:
        TypeError: If inputs are not tensors.
        ValueError: If shapes mismatch, rank is wrong, values are non-finite,
            or values fall outside ``[0, data_range]``.
    """
    if not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("prediction and target must be torch.Tensor instances.")

    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError(
            f"Expected tensors of shape [B, C, H, W], got prediction.ndim="
            f"{prediction.ndim}, target.ndim={target.ndim}."
        )

    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: prediction {tuple(prediction.shape)} vs "
            f"target {tuple(target.shape)}."
        )

    if prediction.shape[0] < 1:
        raise ValueError("Batch size must be at least 1.")

    if not torch.isfinite(prediction).all():
        raise ValueError("prediction contains NaN or Inf values.")
    if not torch.isfinite(target).all():
        raise ValueError("target contains NaN or Inf values.")

    eps = 1e-6
    if float(prediction.min()) < -eps or float(prediction.max()) > data_range + eps:
        raise ValueError(
            f"prediction values must be in [0, {data_range}], "
            f"got min={float(prediction.min()):.6f}, max={float(prediction.max()):.6f}."
        )
    if float(target.min()) < -eps or float(target.max()) > data_range + eps:
        raise ValueError(
            f"target values must be in [0, {data_range}], "
            f"got min={float(target.min()):.6f}, max={float(target.max()):.6f}."
        )


def calculate_mse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image Mean Squared Error.

    Args:
        prediction: Predicted images ``[B, C, H, W]`` in ``[0, 1]``.
        target: Ground-truth images ``[B, C, H, W]`` in ``[0, 1]``.

    Returns:
        MSE tensor of shape ``[B]``.
    """
    _validate_prediction_target(prediction, target)
    diff = prediction - target
    return diff.pow(2).flatten(1).mean(dim=1)


def calculate_mae(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image Mean Absolute Error.

    Args:
        prediction: Predicted images ``[B, C, H, W]`` in ``[0, 1]``.
        target: Ground-truth images ``[B, C, H, W]`` in ``[0, 1]``.

    Returns:
        MAE tensor of shape ``[B]``.
    """
    _validate_prediction_target(prediction, target)
    diff = (prediction - target).abs()
    return diff.flatten(1).mean(dim=1)


def calculate_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Compute per-image Peak Signal-to-Noise Ratio in dB.

    Uses ``PSNR = 10 * log10(data_range^2 / (MSE + eps))`` so identical images
    yield a very large finite value rather than NaN.

    Args:
        prediction: Predicted images ``[B, C, H, W]`` in ``[0, data_range]``.
        target: Ground-truth images ``[B, C, H, W]`` in ``[0, data_range]``.
        data_range: Dynamic range of the images (1.0 for ``[0, 1]`` data).
        eps: Small constant added to MSE to avoid division by zero.

    Returns:
        PSNR tensor of shape ``[B]`` in decibels.
    """
    _validate_prediction_target(prediction, target, data_range=data_range)
    mse = (prediction - target).pow(2).flatten(1).mean(dim=1)
    return 10.0 * torch.log10((data_range ** 2) / (mse + eps))


def _gaussian_kernel_2d(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a separable Gaussian window expanded for grouped convolution."""
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def calculate_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
) -> torch.Tensor:
    """Compute per-image Structural Similarity Index (SSIM).

    Channel-wise SSIM is computed with a Gaussian window via grouped
    convolution, then averaged over channels and spatial locations.

    Args:
        prediction: Predicted images ``[B, C, H, W]`` in ``[0, data_range]``.
        target: Ground-truth images ``[B, C, H, W]`` in ``[0, data_range]``.
        data_range: Dynamic range of the images.
        window_size: Odd Gaussian window size (default 11).
        sigma: Gaussian standard deviation (default 1.5).
        k1: Stability constant factor for luminance.
        k2: Stability constant factor for contrast.

    Returns:
        SSIM tensor of shape ``[B]`` (typically near ``[-1, 1]``).
    """
    _validate_prediction_target(prediction, target, data_range=data_range)

    if window_size % 2 == 0:
        raise ValueError(f"window_size must be odd, got {window_size}.")
    if prediction.shape[-1] < window_size or prediction.shape[-2] < window_size:
        raise ValueError(
            f"Spatial size {tuple(prediction.shape[-2:])} is smaller than "
            f"window_size={window_size}."
        )

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    channels = prediction.shape[1]
    device = prediction.device
    dtype = prediction.dtype
    window = _gaussian_kernel_2d(window_size, sigma, channels, device, dtype)
    pad = window_size // 2

    pred = F.pad(prediction, (pad, pad, pad, pad), mode="reflect")
    tgt = F.pad(target, (pad, pad, pad, pad), mode="reflect")

    mu_x = F.conv2d(pred, window, groups=channels)
    mu_y = F.conv2d(tgt, window, groups=channels)

    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, window, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(tgt * tgt, window, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * tgt, window, groups=channels) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = numerator / denominator

    return ssim_map.flatten(1).mean(dim=1)
