"""Inspect the U-Net restoration model with dummy and real batches."""

from __future__ import annotations

import torch

import config
from src.data_loader import create_dataloaders
from src.model import UNetRestoration, count_parameters


def main() -> None:
    """Build the model, run sanity checks, and validate a real train batch."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = UNetRestoration(
        in_channels=config.MODEL_IN_CHANNELS,
        out_channels=config.MODEL_OUT_CHANNELS,
        base_channels=config.MODEL_BASE_CHANNELS,
    ).to(device)
    model.eval()

    dummy_input = torch.randn(2, 3, 256, 256, device=device)
    with torch.no_grad():
        dummy_output = model(dummy_input)

    total_params, trainable_params = count_parameters(model)

    print(f"Input shape:  {tuple(dummy_input.shape)}")
    print(f"Output shape: {tuple(dummy_output.shape)}")
    print(f"Output min:   {dummy_output.min().item():.6f}")
    print(f"Output max:   {dummy_output.max().item():.6f}")
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")

    assert dummy_output.shape == dummy_input.shape, (
        f"Output shape {tuple(dummy_output.shape)} does not match "
        f"input shape {tuple(dummy_input.shape)}."
    )
    assert dummy_output.shape[1] == 3, f"Expected 3 output channels, got {dummy_output.shape[1]}."
    assert torch.all((dummy_output >= 0.0) & (dummy_output <= 1.0)), (
        "Output values must be in [0, 1]."
    )
    assert torch.isfinite(dummy_output).all(), "Output contains NaN or Inf."

    print("\nLoading a real batch from train_loader...")
    train_loader, _, _ = create_dataloaders(
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        validation_size=config.VALIDATION_SIZE,
        seed=config.RANDOM_SEED,
        num_workers=config.NUM_WORKERS,
    )
    batch = next(iter(train_loader))
    damaged = batch["damaged"].to(device)

    with torch.no_grad():
        real_output = model(damaged)

    assert real_output.shape == damaged.shape, (
        f"Real-batch output shape {tuple(real_output.shape)} does not match "
        f"damaged shape {tuple(damaged.shape)}."
    )
    assert torch.all((real_output >= 0.0) & (real_output <= 1.0))
    assert torch.isfinite(real_output).all()

    print(f"Real damaged shape: {tuple(damaged.shape)}")
    print(f"Real output shape:  {tuple(real_output.shape)}")
    print("\nModel implementation checks passed successfully.")


if __name__ == "__main__":
    main()
