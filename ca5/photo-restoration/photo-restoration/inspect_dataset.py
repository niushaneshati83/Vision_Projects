"""Inspect prepared DataLoaders and save sample image pairs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config
from src.data_loader import create_dataloaders


def main() -> None:
    """Build loaders, validate one batch, and save visualization samples."""
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_loader, validation_loader, test_loader = create_dataloaders(
        image_size=config.IMAGE_SIZE,
        batch_size=config.BATCH_SIZE,
        validation_size=config.VALIDATION_SIZE,
        seed=config.RANDOM_SEED,
        num_workers=config.NUM_WORKERS,
    )

    print("\nPrepared split sizes:")
    print(f"  Train samples     : {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(validation_loader.dataset)}")
    print(f"  Test samples      : {len(test_loader.dataset)}")

    batch = next(iter(train_loader))
    damaged = batch["damaged"]
    target = batch["target"]

    print("\nBatch inspection:")
    print(f"  damaged shape: {tuple(damaged.shape)}")
    print(f"  target shape : {tuple(target.shape)}")
    print(f"  damaged min/max: {damaged.min().item():.6f} / {damaged.max().item():.6f}")
    print(f"  target  min/max: {target.min().item():.6f} / {target.max().item():.6f}")

    expected_shape = (config.BATCH_SIZE, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert damaged.shape == expected_shape, (
        f"Expected damaged shape {expected_shape}, got {tuple(damaged.shape)}"
    )
    assert target.shape == expected_shape, (
        f"Expected target shape {expected_shape}, got {tuple(target.shape)}"
    )

    assert torch.all((damaged >= 0.0) & (damaged <= 1.0)), (
        "damaged pixel values must lie in [0, 1]."
    )
    assert torch.all((target >= 0.0) & (target <= 1.0)), (
        "target pixel values must lie in [0, 1]."
    )

    print(
        f"\nChecks passed: both tensors have shape {expected_shape} "
        "and all pixel values are in [0, 1]."
    )

    num_pairs = min(4, damaged.shape[0])
    fig, axes = plt.subplots(num_pairs, 2, figsize=(8, 2.4 * num_pairs))
    if num_pairs == 1:
        axes = [axes]

    for i in range(num_pairs):
        damaged_img = damaged[i].detach().cpu().permute(1, 2, 0).numpy()
        target_img = target[i].detach().cpu().permute(1, 2, 0).numpy()

        axes[i][0].imshow(damaged_img)
        axes[i][0].set_title("Damaged")
        axes[i][0].axis("off")

        axes[i][1].imshow(target_img)
        axes[i][1].set_title("Pristine (Target)")
        axes[i][1].axis("off")

    fig.suptitle("Photo Restoration Dataset Samples", fontsize=14)
    fig.tight_layout()

    save_path = outputs_dir / "data_samples.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved sample visualization to: {save_path.resolve()}")


if __name__ == "__main__":
    main()
