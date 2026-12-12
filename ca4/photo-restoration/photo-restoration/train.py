"""CLI entry point for training the photo restoration U-Net."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler

import config
from src.data_loader import create_dataloaders, set_seed
from src.model import UNetRestoration, count_parameters
from src.trainer import load_checkpoint, train_model


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for training.

    Args:
        argv: Optional argument list. When ``None``, ``sys.argv`` is used.
    """
    parser = argparse.ArgumentParser(
        description="Train UNetRestoration for photo restoration (Stage 3)."
    )
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument(
        "--base-channels",
        type=int,
        default=config.MODEL_BASE_CHANNELS,
        help=(
            "Base channel width of the U-Net first encoder level "
            f"(default: {config.MODEL_BASE_CHANNELS} from config.MODEL_BASE_CHANNELS). "
            "Must match the architecture stored in a checkpoint when using --resume."
        ),
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short pipeline check (1 epoch, 2 train/val batches).",
    )
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=config.CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    return parser.parse_args(argv)


def _checkpoint_base_channels(checkpoint: dict[str, Any]) -> Optional[int]:
    """Extract ``base_channels`` from a loaded checkpoint, if present."""
    model_config = checkpoint.get("model_config") or {}
    value = model_config.get("base_channels")
    return int(value) if value is not None else None


def validate_resume_base_channels(
    checkpoint_path: Path,
    requested_base_channels: int,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and ensure ``base_channels`` matches the request.

    Args:
        checkpoint_path: Path to the checkpoint file.
        requested_base_channels: ``base_channels`` requested via CLI/config.
        map_location: Device mapping for ``torch.load``.

    Returns:
        The loaded checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
        ValueError: If checkpoint ``base_channels`` differs from the request.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path.resolve()}")

    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    ckpt_base = _checkpoint_base_channels(checkpoint)
    if ckpt_base is not None and ckpt_base != requested_base_channels:
        raise ValueError(
            f"Checkpoint architecture mismatch: checkpoint was trained with "
            f"base_channels={ckpt_base}, but the current run requested "
            f"base_channels={requested_base_channels}. "
            f"This checkpoint belongs to a different U-Net width and cannot be "
            f"loaded into the requested model. "
            f"Resume with --base-channels {ckpt_base}, or start a fresh run "
            f"without --resume."
        )
    return checkpoint


def print_hardware_info(device: torch.device) -> None:
    """Print CPU or CUDA hardware details."""
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        total_mem_gb = props.total_memory / (1024**3)
        print("Device: CUDA")
        print(f"GPU name: {torch.cuda.get_device_name(device)}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU memory: {total_mem_gb:.2f} GB")
    else:
        print("Device: CPU")
        print(f"Processor: {platform.processor() or platform.machine()}")
        print(f"PyTorch threads: {torch.get_num_threads()}")


def main() -> None:
    """Configure and run model training."""
    args = parse_args()

    epochs = args.epochs
    batch_size = args.batch_size
    learning_rate = args.learning_rate
    num_workers = args.num_workers
    base_channels = args.base_channels
    checkpoint_dir = Path(args.checkpoint_dir)
    plot_dir = Path(config.PLOT_DIR)
    log_dir = Path(config.LOG_DIR)
    max_train_batches: Optional[int] = args.max_train_batches
    max_val_batches: Optional[int] = args.max_val_batches

    if args.smoke_test:
        epochs = 1
        max_train_batches = 2
        max_val_batches = 2
        checkpoint_dir = Path("outputs/smoke_test")
        plot_dir = checkpoint_dir / "plots"
        log_dir = checkpoint_dir / "logs"
        print("=== SMOKE TEST MODE ===")
        print("epochs=1, max_train_batches=2, max_val_batches=2")
        print(f"Base channels: {base_channels}")
        print(f"Outputs will be written under: {checkpoint_dir}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Hardware")
    print("=" * 60)
    print_hardware_info(device)

    print("\n" + "=" * 60)
    print("Loading data")
    print("=" * 60)
    train_loader, validation_loader, _test_loader = create_dataloaders(
        image_size=config.IMAGE_SIZE,
        batch_size=batch_size,
        validation_size=config.VALIDATION_SIZE,
        seed=args.seed,
        num_workers=num_workers,
    )
    # Intentionally unused during Stage 3 training.
    del _test_loader

    if args.resume is not None:
        resume_path = Path(args.resume)
        print("\n" + "=" * 60)
        print(f"Validating resume checkpoint: {resume_path}")
        print("=" * 60)
        # Reject architecture mismatches before constructing/loading weights.
        validate_resume_base_channels(
            resume_path,
            requested_base_channels=base_channels,
            map_location=device,
        )

    model = UNetRestoration(
        in_channels=config.MODEL_IN_CHANNELS,
        out_channels=config.MODEL_OUT_CHANNELS,
        base_channels=base_channels,
    ).to(device)

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        betas=config.ADAM_BETAS,
        weight_decay=config.WEIGHT_DECAY,
    )
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    total_params, trainable_params = count_parameters(model)
    model_config = {
        "in_channels": config.MODEL_IN_CHANNELS,
        "out_channels": config.MODEL_OUT_CHANNELS,
        "base_channels": base_channels,
    }

    start_epoch = 1
    best_validation_loss = float("inf")
    history = None

    if args.resume is not None:
        resume_path = Path(args.resume)
        print("\n" + "=" * 60)
        print(f"Resuming from checkpoint: {resume_path}")
        print("=" * 60)
        checkpoint = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            map_location=device,
        )
        completed_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = completed_epoch + 1
        best_validation_loss = float(checkpoint.get("best_validation_loss", float("inf")))
        history = checkpoint.get("training_history")
        print(f"Resumed at epoch {completed_epoch}; next epoch = {start_epoch}")
        print(f"Best validation loss so far: {best_validation_loss:.6f}")
        print(f"Checkpoint base_channels:    {base_channels}")

        if start_epoch > epochs:
            print(
                f"Checkpoint already completed {completed_epoch} epochs, which is "
                f">= requested epochs ({epochs}). No additional training needed."
            )
            return

    print("\n" + "=" * 60)
    print("Training configuration")
    print("=" * 60)
    print("Model name:              UNetRestoration")
    print("Loss function:           L1Loss")
    print("Optimizer:               Adam")
    print(f"Learning rate:           {learning_rate}")
    print(f"Batch size:              {batch_size}")
    print(f"Number of epochs:        {epochs}")
    print(f"Image size:              {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print(f"Base channels:           {base_channels}")
    print(f"Device:                  {device}")
    print(f"Number of train samples: {len(train_loader.dataset)}")
    print(f"Number of val samples:   {len(validation_loader.dataset)}")
    print(f"Total parameters:        {total_params:,}")
    print(f"Trainable parameters:    {trainable_params:,}")
    print(f"AMP enabled:             {device.type == 'cuda'}")
    print(f"Checkpoint dir:          {checkpoint_dir}")
    print(f"Seed:                    {args.seed}")
    if max_train_batches is not None:
        print(f"Max train batches:       {max_train_batches}")
    if max_val_batches is not None:
        print(f"Max val batches:         {max_val_batches}")

    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=epochs,
        checkpoint_dir=checkpoint_dir,
        plot_dir=plot_dir,
        log_dir=log_dir,
        gradient_clip_norm=config.GRADIENT_CLIP_NORM,
        start_epoch=start_epoch,
        best_validation_loss=best_validation_loss,
        history=history,
        scaler=scaler,
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        batch_size=batch_size,
        image_size=config.IMAGE_SIZE,
        model_config=model_config,
        random_seed=args.seed,
        learning_rate=learning_rate,
    )


if __name__ == "__main__":
    main()
