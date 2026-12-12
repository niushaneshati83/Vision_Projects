"""Training helpers for the U-Net photo restoration model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

import config


def _ensure_finite_loss(loss: torch.Tensor, context: str) -> None:
    """Raise RuntimeError if ``loss`` is NaN or Inf."""
    if not torch.isfinite(loss).all():
        raise RuntimeError(f"{context}: loss is NaN or Inf (value={loss.item()!r}).")


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    gradient_clip_norm: float = config.GRADIENT_CLIP_NORM,
    max_batches: Optional[int] = None,
) -> float:
    """Train the model for a single epoch.

    Args:
        model: Restoration network.
        dataloader: Training DataLoader yielding ``{"damaged", "target"}``.
        criterion: Loss function (typically ``nn.L1Loss``).
        optimizer: Parameter optimizer.
        device: Target device.
        scaler: Optional CUDA GradScaler for AMP. Ignored / unused on CPU.
        gradient_clip_norm: Max gradient norm for clipping.
        max_batches: Optional cap on the number of batches (smoke tests).

    Returns:
        Mean training loss weighted by the number of samples.
    """
    model.train()
    use_amp = device.type == "cuda" and scaler is not None and scaler.is_enabled()

    running_loss = 0.0
    total_samples = 0

    progress = tqdm(dataloader, desc="Train", leave=False)
    for batch_idx, batch in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break

        damaged = batch["damaged"].to(device, non_blocking=device.type == "cuda")
        target = batch["target"].to(device, non_blocking=device.type == "cuda")
        batch_size = damaged.shape[0]

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=use_amp):
            output = model(damaged)
            loss = criterion(output, target)

        _ensure_finite_loss(loss, "Training")

        if use_amp:
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()

        running_loss += loss.item() * batch_size
        total_samples += batch_size
        avg_loss = running_loss / max(total_samples, 1)
        progress.set_postfix(loss=f"{loss.item():.6f}", avg=f"{avg_loss:.6f}")

    if total_samples == 0:
        raise RuntimeError("Training epoch processed zero samples.")

    return running_loss / total_samples


@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> float:
    """Evaluate the model for a single validation epoch.

    Args:
        model: Restoration network.
        dataloader: Validation DataLoader.
        criterion: Loss function.
        device: Target device.
        max_batches: Optional cap on the number of batches.

    Returns:
        Mean validation loss weighted by the number of samples.
    """
    model.eval()
    use_amp = device.type == "cuda"

    running_loss = 0.0
    total_samples = 0

    progress = tqdm(dataloader, desc="Val", leave=False)
    for batch_idx, batch in enumerate(progress):
        if max_batches is not None and batch_idx >= max_batches:
            break

        damaged = batch["damaged"].to(device, non_blocking=device.type == "cuda")
        target = batch["target"].to(device, non_blocking=device.type == "cuda")
        batch_size = damaged.shape[0]

        with autocast(device_type="cuda", enabled=use_amp):
            output = model(damaged)
            loss = criterion(output, target)

        _ensure_finite_loss(loss, "Validation")

        running_loss += loss.item() * batch_size
        total_samples += batch_size
        avg_loss = running_loss / max(total_samples, 1)
        progress.set_postfix(loss=f"{loss.item():.6f}", avg=f"{avg_loss:.6f}")

    if total_samples == 0:
        raise RuntimeError("Validation epoch processed zero samples.")

    return running_loss / total_samples


def save_checkpoint(
    path: str | Path,
    state: dict[str, Any],
) -> None:
    """Atomically save a training checkpoint.

    The checkpoint is written to a temporary file first and then replaced onto
    ``path`` so an interrupted write cannot corrupt an existing checkpoint.

    Args:
        path: Destination checkpoint path.
        state: Checkpoint dictionary.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and restore model / optimizer / scaler state.

    Args:
        path: Checkpoint file path.
        model: Model whose weights will be restored.
        optimizer: Optional optimizer to restore.
        scaler: Optional GradScaler to restore.
        map_location: Device mapping for ``torch.load``.

    Returns:
        The loaded checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint path does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path.resolve()}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if (
        scaler is not None
        and scaler.is_enabled()
        and checkpoint.get("scaler_state_dict") is not None
    ):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return checkpoint


def save_training_history(history: dict[str, Any], path: str | Path) -> None:
    """Save training history as JSON.

    Args:
        history: History dictionary.
        path: Destination JSON path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=4)


def plot_loss_curves(
    train_losses: list[float],
    validation_losses: list[float],
    path: str | Path,
) -> None:
    """Plot and save train / validation L1 loss curves.

    Args:
        train_losses: Per-epoch training losses.
        validation_losses: Per-epoch validation losses.
        path: Output image path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train Loss", marker="o", linewidth=1.5)
    ax.plot(epochs, validation_losses, label="Validation Loss", marker="s", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L1 Loss")
    ax.set_title("Training and Validation L1 Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _build_checkpoint_state(
    *,
    epoch: int,
    model: nn.Module,
    optimizer: Optimizer,
    scaler: Optional[GradScaler],
    train_loss: float,
    validation_loss: float,
    best_validation_loss: float,
    history: dict[str, Any],
    learning_rate: float,
    batch_size: int,
    image_size: int,
    model_config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Assemble the checkpoint dictionary used for resume."""
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": (
            scaler.state_dict() if scaler is not None and scaler.is_enabled() else None
        ),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "best_validation_loss": best_validation_loss,
        "training_history": history,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "image_size": image_size,
        "model_config": model_config,
        "random_seed": random_seed,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    num_epochs: int = config.NUM_EPOCHS,
    checkpoint_dir: str | Path = config.CHECKPOINT_DIR,
    plot_dir: str | Path = config.PLOT_DIR,
    log_dir: str | Path = config.LOG_DIR,
    gradient_clip_norm: float = config.GRADIENT_CLIP_NORM,
    start_epoch: int = 1,
    best_validation_loss: float = float("inf"),
    history: Optional[dict[str, Any]] = None,
    scaler: Optional[GradScaler] = None,
    max_train_batches: Optional[int] = None,
    max_val_batches: Optional[int] = None,
    batch_size: int = config.TRAIN_BATCH_SIZE,
    image_size: int = config.IMAGE_SIZE,
    model_config: Optional[dict[str, Any]] = None,
    random_seed: int = config.RANDOM_SEED,
    learning_rate: Optional[float] = None,
) -> dict[str, Any]:
    """Run the full training loop with checkpointing and logging.

    Args:
        model: Model to train.
        train_loader: Training DataLoader.
        validation_loader: Validation DataLoader.
        criterion: Loss module.
        optimizer: Optimizer instance.
        device: Training device.
        num_epochs: Total number of epochs requested for this run configuration.
        checkpoint_dir: Directory for model checkpoints.
        plot_dir: Directory for loss plots.
        log_dir: Directory for JSON history logs.
        gradient_clip_norm: Gradient clipping threshold.
        start_epoch: First epoch index to run (1-based).
        best_validation_loss: Best validation loss seen so far.
        history: Optional existing training history for resume.
        scaler: Optional AMP GradScaler.
        max_train_batches: Optional train batch cap per epoch.
        max_val_batches: Optional validation batch cap per epoch.
        batch_size: Batch size recorded in checkpoints / history.
        image_size: Image size recorded in checkpoints / history.
        model_config: Model hyper-parameters recorded in checkpoints.
        random_seed: Seed recorded in checkpoints.
        learning_rate: Learning rate override for logging; inferred from optimizer if omitted.

    Returns:
        Final training history dictionary.
    """
    checkpoint_dir = Path(checkpoint_dir)
    plot_dir = Path(plot_dir)
    log_dir = Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if scaler is None and device.type == "cuda":
        scaler = GradScaler("cuda", enabled=True)
    elif scaler is None:
        scaler = GradScaler("cuda", enabled=False)

    if history is None:
        history = {
            "train_loss": [],
            "validation_loss": [],
            "learning_rate": [],
            "epoch_time_seconds": [],
            "device": str(device),
            "batch_size": batch_size,
            "image_size": image_size,
            "total_epochs_requested": num_epochs,
        }
    else:
        history["total_epochs_requested"] = num_epochs
        history["device"] = str(device)
        history["batch_size"] = batch_size
        history["image_size"] = image_size

    if model_config is None:
        model_config = {
            "in_channels": getattr(model, "in_channels", config.MODEL_IN_CHANNELS),
            "out_channels": getattr(model, "out_channels", config.MODEL_OUT_CHANNELS),
            "base_channels": getattr(model, "base_channels", config.MODEL_BASE_CHANNELS),
        }

    if learning_rate is None:
        learning_rate = float(optimizer.param_groups[0]["lr"])

    last_path = checkpoint_dir / config.LAST_CHECKPOINT_NAME
    best_path = checkpoint_dir / config.BEST_CHECKPOINT_NAME
    interrupted_path = checkpoint_dir / "interrupted_checkpoint.pt"
    history_path = log_dir / config.TRAINING_HISTORY_NAME
    plot_path = plot_dir / config.LOSS_PLOT_NAME

    if start_epoch > num_epochs:
        print(
            f"Checkpoint epoch ({start_epoch - 1}) is already >= requested epochs "
            f"({num_epochs}). No additional training will be performed."
        )
        return history

    last_train_loss = history["train_loss"][-1] if history["train_loss"] else float("inf")
    last_val_loss = (
        history["validation_loss"][-1] if history["validation_loss"] else float("inf")
    )

    try:
        for epoch in range(start_epoch, num_epochs + 1):
            epoch_start = time.perf_counter()

            train_loss = train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                gradient_clip_norm=gradient_clip_norm,
                max_batches=max_train_batches,
            )
            validation_loss = validate_one_epoch(
                model=model,
                dataloader=validation_loader,
                criterion=criterion,
                device=device,
                max_batches=max_val_batches,
            )

            epoch_time = time.perf_counter() - epoch_start
            current_lr = float(optimizer.param_groups[0]["lr"])

            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_loss)
            history["learning_rate"].append(current_lr)
            history["epoch_time_seconds"].append(epoch_time)

            completed = epoch - start_epoch + 1
            remaining_epochs = num_epochs - epoch
            avg_epoch_time = sum(history["epoch_time_seconds"][-completed:]) / completed
            eta_seconds = avg_epoch_time * remaining_epochs

            is_best = validation_loss < best_validation_loss
            if is_best:
                best_validation_loss = validation_loss

            last_train_loss = train_loss
            last_val_loss = validation_loss

            checkpoint_state = _build_checkpoint_state(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                train_loss=train_loss,
                validation_loss=validation_loss,
                best_validation_loss=best_validation_loss,
                history=history,
                learning_rate=current_lr,
                batch_size=batch_size,
                image_size=image_size,
                model_config=model_config,
                random_seed=random_seed,
            )
            save_checkpoint(last_path, checkpoint_state)
            if is_best:
                save_checkpoint(best_path, checkpoint_state)

            save_training_history(history, history_path)
            plot_loss_curves(history["train_loss"], history["validation_loss"], plot_path)

            print(f"\nEpoch [{epoch}/{num_epochs}]")
            print(f"Train Loss: {train_loss:.6f}")
            print(f"Validation Loss: {validation_loss:.6f}")
            print(f"Best Validation Loss: {best_validation_loss:.6f}")
            print(f"Learning Rate: {current_lr:.6f}")
            print(f"Epoch Time: {epoch_time:.1f} seconds")
            if remaining_epochs > 0:
                print(f"Estimated Remaining Time: {eta_seconds / 60.0:.1f} minutes")
            else:
                print("Estimated Remaining Time: 0.0 minutes")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user (Ctrl+C).")
        interrupt_state = _build_checkpoint_state(
            epoch=max(start_epoch - 1, len(history["train_loss"])),
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            train_loss=last_train_loss,
            validation_loss=last_val_loss,
            best_validation_loss=best_validation_loss,
            history=history,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            batch_size=batch_size,
            image_size=image_size,
            model_config=model_config,
            random_seed=random_seed,
        )
        # Prefer last completed epoch number if available
        if history["train_loss"]:
            interrupt_state["epoch"] = len(history["train_loss"])
        save_checkpoint(interrupted_path, interrupt_state)
        save_training_history(history, history_path)
        print(f"Interrupted checkpoint saved to: {interrupted_path.resolve()}")
        print(
            "Resume with:\n"
            f"  python train.py --resume {interrupted_path.as_posix()}"
        )
        raise SystemExit(0) from None

    except Exception:
        # Best-effort emergency save, then re-raise the original error.
        try:
            emergency_state = _build_checkpoint_state(
                epoch=len(history["train_loss"]),
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                train_loss=last_train_loss,
                validation_loss=last_val_loss,
                best_validation_loss=best_validation_loss,
                history=history,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                batch_size=batch_size,
                image_size=image_size,
                model_config=model_config,
                random_seed=random_seed,
            )
            save_checkpoint(interrupted_path, emergency_state)
            save_training_history(history, history_path)
            print(f"Emergency checkpoint saved to: {interrupted_path.resolve()}")
        except Exception as save_error:  # noqa: BLE001
            print(f"Failed to save emergency checkpoint: {save_error}")
        raise

    print(f"\nTraining finished.")
    print(f"Best validation loss: {best_validation_loss:.6f}")
    print(f"Checkpoints: {checkpoint_dir.resolve()}")
    print(f"History:     {history_path.resolve()}")
    print(f"Loss plot:   {plot_path.resolve()}")
    return history
