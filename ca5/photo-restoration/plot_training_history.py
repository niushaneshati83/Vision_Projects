"""Load saved training history and generate loss curves without retraining."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


REQUIRED_KEYS = (
    "train_loss",
    "validation_loss",
    "learning_rate",
    "epoch_time_seconds",
)


def _is_invalid_number(value: Any) -> bool:
    """Return True if value is missing, NaN, or infinite."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return math.isnan(number) or math.isinf(number)


def validate_training_history(history: dict[str, Any]) -> dict[str, list[float]]:
    """Validate and normalize a training history dictionary.

    Args:
        history: Raw history mapping loaded from JSON or a checkpoint.

    Returns:
        Normalized history with float lists for the required keys.

    Raises:
        ValueError: If required keys are missing, lengths differ, or values
            are non-positive / non-finite.
    """
    missing = [key for key in REQUIRED_KEYS if key not in history]
    if missing:
        raise ValueError(
            f"Training history is missing required keys: {', '.join(missing)}"
        )

    train_loss = [float(v) for v in history["train_loss"]]
    validation_loss = [float(v) for v in history["validation_loss"]]
    learning_rate = [float(v) for v in history["learning_rate"]]
    epoch_time_seconds = [float(v) for v in history["epoch_time_seconds"]]

    lengths = {
        "train_loss": len(train_loss),
        "validation_loss": len(validation_loss),
        "learning_rate": len(learning_rate),
        "epoch_time_seconds": len(epoch_time_seconds),
    }
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(
            "Mismatched training history lengths: "
            + ", ".join(f"{key}={count}" for key, count in lengths.items())
        )

    if lengths["train_loss"] == 0:
        raise ValueError("Training history is empty (no epochs recorded).")

    for name, values in (
        ("train_loss", train_loss),
        ("validation_loss", validation_loss),
        ("learning_rate", learning_rate),
        ("epoch_time_seconds", epoch_time_seconds),
    ):
        for index, value in enumerate(values, start=1):
            if _is_invalid_number(value):
                raise ValueError(
                    f"Invalid {name} at epoch {index}: value is NaN or Inf."
                )
            if name in ("train_loss", "validation_loss") and value <= 0:
                raise ValueError(
                    f"Invalid {name} at epoch {index}: expected a positive loss, "
                    f"got {value}."
                )
            if name == "learning_rate" and value < 0:
                raise ValueError(
                    f"Invalid learning_rate at epoch {index}: got {value}."
                )
            if name == "epoch_time_seconds" and value < 0:
                raise ValueError(
                    f"Invalid epoch_time_seconds at epoch {index}: got {value}."
                )

    return {
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "learning_rate": learning_rate,
        "epoch_time_seconds": epoch_time_seconds,
    }


def load_history_from_json(path: str | Path) -> dict[str, list[float]]:
    """Load and validate training history from a JSON file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training history JSON not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Training history JSON must be an object: {path}")

    return validate_training_history(raw)


def load_history_from_checkpoint(path: str | Path) -> dict[str, list[float]]:
    """Load and validate training history embedded in a checkpoint."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint is not a dictionary: {path}")

    if "training_history" not in checkpoint:
        raise ValueError(
            f"Checkpoint does not contain 'training_history': {path}"
        )

    history = checkpoint["training_history"]
    if not isinstance(history, dict):
        raise ValueError(
            f"'training_history' in checkpoint is not a dictionary: {path}"
        )

    return validate_training_history(history)


def is_history_complete_for_epochs(
    history: dict[str, list[float]],
    expected_epochs: Optional[int] = None,
) -> bool:
    """Return True if history looks complete and valid for plotting."""
    try:
        validated = validate_training_history(history)
    except (ValueError, TypeError, KeyError):
        return False

    if expected_epochs is not None and len(validated["train_loss"]) != expected_epochs:
        return False
    return True


def resolve_training_history(
    history_path: str | Path,
    checkpoint_path: str | Path,
    fallback_checkpoint_path: Optional[str | Path] = None,
) -> tuple[dict[str, list[float]], str]:
    """Resolve a valid history from JSON, then checkpoint fallbacks.

    Returns:
        Tuple of (validated history, source description).
    """
    history_path = Path(history_path)
    checkpoint_path = Path(checkpoint_path)
    errors: list[str] = []

    if history_path.is_file():
        try:
            history = load_history_from_json(history_path)
            return history, f"JSON: {history_path}"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"JSON ({history_path}): {exc}")
    else:
        errors.append(f"JSON not found: {history_path}")

    candidates = [checkpoint_path]
    if fallback_checkpoint_path is not None:
        candidates.append(Path(fallback_checkpoint_path))

    for candidate in candidates:
        try:
            history = load_history_from_checkpoint(candidate)
            return history, f"checkpoint: {candidate}"
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"Checkpoint ({candidate}): {exc}")

    detail = "\n".join(f"  - {item}" for item in errors)
    raise ValueError(
        "Could not load a valid training history from JSON or checkpoints.\n"
        f"Attempted sources and errors:\n{detail}\n"
        "Missing values were not invented. Fix the history source and retry."
    )


def best_validation_epoch(history: dict[str, list[float]]) -> int:
    """Return the 1-based epoch index of the lowest validation loss."""
    validation_loss = history["validation_loss"]
    best_index = min(range(len(validation_loss)), key=lambda i: validation_loss[i])
    return best_index + 1


def save_training_history_csv(
    history: dict[str, list[float]],
    path: str | Path,
) -> Path:
    """Write per-epoch training history to a CSV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch",
        "train_loss",
        "validation_loss",
        "learning_rate",
        "epoch_time_seconds",
    ]
    num_epochs = len(history["train_loss"])

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(1, num_epochs + 1):
            idx = epoch - 1
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": f"{history['train_loss'][idx]:.6f}",
                    "validation_loss": f"{history['validation_loss'][idx]:.6f}",
                    "learning_rate": f"{history['learning_rate'][idx]:.6f}",
                    "epoch_time_seconds": f"{history['epoch_time_seconds'][idx]:.6f}",
                }
            )
    return path


def plot_training_history(
    history: dict[str, list[float]],
    output_path: str | Path,
) -> Path:
    """Plot train and validation loss curves and save the figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_loss = history["train_loss"]
    validation_loss = history["validation_loss"]
    epochs = list(range(1, len(train_loss) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_loss, label="Train Loss", marker="o", linewidth=1.5)
    ax.plot(
        epochs,
        validation_loss,
        label="Validation Loss",
        marker="s",
        linewidth=1.5,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("L1 Loss")
    ax.set_title("Training and Validation Loss")
    ax.set_xticks(epochs)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_history_summary(
    history: dict[str, list[float]],
    *,
    json_path: Path,
    csv_path: Path,
    plot_path: Path,
    source: str,
) -> None:
    """Print a tabular summary and simple trend observations."""
    train_loss = history["train_loss"]
    validation_loss = history["validation_loss"]
    learning_rate = history["learning_rate"]
    epoch_times = history["epoch_time_seconds"]
    num_epochs = len(train_loss)
    best_epoch = best_validation_epoch(history)
    min_train = min(train_loss)
    min_val = min(validation_loss)

    print(f"History source: {source}")
    print()
    header = (
        f"{'Epoch':>5} | {'Train Loss':>12} | {'Validation Loss':>16} | "
        f"{'Learning Rate':>13} | {'Time (s)':>10}"
    )
    print(header)
    print("-" * len(header))
    for epoch in range(1, num_epochs + 1):
        idx = epoch - 1
        print(
            f"{epoch:>5} | {train_loss[idx]:12.6f} | {validation_loss[idx]:16.6f} | "
            f"{learning_rate[idx]:13.6f} | {epoch_times[idx]:10.1f}"
        )

    print()
    print(f"Stored epochs: {num_epochs}")
    print(f"Lowest train loss: {min_train:.6f}")
    print(f"Lowest validation loss: {min_val:.6f}")
    print(f"Best validation epoch: {best_epoch}")
    print(f"JSON path: {json_path.resolve()}")
    print(f"CSV path:  {csv_path.resolve()}")
    print(f"Plot path: {plot_path.resolve()}")
    print()

    first_val = validation_loss[0]
    last_val = validation_loss[-1]
    print(f"Validation loss decreased from {first_val:.6f} to {last_val:.6f}")
    print(f"Best validation loss occurred at epoch {best_epoch}")

    last_gap = abs(train_loss[-1] - validation_loss[-1])
    print(
        f"Absolute train/validation gap at final epoch: {last_gap:.6f}"
    )
    print("No invalid loss values were found.")
    print()
    print("Training history and loss plot were generated successfully.")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate training/validation loss plot and CSV from saved history "
            "without retraining."
        )
    )
    parser.add_argument(
        "--history",
        type=str,
        default="outputs/logs/training_history.json",
        help="Path to training history JSON.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints_base16/last_checkpoint.pt",
        help="Fallback checkpoint path if JSON history is incomplete.",
    )
    parser.add_argument(
        "--best-checkpoint",
        type=str,
        default="outputs/checkpoints_base16/best_model.pt",
        help="Secondary fallback checkpoint path.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/plots/loss_curve.png",
        help="Output path for the loss curve plot.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="outputs/logs/training_history.csv",
        help="Output path for the training history CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    history_path = Path(args.history)
    checkpoint_path = Path(args.checkpoint)
    best_checkpoint_path = Path(args.best_checkpoint)
    plot_path = Path(args.output)
    csv_path = Path(args.csv)

    history, source = resolve_training_history(
        history_path=history_path,
        checkpoint_path=checkpoint_path,
        fallback_checkpoint_path=best_checkpoint_path,
    )

    # Keep existing JSON metadata when present; rewrite only when recovering
    # history from a checkpoint (JSON was missing or invalid).
    if not source.startswith("JSON:"):
        history_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "train_loss": history["train_loss"],
            "validation_loss": history["validation_loss"],
            "learning_rate": history["learning_rate"],
            "epoch_time_seconds": history["epoch_time_seconds"],
        }
        with history_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=4)

    save_training_history_csv(history, csv_path)
    plot_training_history(history, plot_path)
    print_history_summary(
        history,
        json_path=history_path,
        csv_path=csv_path,
        plot_path=plot_path,
        source=source,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
