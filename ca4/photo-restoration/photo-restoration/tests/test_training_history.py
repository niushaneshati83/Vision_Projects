"""Unit tests for training-history loading, CSV export, and loss plotting."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
import pytest

from plot_training_history import (
    best_validation_epoch,
    load_history_from_json,
    plot_training_history,
    save_training_history_csv,
    validate_training_history,
)


def _sample_history() -> dict:
    return {
        "train_loss": [0.20, 0.15, 0.12, 0.10, 0.09],
        "validation_loss": [0.18, 0.14, 0.11, 0.08, 0.085],
        "learning_rate": [0.0001, 0.0001, 0.0001, 0.0001, 0.0001],
        "epoch_time_seconds": [10.0, 9.5, 9.2, 9.0, 8.8],
    }


def test_load_valid_training_history(tmp_path: Path) -> None:
    """A valid synthetic JSON history should load and validate cleanly."""
    history_path = tmp_path / "training_history.json"
    payload = _sample_history()
    history_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_history_from_json(history_path)

    assert loaded["train_loss"] == payload["train_loss"]
    assert loaded["validation_loss"] == payload["validation_loss"]
    assert len(loaded["train_loss"]) == 5
    assert len(loaded["validation_loss"]) == 5


def test_rejects_mismatched_history_lengths() -> None:
    """Mismatched train/validation lengths must raise ValueError."""
    history = _sample_history()
    history["validation_loss"] = history["validation_loss"][:-1]

    with pytest.raises(ValueError, match="Mismatched"):
        validate_training_history(history)


def test_rejects_nan_or_inf_losses() -> None:
    """NaN and Inf loss values must be rejected."""
    history_nan = _sample_history()
    history_nan["train_loss"][1] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_training_history(history_nan)

    history_inf = _sample_history()
    history_inf["validation_loss"][2] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        validate_training_history(history_inf)

    assert math.isnan(float("nan"))
    assert math.isinf(float("inf"))


def test_loss_plot_file_is_created(tmp_path: Path) -> None:
    """Loss plot should be written using the Agg backend."""
    assert matplotlib.get_backend().lower() == "agg"

    history = validate_training_history(_sample_history())
    output_path = tmp_path / "plots" / "loss_curve.png"
    result = plot_training_history(history, output_path)

    assert result == output_path
    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_training_history_csv_is_created(tmp_path: Path) -> None:
    """CSV export should include the expected columns and one row per epoch."""
    history = validate_training_history(_sample_history())
    csv_path = tmp_path / "logs" / "training_history.csv"
    result = save_training_history_csv(history, csv_path)

    assert result == csv_path
    assert csv_path.is_file()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    assert reader.fieldnames == [
        "epoch",
        "train_loss",
        "validation_loss",
        "learning_rate",
        "epoch_time_seconds",
    ]
    assert len(rows) == 5
    assert rows[0]["epoch"] == "1"
    assert rows[3]["validation_loss"] == "0.080000"
    assert rows[-1]["train_loss"] == "0.090000"


def test_best_epoch_is_calculated_correctly() -> None:
    """Best validation epoch should be 1-based and point to the minimum."""
    history = validate_training_history(_sample_history())
    # Sample validation losses: 0.18, 0.14, 0.11, 0.08, 0.085 -> epoch 4
    assert best_validation_epoch(history) == 4
