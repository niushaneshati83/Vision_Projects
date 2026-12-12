"""Lightweight unit tests for the training utilities (no Hugging Face download)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.model import UNetRestoration
from src.trainer import (
    load_checkpoint,
    plot_loss_curves,
    save_checkpoint,
    save_training_history,
    train_model,
    train_one_epoch,
    validate_one_epoch,
)
from train import parse_args, validate_resume_base_channels


class _TinyPairDataset(Dataset):
    """Synthetic damaged/target pairs for fast trainer tests."""

    def __init__(self, num_samples: int = 8, image_size: int = 32) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.damaged = torch.rand(num_samples, 3, image_size, image_size)
        self.target = torch.rand(num_samples, 3, image_size, image_size)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "damaged": self.damaged[index],
            "target": self.target[index],
        }


def _make_tiny_loaders(
    batch_size: int = 2,
    image_size: int = 32,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        _TinyPairDataset(num_samples=8, image_size=image_size),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        _TinyPairDataset(num_samples=4, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, val_loader


def test_single_training_step_returns_finite_loss() -> None:
    """One training epoch on tiny data should return a finite loss."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    train_loader, _ = _make_tiny_loaders()
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    loss = train_one_epoch(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scaler=None,
        max_batches=1,
    )
    assert torch.isfinite(torch.tensor(loss))


def test_validation_step_returns_finite_loss() -> None:
    """Validation on tiny data should return a finite loss."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    _, val_loader = _make_tiny_loaders()
    criterion = nn.L1Loss()

    loss = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device,
        max_batches=1,
    )
    assert torch.isfinite(torch.tensor(loss))


def test_training_changes_model_parameters() -> None:
    """A training step must update at least one model parameter."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    train_loader, _ = _make_tiny_loaders()
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    train_one_epoch(
        model=model,
        dataloader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scaler=None,
        max_batches=1,
    )

    changed = any(
        not torch.equal(before[name], param.detach())
        for name, param in model.named_parameters()
        if param.requires_grad
    )
    assert changed


def test_checkpoint_save_and_load(tmp_path: Path) -> None:
    """Checkpoint round-trip should restore epoch and weights."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    ckpt_path = tmp_path / "ckpt.pt"

    state = {
        "epoch": 3,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": None,
        "train_loss": 0.1,
        "validation_loss": 0.2,
        "best_validation_loss": 0.2,
        "training_history": {"train_loss": [0.1], "validation_loss": [0.2]},
        "learning_rate": 1e-4,
        "batch_size": 2,
        "image_size": 32,
        "model_config": {"in_channels": 3, "out_channels": 3, "base_channels": 4},
        "random_seed": 42,
    }
    save_checkpoint(ckpt_path, state)

    restored_model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4)
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=1e-4)
    loaded = load_checkpoint(
        ckpt_path,
        model=restored_model,
        optimizer=restored_optimizer,
        scaler=None,
        map_location="cpu",
    )

    assert loaded["epoch"] == 3
    for key in model.state_dict():
        assert torch.equal(
            model.state_dict()[key].cpu(),
            restored_model.state_dict()[key].cpu(),
        )


def test_training_history_is_saved(tmp_path: Path) -> None:
    """train_model should write a JSON history file."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    train_loader, val_loader = _make_tiny_loaders()
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    log_dir = tmp_path / "logs"
    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=1,
        checkpoint_dir=tmp_path / "checkpoints",
        plot_dir=tmp_path / "plots",
        log_dir=log_dir,
        max_train_batches=1,
        max_val_batches=1,
        batch_size=2,
        image_size=32,
    )

    history_path = log_dir / "training_history.json"
    assert history_path.is_file()
    content = history_path.read_text(encoding="utf-8")
    assert "train_loss" in content
    assert "validation_loss" in content


def test_loss_plot_is_created(tmp_path: Path) -> None:
    """Loss plotting should use the Agg backend and create a PNG file."""
    assert matplotlib.get_backend().lower() == "agg"
    plot_path = tmp_path / "loss_curve.png"
    plot_loss_curves([0.5, 0.4], [0.55, 0.45], plot_path)
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 0


def test_resume_restores_optimizer_and_history(tmp_path: Path) -> None:
    """Resume should restore model weights, optimizer state, epoch, and history."""
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    train_loader, val_loader = _make_tiny_loaders()
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    checkpoint_dir = tmp_path / "checkpoints"
    history = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=1,
        checkpoint_dir=checkpoint_dir,
        plot_dir=tmp_path / "plots",
        log_dir=tmp_path / "logs",
        max_train_batches=1,
        max_val_batches=1,
        batch_size=2,
        image_size=32,
    )

    last_ckpt = checkpoint_dir / "last_checkpoint.pt"
    assert last_ckpt.is_file()
    assert len(history["train_loss"]) == 1

    resumed_model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    resumed_optimizer = torch.optim.Adam(resumed_model.parameters(), lr=1e-3)
    loaded = load_checkpoint(
        last_ckpt,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scaler=None,
        map_location="cpu",
    )

    assert loaded["epoch"] == 1
    assert "training_history" in loaded
    assert loaded["training_history"]["train_loss"] == history["train_loss"]
    assert loaded["optimizer_state_dict"] is not None

    # Continue for one more epoch from the restored state
    continued = train_model(
        model=resumed_model,
        train_loader=train_loader,
        validation_loader=val_loader,
        criterion=criterion,
        optimizer=resumed_optimizer,
        device=device,
        num_epochs=2,
        checkpoint_dir=checkpoint_dir,
        plot_dir=tmp_path / "plots2",
        log_dir=tmp_path / "logs2",
        start_epoch=loaded["epoch"] + 1,
        best_validation_loss=float(loaded["best_validation_loss"]),
        history=loaded["training_history"],
        max_train_batches=1,
        max_val_batches=1,
        batch_size=2,
        image_size=32,
    )
    assert len(continued["train_loss"]) == 2


def test_save_training_history_helper(tmp_path: Path) -> None:
    """save_training_history writes valid JSON."""
    path = tmp_path / "history.json"
    payload = {
        "train_loss": [0.1],
        "validation_loss": [0.2],
        "learning_rate": [1e-4],
        "epoch_time_seconds": [1.0],
        "device": "cpu",
        "batch_size": 8,
        "image_size": 256,
        "total_epochs_requested": 20,
    }
    save_training_history(payload, path)
    assert path.is_file()


def test_base_channels_cli_argument_builds_model() -> None:
    """--base-channels should be accepted and used to build the U-Net width."""
    args = parse_args(["--base-channels", "16"])
    assert args.base_channels == 16

    model = UNetRestoration(
        in_channels=3,
        out_channels=3,
        base_channels=args.base_channels,
    )
    assert model.base_channels == 16


def test_resume_rejects_mismatched_base_channels(tmp_path: Path) -> None:
    """Resuming a base_channels=32 checkpoint into base_channels=16 must fail clearly."""
    ckpt_path = tmp_path / "last_checkpoint.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state_dict": {},
            "model_config": {
                "in_channels": 3,
                "out_channels": 3,
                "base_channels": 32,
            },
        },
        ckpt_path,
    )

    with pytest.raises(ValueError, match="base_channels=32"):
        validate_resume_base_channels(ckpt_path, requested_base_channels=16)
