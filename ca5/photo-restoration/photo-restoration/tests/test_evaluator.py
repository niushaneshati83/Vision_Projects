"""Lightweight evaluator tests using synthetic data (no Hugging Face download)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.evaluator import (
    create_markdown_table,
    evaluate_model,
    load_trained_model,
    run_evaluation,
    save_per_image_metrics,
    save_summary_results,
    summarize_metrics,
)
from src.model import UNetRestoration
from src.trainer import save_checkpoint


class _TinyPairDataset(Dataset):
    """Synthetic damaged/target pairs for evaluator tests."""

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


def _make_test_loader(
    num_samples: int = 8,
    batch_size: int = 2,
    image_size: int = 32,
) -> DataLoader:
    return DataLoader(
        _TinyPairDataset(num_samples=num_samples, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
    )


def _make_tiny_checkpoint(path: Path, base_channels: int = 4) -> Path:
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=base_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    state = {
        "epoch": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": None,
        "train_loss": 0.1,
        "validation_loss": 0.1,
        "best_validation_loss": 0.1,
        "training_history": {"train_loss": [0.1], "validation_loss": [0.1]},
        "learning_rate": 1e-4,
        "batch_size": 2,
        "image_size": 32,
        "model_config": {
            "in_channels": 3,
            "out_channels": 3,
            "base_channels": base_channels,
        },
        "random_seed": 42,
    }
    save_checkpoint(path, state)
    return path


def test_evaluator_returns_all_metrics() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)

    required = {
        "sample_index",
        "baseline_psnr",
        "restored_psnr",
        "baseline_ssim",
        "restored_ssim",
        "baseline_mse",
        "restored_mse",
        "baseline_mae",
        "restored_mae",
    }
    assert required.issubset(records[0].keys())


def test_evaluator_counts_all_samples() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=7, batch_size=3, image_size=32)
    records = evaluate_model(model, loader, device)
    assert len(records) == 7
    assert [row["sample_index"] for row in records] == list(range(7))


def test_summary_contains_mean_std_min_max_median() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=6, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    summary = summarize_metrics(records)

    for method in ("baseline", "restored"):
        for metric in ("psnr", "ssim", "mse", "mae"):
            stats = summary[method][metric]
            assert {"mean", "std", "min", "max", "median"} <= set(stats.keys())


def test_per_image_csv_is_created(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    csv_path = save_per_image_metrics(records, tmp_path / "per_image_metrics.csv")
    assert csv_path.is_file()
    content = csv_path.read_text(encoding="utf-8")
    assert "baseline_psnr" in content
    assert "restored_ssim" in content
    assert len(content.strip().splitlines()) == 5  # header + 4 rows


def test_summary_csv_is_created(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    summary = summarize_metrics(records)
    csv_path, _ = save_summary_results(
        summary,
        csv_path=tmp_path / "metrics_summary.csv",
        json_path=tmp_path / "metrics_summary.json",
        metadata={"device": "cpu"},
    )
    assert csv_path.is_file()
    text = csv_path.read_text(encoding="utf-8")
    assert "method,metric,mean,std,median,min,max" in text.replace(" ", "")


def test_summary_json_is_created(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    summary = summarize_metrics(records)
    _, json_path = save_summary_results(
        summary,
        csv_path=tmp_path / "metrics_summary.csv",
        json_path=tmp_path / "metrics_summary.json",
        metadata={"checkpoint_path": "dummy.pt", "device": "cpu"},
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "baseline_metrics" in payload
    assert "restored_metrics" in payload
    assert "improvements" in payload
    assert "psnr_threshold_status" in payload


def test_markdown_table_is_created(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    summary = summarize_metrics(records)
    md_path = create_markdown_table(
        summary,
        metadata={"checkpoint_path": "dummy.pt", "device": "cpu"},
        path=tmp_path / "evaluation_results.md",
    )
    text = md_path.read_text(encoding="utf-8")
    assert "Damaged Input" in text
    assert "Restored Output" in text
    assert "PSNR" in text


def test_model_is_in_eval_mode() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    model.train()
    loader = _make_test_loader(num_samples=2, batch_size=1, image_size=32)
    evaluate_model(model, loader, device)
    assert not model.training


def test_evaluation_does_not_change_model_parameters() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    before = [p.detach().clone() for p in model.parameters()]
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    evaluate_model(model, loader, device)
    after = list(model.parameters())
    for b, a in zip(before, after):
        assert torch.equal(b, a)


def test_baseline_and_restored_metrics_are_kept_separate() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    records = evaluate_model(model, loader, device)
    summary = summarize_metrics(records)
    assert "baseline" in summary and "restored" in summary
    assert summary["baseline"] is not summary["restored"]
    # Keys remain distinct even if numeric values happen to be close.
    assert set(summary["baseline"].keys()) == {"psnr", "ssim", "mse", "mae"}
    assert set(summary["restored"].keys()) == {"psnr", "ssim", "mse", "mae"}


def test_checkpoint_base_channels_mismatch_raises(tmp_path: Path) -> None:
    ckpt_path = _make_tiny_checkpoint(tmp_path / "tiny.pt", base_channels=4)
    with pytest.raises(ValueError, match="base_channels"):
        load_trained_model(
            checkpoint_path=ckpt_path,
            device=torch.device("cpu"),
            expected_base_channels=16,
        )


def test_run_evaluation_writes_all_artifacts(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    loader = _make_test_loader(num_samples=4, batch_size=2, image_size=32)
    result = run_evaluation(
        model=model,
        test_loader=loader,
        device=device,
        output_dir=tmp_path / "evaluation",
        metadata={"device": "cpu", "checkpoint_path": "dummy.pt"},
    )
    paths = result["output_paths"]
    assert paths["per_image_csv"].is_file()
    assert paths["summary_csv"].is_file()
    assert paths["summary_json"].is_file()
    assert paths["markdown"].is_file()
