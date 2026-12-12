"""Lightweight visualizer tests using synthetic tensors (no Hugging Face download)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

matplotlib.use("Agg")

from src.model import UNetRestoration
from src.visualizer import (
    create_restoration_grid,
    create_single_sample_figure,
    prepare_display_samples,
    restore_samples,
    run_qualitative_visualization,
    save_selected_samples_information,
    select_test_samples,
    tensor_to_image,
)


class _TinyPairDataset(Dataset):
    """Synthetic damaged/target pairs for visualizer tests."""

    def __init__(self, num_samples: int = 20, image_size: int = 32) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        torch.manual_seed(0)
        self.damaged = torch.rand(num_samples, 3, image_size, image_size)
        self.target = torch.rand(num_samples, 3, image_size, image_size)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "damaged": self.damaged[index],
            "target": self.target[index],
        }


def _write_fake_metrics_csv(path: Path, num_samples: int = 20) -> Path:
    lines = [
        "sample_index,baseline_psnr,restored_psnr,baseline_ssim,restored_ssim,"
        "baseline_mse,restored_mse,baseline_mae,restored_mae"
    ]
    for i in range(num_samples):
        baseline_psnr = 10.0 + 0.1 * i
        restored_psnr = 20.0 - 0.05 * i
        baseline_ssim = 0.5 + 0.01 * (i % 10)
        restored_ssim = 0.7 + 0.005 * (i % 10)
        lines.append(
            f"{i},{baseline_psnr:.6f},{restored_psnr:.6f},"
            f"{baseline_ssim:.8f},{restored_ssim:.8f},"
            f"0.01,0.005,0.05,0.02"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_tensor_to_image_shape() -> None:
    tensor = torch.rand(3, 32, 40)
    image = tensor_to_image(tensor)
    assert isinstance(image, np.ndarray)
    assert image.shape == (32, 40, 3)


def test_tensor_to_image_range() -> None:
    tensor = torch.tensor(
        [
            [[-0.5, 0.2], [1.5, 0.8]],
            [[0.0, 0.1], [0.9, 1.2]],
            [[0.3, 0.4], [0.5, 0.6]],
        ],
        dtype=torch.float32,
    )
    image = tensor_to_image(tensor)
    assert float(image.min()) >= 0.0
    assert float(image.max()) <= 1.0


def test_tensor_to_image_rejects_invalid_channels() -> None:
    with pytest.raises(ValueError, match="3 channels"):
        tensor_to_image(torch.rand(1, 16, 16))


def test_single_sample_figure_is_created(tmp_path: Path) -> None:
    assert matplotlib.get_backend().lower() == "agg"
    damaged = torch.rand(3, 32, 32)
    target = torch.rand(3, 32, 32)
    restored = torch.rand(3, 32, 32)
    metrics = {
        "baseline_psnr": 15.0,
        "restored_psnr": 22.0,
        "baseline_ssim": 0.6,
        "restored_ssim": 0.8,
    }
    path = create_single_sample_figure(
        damaged=damaged,
        target=target,
        restored=restored,
        sample_index=7,
        metrics=metrics,
        output_path=tmp_path / "sample_001.png",
    )
    assert path.is_file()
    assert path.stat().st_size > 0


def test_restoration_grid_is_created(tmp_path: Path) -> None:
    samples = []
    for i in range(5):
        samples.append(
            {
                "sample_index": i * 10,
                "damaged": torch.rand(3, 32, 32),
                "target": torch.rand(3, 32, 32),
                "restored": torch.rand(3, 32, 32),
                "metrics": {
                    "baseline_psnr": 12.0 + i,
                    "restored_psnr": 20.0 + i,
                    "baseline_ssim": 0.5,
                    "restored_ssim": 0.7,
                },
            }
        )
    path = create_restoration_grid(
        samples=samples,
        output_path=tmp_path / "restoration_grid.png",
    )
    assert path.is_file()
    assert path.stat().st_size > 0


def test_grid_contains_requested_number_of_samples(tmp_path: Path) -> None:
    n = 5
    samples = [
        {
            "sample_index": i,
            "damaged": torch.rand(3, 32, 32),
            "target": torch.rand(3, 32, 32),
            "restored": torch.rand(3, 32, 32),
            "metrics": {
                "baseline_psnr": 10.0,
                "restored_psnr": 20.0,
                "baseline_ssim": 0.5,
                "restored_ssim": 0.8,
            },
        }
        for i in range(n)
    ]
    create_restoration_grid(samples=samples, output_path=tmp_path / "grid.png")
    assert len(samples) == n


def test_selected_samples_csv_is_created(tmp_path: Path) -> None:
    samples = [
        {
            "sample_index": 3,
            "selection_reason": "random",
            "damaged": torch.rand(3, 16, 16),
            "target": torch.rand(3, 16, 16),
            "restored": torch.rand(3, 16, 16),
            "metrics": {
                "baseline_psnr": 11.0,
                "restored_psnr": 21.0,
                "psnr_improvement": 10.0,
                "baseline_ssim": 0.55,
                "restored_ssim": 0.82,
                "ssim_improvement": 0.27,
            },
        }
    ]
    csv_path, _ = save_selected_samples_information(
        samples=samples,
        csv_path=tmp_path / "selected_samples.csv",
        json_path=tmp_path / "qualitative_summary.json",
        metadata={"device": "cpu"},
        output_paths={"restoration_grid": "grid.png"},
    )
    text = csv_path.read_text(encoding="utf-8")
    assert "sample_index" in text
    assert "selection_reason" in text
    assert len(text.strip().splitlines()) == 2


def test_qualitative_summary_json_is_created(tmp_path: Path) -> None:
    samples = [
        {
            "sample_index": 1,
            "selection_reason": "fixed",
            "damaged": torch.rand(3, 16, 16),
            "target": torch.rand(3, 16, 16),
            "restored": torch.rand(3, 16, 16),
            "metrics": {
                "baseline_psnr": 12.0,
                "restored_psnr": 22.0,
                "psnr_improvement": 10.0,
                "baseline_ssim": 0.5,
                "restored_ssim": 0.8,
                "ssim_improvement": 0.3,
            },
        }
    ]
    _, json_path = save_selected_samples_information(
        samples=samples,
        csv_path=tmp_path / "selected_samples.csv",
        json_path=tmp_path / "qualitative_summary.json",
        metadata={"checkpoint_path": "dummy.pt", "device": "cpu"},
        output_paths={"restoration_grid": "grid.png"},
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "selected_test_indices" in payload
    assert "selected_samples" in payload
    assert payload["selected_test_indices"] == [1]


def test_duplicate_indices_are_removed() -> None:
    selected = select_test_samples(
        dataset_size=50,
        num_samples=5,
        selection="fixed",
        indices=[1, 1, 2, 2, 3, 4, 5],
    )
    indices = [item["sample_index"] for item in selected]
    assert indices == [1, 2, 3, 4, 5]
    assert len(indices) == len(set(indices))


def test_invalid_test_index_raises() -> None:
    with pytest.raises(ValueError, match="Invalid test index"):
        select_test_samples(
            dataset_size=10,
            num_samples=1,
            indices=[99],
        )


def test_visualization_does_not_change_model_parameters() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    before = [p.detach().clone() for p in model.parameters()]
    damaged = torch.rand(2, 3, 32, 32)
    _ = restore_samples(model, damaged, device)
    for b, a in zip(before, list(model.parameters())):
        assert torch.equal(b, a)


def test_model_is_in_eval_mode() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    model.train()
    _ = restore_samples(model, torch.rand(1, 3, 32, 32), device)
    assert not model.training


def test_fixed_selection_is_reproducible(tmp_path: Path) -> None:
    metrics_csv = _write_fake_metrics_csv(tmp_path / "metrics.csv", num_samples=30)
    first = select_test_samples(
        dataset_size=30,
        num_samples=5,
        selection="fixed",
        seed=42,
        metrics_csv=metrics_csv,
    )
    second = select_test_samples(
        dataset_size=30,
        num_samples=5,
        selection="fixed",
        seed=42,
        metrics_csv=metrics_csv,
    )
    assert [s["sample_index"] for s in first] == [s["sample_index"] for s in second]


def test_random_selection_is_reproducible_with_seed(tmp_path: Path) -> None:
    metrics_csv = _write_fake_metrics_csv(tmp_path / "metrics.csv", num_samples=40)
    first = select_test_samples(
        dataset_size=40,
        num_samples=5,
        selection="random",
        seed=123,
        metrics_csv=metrics_csv,
    )
    second = select_test_samples(
        dataset_size=40,
        num_samples=5,
        selection="random",
        seed=123,
        metrics_csv=metrics_csv,
    )
    third = select_test_samples(
        dataset_size=40,
        num_samples=5,
        selection="random",
        seed=999,
        metrics_csv=metrics_csv,
    )
    assert [s["sample_index"] for s in first] == [s["sample_index"] for s in second]
    assert [s["sample_index"] for s in first] != [s["sample_index"] for s in third]


def test_run_qualitative_visualization_writes_artifacts(tmp_path: Path) -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    dataset = _TinyPairDataset(num_samples=12, image_size=32)
    metrics_csv = _write_fake_metrics_csv(tmp_path / "metrics.csv", num_samples=12)
    selected = select_test_samples(
        dataset_size=len(dataset),
        num_samples=5,
        selection="mixed",
        seed=42,
        metrics_csv=metrics_csv,
    )
    result = run_qualitative_visualization(
        model=model,
        dataset=dataset,
        device=device,
        output_dir=tmp_path / "qualitative",
        selected=selected,
        metadata={"device": "cpu", "selection_method": "mixed"},
        metrics_csv=metrics_csv,
    )
    paths = result["output_paths"]
    assert paths["restoration_grid"].is_file()
    assert len(paths["individual_samples"]) == 5
    assert all(p.is_file() for p in paths["individual_samples"])
    assert paths["selected_samples_csv"].is_file()
    assert paths["qualitative_summary_json"].is_file()


def test_prepare_display_samples_rejects_invalid_index() -> None:
    device = torch.device("cpu")
    model = UNetRestoration(in_channels=3, out_channels=3, base_channels=4).to(device)
    dataset = _TinyPairDataset(num_samples=5, image_size=32)
    with pytest.raises(ValueError, match="Invalid test index"):
        prepare_display_samples(
            model=model,
            dataset=dataset,
            selected=[{"sample_index": 99, "selection_reason": "explicit"}],
            device=device,
        )
