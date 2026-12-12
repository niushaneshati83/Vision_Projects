"""Qualitative visualization utilities for photo restoration outputs."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.metrics import calculate_psnr, calculate_ssim


FIXED_FALLBACK_INDICES: tuple[int, ...] = (0, 100, 200, 300, 400)
SELECTION_MODES: tuple[str, ...] = ("fixed", "random", "best", "worst", "mixed")


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert a CHW image tensor to an HWC NumPy array in ``[0, 1]``.

    Args:
        tensor: Image tensor of shape ``[C, H, W]``.

    Returns:
        Float NumPy array of shape ``[H, W, C]`` with values in ``[0, 1]``.

    Raises:
        TypeError: If ``tensor`` is not a ``torch.Tensor``.
        ValueError: If rank/channels are invalid.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}.")
    if tensor.ndim != 3:
        raise ValueError(f"Expected tensor shape [C, H, W], got {tuple(tensor.shape)}.")
    if tensor.shape[0] != 3:
        raise ValueError(
            f"Expected 3 channels (RGB), got {tensor.shape[0]} channels."
        )

    array = (
        tensor.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )
    return array


def _load_metrics_rows(metrics_csv: str | Path) -> list[dict[str, float]]:
    """Load per-image evaluation metrics from CSV."""
    path = Path(metrics_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {path}")

    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "sample_index",
            "baseline_psnr",
            "restored_psnr",
            "baseline_ssim",
            "restored_ssim",
        }
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Metrics CSV is missing required columns {sorted(required)}: {path}"
            )
        for raw in reader:
            rows.append(
                {
                    "sample_index": int(float(raw["sample_index"])),
                    "baseline_psnr": float(raw["baseline_psnr"]),
                    "restored_psnr": float(raw["restored_psnr"]),
                    "baseline_ssim": float(raw["baseline_ssim"]),
                    "restored_ssim": float(raw["restored_ssim"]),
                    "psnr_improvement": float(raw["restored_psnr"])
                    - float(raw["baseline_psnr"]),
                    "ssim_improvement": float(raw["restored_ssim"])
                    - float(raw["baseline_ssim"]),
                }
            )
    if not rows:
        raise ValueError(f"Metrics CSV is empty: {path}")
    return rows


def _dedupe_preserve_order(indices: Sequence[int]) -> list[int]:
    """Remove duplicate indices while preserving first-seen order."""
    seen: set[int] = set()
    unique: list[int] = []
    for index in indices:
        if index not in seen:
            seen.add(index)
            unique.append(int(index))
    return unique


def _validate_indices(indices: Sequence[int], dataset_size: int) -> list[int]:
    """Validate and return unique non-negative test indices."""
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive.")
    validated: list[int] = []
    for index in indices:
        idx = int(index)
        if idx < 0 or idx >= dataset_size:
            raise ValueError(
                f"Invalid test index {idx}: must be in [0, {dataset_size - 1}]."
            )
        validated.append(idx)
    unique = _dedupe_preserve_order(validated)
    if not unique:
        raise ValueError("No valid sample indices were provided.")
    return unique


def select_test_samples(
    *,
    dataset_size: int,
    num_samples: int = 5,
    selection: str = "mixed",
    seed: int = 42,
    metrics_csv: Optional[str | Path] = None,
    indices: Optional[Sequence[int]] = None,
) -> list[dict[str, Any]]:
    """Select test-set sample indices for qualitative display.

    Args:
        dataset_size: Number of samples in the test dataset.
        num_samples: Desired number of samples (after deduplication may be fewer
            only when explicit indices are shorter; otherwise filled when possible).
        selection: One of ``fixed``, ``random``, ``best``, ``worst``, ``mixed``.
        seed: Random seed for reproducible random choices.
        metrics_csv: Optional path to ``per_image_metrics.csv``.
        indices: Optional explicit test indices (overrides ``selection``).

    Returns:
        List of dictionaries with ``sample_index`` and ``selection_reason``.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if selection not in SELECTION_MODES:
        raise ValueError(
            f"Unknown selection mode '{selection}'. "
            f"Expected one of {SELECTION_MODES}."
        )

    if indices is not None:
        unique = _validate_indices(indices, dataset_size)
        return [
            {"sample_index": idx, "selection_reason": "explicit"}
            for idx in unique
        ]

    metrics_rows: Optional[list[dict[str, float]]] = None
    if metrics_csv is not None and Path(metrics_csv).is_file():
        metrics_rows = _load_metrics_rows(metrics_csv)
    elif metrics_csv is not None:
        print(
            f"WARNING: Metrics CSV not found at '{metrics_csv}'. "
            f"Falling back to fixed test indices {FIXED_FALLBACK_INDICES}."
        )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []

    if metrics_rows is None:
        fallback = [
            idx for idx in FIXED_FALLBACK_INDICES if 0 <= idx < dataset_size
        ]
        if len(fallback) < num_samples:
            # Fill remaining with evenly spaced indices.
            extras = [
                int(round(i * (dataset_size - 1) / max(num_samples - 1, 1)))
                for i in range(num_samples)
            ]
            fallback = _dedupe_preserve_order(fallback + extras)[:num_samples]
        else:
            fallback = fallback[:num_samples]
        return [
            {"sample_index": idx, "selection_reason": "fixed_fallback"}
            for idx in _validate_indices(fallback, dataset_size)
        ]

    by_index = {int(row["sample_index"]): row for row in metrics_rows}

    def _take_unique(
        candidates: Sequence[int],
        reason: str,
        needed: int,
    ) -> None:
        for idx in candidates:
            if len(selected) >= needed:
                break
            if any(item["sample_index"] == idx for item in selected):
                continue
            if idx not in by_index and not (0 <= idx < dataset_size):
                continue
            if idx < 0 or idx >= dataset_size:
                continue
            selected.append({"sample_index": int(idx), "selection_reason": reason})

    if selection == "fixed":
        spaced = [
            int(round(i * (dataset_size - 1) / max(num_samples - 1, 1)))
            for i in range(num_samples)
        ]
        _take_unique(spaced, "fixed", num_samples)
    elif selection == "random":
        pool = list(range(dataset_size))
        rng.shuffle(pool)
        _take_unique(pool, "random", num_samples)
    elif selection == "best":
        ranked = sorted(
            metrics_rows,
            key=lambda row: row["restored_psnr"],
            reverse=True,
        )
        _take_unique(
            [int(row["sample_index"]) for row in ranked],
            "best_restored_psnr",
            num_samples,
        )
    elif selection == "worst":
        ranked = sorted(metrics_rows, key=lambda row: row["restored_psnr"])
        _take_unique(
            [int(row["sample_index"]) for row in ranked],
            "worst_restored_psnr",
            num_samples,
        )
    else:  # mixed
        high = max(metrics_rows, key=lambda row: row["restored_psnr"])
        low = min(metrics_rows, key=lambda row: row["restored_psnr"])
        most_improved = max(metrics_rows, key=lambda row: row["psnr_improvement"])
        least_improved = min(metrics_rows, key=lambda row: row["psnr_improvement"])
        _take_unique([int(high["sample_index"])], "high_restored_psnr", num_samples)
        _take_unique([int(low["sample_index"])], "low_restored_psnr", num_samples)
        _take_unique(
            [int(most_improved["sample_index"])],
            "most_psnr_improvement",
            num_samples,
        )
        _take_unique(
            [int(least_improved["sample_index"])],
            "least_psnr_improvement",
            num_samples,
        )
        pool = list(range(dataset_size))
        rng.shuffle(pool)
        _take_unique(pool, "random", num_samples)

    if len(selected) < num_samples:
        pool = list(range(dataset_size))
        rng.shuffle(pool)
        _take_unique(pool, "fill", num_samples)

    return selected[:num_samples]


def restore_samples(
    model: nn.Module,
    damaged_batch: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Run the restoration model on a batch of damaged images.

    Args:
        model: Trained restoration model.
        damaged_batch: Damaged images ``[B, 3, H, W]``.
        device: Inference device.

    Returns:
        Restored images ``[B, 3, H, W]`` clamped to ``[0, 1]`` on CPU.
    """
    if damaged_batch.ndim != 4 or damaged_batch.shape[1] != 3:
        raise ValueError(
            f"Expected damaged_batch shape [B, 3, H, W], got {tuple(damaged_batch.shape)}."
        )

    model.eval()
    with torch.inference_mode():
        restored = model(damaged_batch.to(device)).clamp(0.0, 1.0)
    return restored.detach().cpu()


def _metrics_for_sample(
    sample_index: int,
    damaged: torch.Tensor,
    target: torch.Tensor,
    restored: torch.Tensor,
    metrics_lookup: Optional[dict[int, dict[str, float]]],
) -> dict[str, float]:
    """Return baseline/restored PSNR/SSIM for one sample."""
    if metrics_lookup is not None and sample_index in metrics_lookup:
        row = metrics_lookup[sample_index]
        return {
            "baseline_psnr": float(row["baseline_psnr"]),
            "restored_psnr": float(row["restored_psnr"]),
            "baseline_ssim": float(row["baseline_ssim"]),
            "restored_ssim": float(row["restored_ssim"]),
            "psnr_improvement": float(row["psnr_improvement"]),
            "ssim_improvement": float(row["ssim_improvement"]),
        }

    damaged_b = damaged.unsqueeze(0)
    target_b = target.unsqueeze(0)
    restored_b = restored.unsqueeze(0)
    baseline_psnr = float(calculate_psnr(damaged_b, target_b)[0])
    restored_psnr = float(calculate_psnr(restored_b, target_b)[0])
    baseline_ssim = float(calculate_ssim(damaged_b, target_b)[0])
    restored_ssim = float(calculate_ssim(restored_b, target_b)[0])
    return {
        "baseline_psnr": baseline_psnr,
        "restored_psnr": restored_psnr,
        "baseline_ssim": baseline_ssim,
        "restored_ssim": restored_ssim,
        "psnr_improvement": restored_psnr - baseline_psnr,
        "ssim_improvement": restored_ssim - baseline_ssim,
    }


def create_single_sample_figure(
    *,
    damaged: torch.Tensor,
    target: torch.Tensor,
    restored: torch.Tensor,
    sample_index: int,
    metrics: dict[str, float],
    output_path: str | Path,
) -> Path:
    """Create and save a 1×3 figure for a single test sample.

    Args:
        damaged: Damaged image ``[3, H, W]``.
        target: Ground-truth image ``[3, H, W]``.
        restored: Model output ``[3, H, W]``.
        sample_index: Original test-set index.
        metrics: Metric dictionary for annotations.
        output_path: Destination PNG path.

    Returns:
        The written path.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = [
        ("Damaged Input", tensor_to_image(damaged)),
        ("Ground Truth", tensor_to_image(target)),
        ("Restored Output", tensor_to_image(restored)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), facecolor="white")
    for ax, (title, image) in zip(axes, images):
        ax.imshow(image, aspect="equal")
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.suptitle(f"Test Sample {sample_index}", fontsize=14, fontweight="bold")
    subtitle = (
        f"Baseline PSNR: {metrics['baseline_psnr']:.4f} dB  |  "
        f"Restored PSNR: {metrics['restored_psnr']:.4f} dB\n"
        f"Baseline SSIM: {metrics['baseline_ssim']:.6f}  |  "
        f"Restored SSIM: {metrics['restored_ssim']:.6f}"
    )
    fig.text(0.5, 0.02, subtitle, ha="center", va="bottom", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def create_restoration_grid(
    *,
    samples: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Create and save a multi-row restoration comparison grid.

    Each item in ``samples`` must contain keys:
    ``sample_index``, ``damaged``, ``target``, ``restored``, ``metrics``.

    Args:
        samples: Selected sample dictionaries with tensors and metrics.
        output_path: Destination PNG path.

    Returns:
        The written path.
    """
    if not samples:
        raise ValueError("samples must not be empty.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = len(samples)
    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(12, 3.2 * n_rows),
        facecolor="white",
    )
    if n_rows == 1:
        axes = np.array([axes])

    column_titles = ("Damaged Input", "Ground Truth", "Restored Output")
    for row_idx, sample in enumerate(samples):
        damaged_img = tensor_to_image(sample["damaged"])
        target_img = tensor_to_image(sample["target"])
        restored_img = tensor_to_image(sample["restored"])
        metrics = sample["metrics"]
        sample_index = int(sample["sample_index"])

        row_images = (damaged_img, target_img, restored_img)
        for col_idx, image in enumerate(row_images):
            ax = axes[row_idx, col_idx]
            ax.imshow(image, aspect="equal")
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(column_titles[col_idx], fontsize=12, pad=8)
            if col_idx == 0:
                ax.set_ylabel(
                    f"Sample {sample_index}",
                    fontsize=10,
                    rotation=90,
                    labelpad=8,
                )
                ax.axis("on")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            if col_idx == 2:
                ax.set_xlabel(
                    f"PSNR: {metrics['restored_psnr']:.4f} dB\n"
                    f"SSIM: {metrics['restored_ssim']:.6f}",
                    fontsize=9,
                    labelpad=6,
                )

    fig.suptitle(
        "Qualitative Image Restoration Results",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.02, 0.01, 1, 0.97), h_pad=1.5, w_pad=0.8)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def save_selected_samples_information(
    *,
    samples: Sequence[dict[str, Any]],
    csv_path: str | Path,
    json_path: str | Path,
    metadata: dict[str, Any],
    output_paths: dict[str, str],
) -> tuple[Path, Path]:
    """Save selected-sample CSV and qualitative summary JSON.

    Args:
        samples: Display samples with tensors, metrics, and reasons.
        csv_path: Destination CSV path.
        json_path: Destination JSON path.
        metadata: Run metadata for the JSON summary.
        output_paths: Mapping of artifact names to file paths.

    Returns:
        Tuple of ``(csv_path, json_path)``.
    """
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "display_order",
        "sample_index",
        "selection_reason",
        "baseline_psnr",
        "restored_psnr",
        "psnr_improvement",
        "baseline_ssim",
        "restored_ssim",
        "ssim_improvement",
        "damaged_min",
        "damaged_max",
        "target_min",
        "target_max",
        "restored_min",
        "restored_max",
    ]

    csv_rows: list[dict[str, Any]] = []
    json_samples: list[dict[str, Any]] = []

    for order, sample in enumerate(samples, start=1):
        damaged = sample["damaged"]
        target = sample["target"]
        restored = sample["restored"]
        metrics = sample["metrics"]
        row = {
            "display_order": order,
            "sample_index": int(sample["sample_index"]),
            "selection_reason": sample.get("selection_reason", ""),
            "baseline_psnr": float(metrics["baseline_psnr"]),
            "restored_psnr": float(metrics["restored_psnr"]),
            "psnr_improvement": float(metrics["psnr_improvement"]),
            "baseline_ssim": float(metrics["baseline_ssim"]),
            "restored_ssim": float(metrics["restored_ssim"]),
            "ssim_improvement": float(metrics["ssim_improvement"]),
            "damaged_min": float(damaged.min()),
            "damaged_max": float(damaged.max()),
            "target_min": float(target.min()),
            "target_max": float(target.max()),
            "restored_min": float(restored.min()),
            "restored_max": float(restored.max()),
        }
        csv_rows.append(row)
        json_samples.append(
            {
                "display_order": order,
                "sample_index": row["sample_index"],
                "selection_reason": row["selection_reason"],
                "metrics": {
                    "baseline_psnr": row["baseline_psnr"],
                    "restored_psnr": row["restored_psnr"],
                    "psnr_improvement": row["psnr_improvement"],
                    "baseline_ssim": row["baseline_ssim"],
                    "restored_ssim": row["restored_ssim"],
                    "ssim_improvement": row["ssim_improvement"],
                },
                "value_ranges": {
                    "damaged": [row["damaged_min"], row["damaged_max"]],
                    "target": [row["target_min"], row["target_max"]],
                    "restored": [row["restored_min"], row["restored_max"]],
                },
            }
        )

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(
                {
                    **row,
                    "baseline_psnr": f"{row['baseline_psnr']:.6f}",
                    "restored_psnr": f"{row['restored_psnr']:.6f}",
                    "psnr_improvement": f"{row['psnr_improvement']:.6f}",
                    "baseline_ssim": f"{row['baseline_ssim']:.8f}",
                    "restored_ssim": f"{row['restored_ssim']:.8f}",
                    "ssim_improvement": f"{row['ssim_improvement']:.8f}",
                    "damaged_min": f"{row['damaged_min']:.6f}",
                    "damaged_max": f"{row['damaged_max']:.6f}",
                    "target_min": f"{row['target_min']:.6f}",
                    "target_max": f"{row['target_max']:.6f}",
                    "restored_min": f"{row['restored_min']:.6f}",
                    "restored_max": f"{row['restored_max']:.6f}",
                }
            )

    payload = {
        **metadata,
        "selected_test_indices": [int(s["sample_index"]) for s in samples],
        "output_file_paths": output_paths,
        "selected_samples": json_samples,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)

    return csv_path, json_path


def prepare_display_samples(
    *,
    model: nn.Module,
    dataset: Dataset,
    selected: Sequence[dict[str, Any]],
    device: torch.device,
    metrics_csv: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    """Fetch tensors, run restoration, and attach metrics for selected indices.

    Args:
        model: Loaded restoration model.
        dataset: Test dataset supporting integer indexing.
        selected: Output of :func:`select_test_samples`.
        device: Inference device.
        metrics_csv: Optional metrics CSV for annotated values.

    Returns:
        List of sample dictionaries ready for plotting/saving.
    """
    dataset_size = len(dataset)  # type: ignore[arg-type]
    metrics_lookup: Optional[dict[int, dict[str, float]]] = None
    if metrics_csv is not None and Path(metrics_csv).is_file():
        metrics_lookup = {
            int(row["sample_index"]): row for row in _load_metrics_rows(metrics_csv)
        }

    display_samples: list[dict[str, Any]] = []
    for item in selected:
        sample_index = int(item["sample_index"])
        if sample_index < 0 or sample_index >= dataset_size:
            raise ValueError(
                f"Invalid test index {sample_index}: "
                f"must be in [0, {dataset_size - 1}]."
            )
        pair = dataset[sample_index]
        damaged = pair["damaged"].detach().cpu().float()
        target = pair["target"].detach().cpu().float()
        restored = restore_samples(model, damaged.unsqueeze(0), device)[0]
        metrics = _metrics_for_sample(
            sample_index=sample_index,
            damaged=damaged,
            target=target,
            restored=restored,
            metrics_lookup=metrics_lookup,
        )
        display_samples.append(
            {
                "sample_index": sample_index,
                "selection_reason": item.get("selection_reason", ""),
                "damaged": damaged,
                "target": target,
                "restored": restored,
                "metrics": metrics,
            }
        )
    return display_samples


def run_qualitative_visualization(
    *,
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    output_dir: str | Path,
    selected: Sequence[dict[str, Any]],
    metadata: dict[str, Any],
    metrics_csv: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Generate grid/individual figures and metadata artifacts.

    Args:
        model: Loaded restoration model.
        dataset: Test dataset.
        device: Inference device.
        output_dir: Output directory for qualitative artifacts.
        selected: Selected sample descriptors.
        metadata: Run metadata stored in JSON.
        metrics_csv: Optional path to evaluation metrics CSV.

    Returns:
        Dictionary with display samples and output paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    display_samples = prepare_display_samples(
        model=model,
        dataset=dataset,
        selected=selected,
        device=device,
        metrics_csv=metrics_csv,
    )

    grid_path = create_restoration_grid(
        samples=display_samples,
        output_path=output_dir / "restoration_grid.png",
    )

    sample_paths: list[Path] = []
    for order, sample in enumerate(display_samples, start=1):
        path = create_single_sample_figure(
            damaged=sample["damaged"],
            target=sample["target"],
            restored=sample["restored"],
            sample_index=int(sample["sample_index"]),
            metrics=sample["metrics"],
            output_path=output_dir / f"sample_{order:03d}.png",
        )
        sample_paths.append(path)

    output_paths = {
        "restoration_grid": str(grid_path.resolve()),
        "individual_samples": [str(p.resolve()) for p in sample_paths],
        "selected_samples_csv": str((output_dir / "selected_samples.csv").resolve()),
        "qualitative_summary_json": str(
            (output_dir / "qualitative_summary.json").resolve()
        ),
    }

    csv_path, json_path = save_selected_samples_information(
        samples=display_samples,
        csv_path=output_dir / "selected_samples.csv",
        json_path=output_dir / "qualitative_summary.json",
        metadata=metadata,
        output_paths=output_paths,
    )

    return {
        "display_samples": display_samples,
        "output_paths": {
            "restoration_grid": grid_path,
            "individual_samples": sample_paths,
            "selected_samples_csv": csv_path,
            "qualitative_summary_json": json_path,
        },
    }
