"""Evaluation utilities for quantitative test-set assessment."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.metrics import calculate_mae, calculate_mse, calculate_psnr, calculate_ssim
from src.model import UNetRestoration


PSNR_THRESHOLD_DB: float = 20.0
SSIM_THRESHOLD: float = 0.65


def load_trained_model(
    checkpoint_path: str | Path,
    device: torch.device,
    expected_base_channels: int = 16,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained ``UNetRestoration`` checkpoint for evaluation.

    Args:
        checkpoint_path: Path to a training checkpoint (typically ``best_model.pt``).
        device: Target device for the model.
        expected_base_channels: Required ``base_channels`` width.

    Returns:
        Tuple of ``(model, checkpoint_dict)``.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
        ValueError: If checkpoint ``base_channels`` does not match the expected value.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path.resolve()}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint is not a dictionary: {checkpoint_path}")

    model_config = checkpoint.get("model_config") or {}
    ckpt_base = model_config.get("base_channels")
    if ckpt_base is None:
        raise ValueError(
            f"Checkpoint is missing model_config['base_channels']: {checkpoint_path}"
        )
    ckpt_base = int(ckpt_base)
    if ckpt_base != expected_base_channels:
        raise ValueError(
            f"Checkpoint architecture mismatch: checkpoint has "
            f"base_channels={ckpt_base}, but expected "
            f"base_channels={expected_base_channels}. "
            f"Load with --base-channels {ckpt_base}, or use a matching checkpoint."
        )

    in_channels = int(model_config.get("in_channels", 3))
    out_channels = int(model_config.get("out_channels", 3))

    model = UNetRestoration(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=expected_base_channels,
    )
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint missing 'model_state_dict': {checkpoint_path}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def evaluate_batch(
    model: nn.Module,
    damaged: torch.Tensor,
    target: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Evaluate one batch for baseline (damaged) and restored (model) metrics.

    Args:
        model: Restoration model in eval mode.
        damaged: Damaged input images ``[B, C, H, W]``.
        target: Pristine target images ``[B, C, H, W]``.
        device: Device used for inference.

    Returns:
        Dictionary of per-image metric tensors with shape ``[B]`` for each key.
    """
    damaged = damaged.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)

    with torch.inference_mode():
        restored = model(damaged).clamp(0.0, 1.0)

        baseline_mse = calculate_mse(damaged, target)
        restored_mse = calculate_mse(restored, target)
        baseline_mae = calculate_mae(damaged, target)
        restored_mae = calculate_mae(restored, target)
        baseline_psnr = calculate_psnr(damaged, target)
        restored_psnr = calculate_psnr(restored, target)
        baseline_ssim = calculate_ssim(damaged, target)
        restored_ssim = calculate_ssim(restored, target)

    return {
        "baseline_psnr": baseline_psnr.detach().cpu(),
        "restored_psnr": restored_psnr.detach().cpu(),
        "baseline_ssim": baseline_ssim.detach().cpu(),
        "restored_ssim": restored_ssim.detach().cpu(),
        "baseline_mse": baseline_mse.detach().cpu(),
        "restored_mse": restored_mse.detach().cpu(),
        "baseline_mae": baseline_mae.detach().cpu(),
        "restored_mae": restored_mae.detach().cpu(),
    }


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    *,
    max_batches: Optional[int] = None,
) -> list[dict[str, float]]:
    """Evaluate a model on the full (or truncated) test loader.

    Metrics are collected per image first; no batch-mean averaging is used for
    the final summary statistics.

    Args:
        model: Trained restoration model.
        test_loader: Test ``DataLoader`` with ``shuffle=False``.
        device: Evaluation device.
        max_batches: Optional limit on the number of batches (smoke tests).

    Returns:
        List of per-image metric dictionaries.
    """
    model.eval()
    records: list[dict[str, float]] = []
    sample_index = 0

    total_batches = len(test_loader)
    if max_batches is not None:
        total_batches = min(total_batches, max_batches)

    progress = tqdm(
        enumerate(test_loader),
        total=total_batches,
        desc="Evaluating test set",
        leave=True,
    )

    for batch_idx, batch in progress:
        if max_batches is not None and batch_idx >= max_batches:
            break

        damaged = batch["damaged"]
        target = batch["target"]
        batch_metrics = evaluate_batch(model, damaged, target, device)
        batch_size = damaged.shape[0]

        for i in range(batch_size):
            records.append(
                {
                    "sample_index": sample_index,
                    "baseline_psnr": float(batch_metrics["baseline_psnr"][i]),
                    "restored_psnr": float(batch_metrics["restored_psnr"][i]),
                    "baseline_ssim": float(batch_metrics["baseline_ssim"][i]),
                    "restored_ssim": float(batch_metrics["restored_ssim"][i]),
                    "baseline_mse": float(batch_metrics["baseline_mse"][i]),
                    "restored_mse": float(batch_metrics["restored_mse"][i]),
                    "baseline_mae": float(batch_metrics["baseline_mae"][i]),
                    "restored_mae": float(batch_metrics["restored_mae"][i]),
                }
            )
            sample_index += 1

    return records


def _scalar_stats(values: list[float]) -> dict[str, float]:
    """Compute mean/std/min/max/median for a list of floats."""
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()) if len(values) > 0 else 0.0,
        "min": float(tensor.min().item()),
        "max": float(tensor.max().item()),
        "median": float(tensor.median().item()),
    }


def summarize_metrics(per_image_records: list[dict[str, float]]) -> dict[str, Any]:
    """Aggregate per-image metrics into baseline/restored summaries and deltas.

    Args:
        per_image_records: List of per-image metric dictionaries.

    Returns:
        Nested summary dictionary with statistics and improvements.
    """
    if not per_image_records:
        raise ValueError("Cannot summarize an empty metrics list.")

    metric_names = ("psnr", "ssim", "mse", "mae")
    baseline: dict[str, dict[str, float]] = {}
    restored: dict[str, dict[str, float]] = {}

    for name in metric_names:
        baseline_values = [row[f"baseline_{name}"] for row in per_image_records]
        restored_values = [row[f"restored_{name}"] for row in per_image_records]
        baseline[name] = _scalar_stats(baseline_values)
        restored[name] = _scalar_stats(restored_values)

    psnr_improvement = restored["psnr"]["mean"] - baseline["psnr"]["mean"]
    ssim_improvement = restored["ssim"]["mean"] - baseline["ssim"]["mean"]
    mse_reduction = baseline["mse"]["mean"] - restored["mse"]["mean"]
    mae_reduction = baseline["mae"]["mean"] - restored["mae"]["mean"]

    mse_reduction_pct: Optional[float]
    mae_reduction_pct: Optional[float]
    if baseline["mse"]["mean"] != 0.0:
        mse_reduction_pct = 100.0 * mse_reduction / baseline["mse"]["mean"]
    else:
        mse_reduction_pct = None
    if baseline["mae"]["mean"] != 0.0:
        mae_reduction_pct = 100.0 * mae_reduction / baseline["mae"]["mean"]
    else:
        mae_reduction_pct = None

    psnr_passed = restored["psnr"]["mean"] >= PSNR_THRESHOLD_DB
    ssim_passed = restored["ssim"]["mean"] >= SSIM_THRESHOLD

    return {
        "num_samples": len(per_image_records),
        "baseline": baseline,
        "restored": restored,
        "improvements": {
            "psnr_improvement": psnr_improvement,
            "ssim_improvement": ssim_improvement,
            "mse_reduction": mse_reduction,
            "mae_reduction": mae_reduction,
            "mse_reduction_percent": mse_reduction_pct,
            "mae_reduction_percent": mae_reduction_pct,
        },
        "thresholds": {
            "psnr_threshold_db": PSNR_THRESHOLD_DB,
            "ssim_threshold": SSIM_THRESHOLD,
            "psnr_passed": psnr_passed,
            "ssim_passed": ssim_passed,
        },
    }


def save_per_image_metrics(
    per_image_records: list[dict[str, float]],
    path: str | Path,
) -> Path:
    """Write per-image metrics to a CSV file.

    Args:
        per_image_records: Per-image metric rows.
        path: Destination CSV path.

    Returns:
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_index",
        "baseline_psnr",
        "restored_psnr",
        "baseline_ssim",
        "restored_ssim",
        "baseline_mse",
        "restored_mse",
        "baseline_mae",
        "restored_mae",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_image_records:
            writer.writerow(
                {
                    "sample_index": row["sample_index"],
                    "baseline_psnr": f"{row['baseline_psnr']:.6f}",
                    "restored_psnr": f"{row['restored_psnr']:.6f}",
                    "baseline_ssim": f"{row['baseline_ssim']:.8f}",
                    "restored_ssim": f"{row['restored_ssim']:.8f}",
                    "baseline_mse": f"{row['baseline_mse']:.10f}",
                    "restored_mse": f"{row['restored_mse']:.10f}",
                    "baseline_mae": f"{row['baseline_mae']:.10f}",
                    "restored_mae": f"{row['restored_mae']:.10f}",
                }
            )
    return path


def save_summary_results(
    summary: dict[str, Any],
    *,
    csv_path: str | Path,
    json_path: str | Path,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save summary statistics to CSV and JSON.

    Args:
        summary: Output of :func:`summarize_metrics`.
        csv_path: Destination summary CSV.
        json_path: Destination summary JSON.
        metadata: Extra run metadata merged into the JSON payload.

    Returns:
        Tuple of ``(csv_path, json_path)``.
    """
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["method", "metric", "mean", "std", "median", "min", "max"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for method in ("baseline", "restored"):
            for metric in ("psnr", "ssim", "mse", "mae"):
                stats = summary[method][metric]
                writer.writerow(
                    {
                        "method": method,
                        "metric": metric,
                        "mean": stats["mean"],
                        "std": stats["std"],
                        "median": stats["median"],
                        "min": stats["min"],
                        "max": stats["max"],
                    }
                )

    payload = {
        **metadata,
        "num_test_samples": summary["num_samples"],
        "baseline_metrics": summary["baseline"],
        "restored_metrics": summary["restored"],
        "improvements": summary["improvements"],
        "psnr_threshold_status": (
            "PASSED" if summary["thresholds"]["psnr_passed"] else "NOT PASSED"
        ),
        "ssim_threshold_status": (
            "PASSED" if summary["thresholds"]["ssim_passed"] else "NOT PASSED"
        ),
        "thresholds": summary["thresholds"],
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)

    return csv_path, json_path


def create_markdown_table(
    summary: dict[str, Any],
    *,
    metadata: dict[str, Any],
    path: str | Path,
) -> Path:
    """Create a Markdown evaluation report with summary tables.

    Args:
        summary: Output of :func:`summarize_metrics`.
        metadata: Run metadata (checkpoint, device, etc.).
        path: Destination Markdown path.

    Returns:
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    baseline = summary["baseline"]
    restored = summary["restored"]
    improvements = summary["improvements"]
    thresholds = summary["thresholds"]

    psnr_status = "PASSED" if thresholds["psnr_passed"] else "NOT PASSED"
    ssim_status = "PASSED" if thresholds["ssim_passed"] else "NOT PASSED"

    mse_pct = improvements["mse_reduction_percent"]
    mae_pct = improvements["mae_reduction_percent"]
    mse_pct_str = f"{mse_pct:.2f}%" if mse_pct is not None else "N/A"
    mae_pct_str = f"{mae_pct:.2f}%" if mae_pct is not None else "N/A"

    lines = [
        "# Evaluation Results",
        "",
        "## 1. Evaluation settings",
        "",
        f"- Checkpoint: `{metadata.get('checkpoint_path', 'N/A')}`",
        f"- Checkpoint epoch: {metadata.get('checkpoint_epoch', 'N/A')}",
        f"- Base channels: {metadata.get('base_channels', 'N/A')}",
        f"- Image size: {metadata.get('image_size', 'N/A')}",
        f"- Batch size: {metadata.get('batch_size', 'N/A')}",
        f"- Device: {metadata.get('device', 'N/A')}",
        f"- Test samples evaluated: {summary['num_samples']}",
        f"- Total evaluation time (s): {metadata.get('total_evaluation_time_seconds', 'N/A')}",
        "",
        "## 2. Main comparison table",
        "",
        "| Method | PSNR Mean (dB) | SSIM Mean | MSE Mean | MAE Mean |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Damaged Input | {baseline['psnr']['mean']:.4f} | "
            f"{baseline['ssim']['mean']:.6f} | "
            f"{baseline['mse']['mean']:.8f} | "
            f"{baseline['mae']['mean']:.8f} |"
        ),
        (
            f"| Restored Output | {restored['psnr']['mean']:.4f} | "
            f"{restored['ssim']['mean']:.6f} | "
            f"{restored['mse']['mean']:.8f} | "
            f"{restored['mae']['mean']:.8f} |"
        ),
        "",
        "## 3. Restored output statistics",
        "",
        "| Metric | Mean | Std | Median | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| PSNR | {restored['psnr']['mean']:.4f} | {restored['psnr']['std']:.4f} | "
            f"{restored['psnr']['median']:.4f} | {restored['psnr']['min']:.4f} | "
            f"{restored['psnr']['max']:.4f} |"
        ),
        (
            f"| SSIM | {restored['ssim']['mean']:.6f} | {restored['ssim']['std']:.6f} | "
            f"{restored['ssim']['median']:.6f} | {restored['ssim']['min']:.6f} | "
            f"{restored['ssim']['max']:.6f} |"
        ),
        (
            f"| MSE | {restored['mse']['mean']:.8f} | {restored['mse']['std']:.8f} | "
            f"{restored['mse']['median']:.8f} | {restored['mse']['min']:.8f} | "
            f"{restored['mse']['max']:.8f} |"
        ),
        (
            f"| MAE | {restored['mae']['mean']:.8f} | {restored['mae']['std']:.8f} | "
            f"{restored['mae']['median']:.8f} | {restored['mae']['min']:.8f} | "
            f"{restored['mae']['max']:.8f} |"
        ),
        "",
        "## 4. Baseline vs restored improvements",
        "",
        f"- PSNR improvement (restored − baseline): {improvements['psnr_improvement']:.4f} dB",
        f"- SSIM improvement (restored − baseline): {improvements['ssim_improvement']:.6f}",
        f"- MSE reduction (baseline − restored): {improvements['mse_reduction']:.8f}",
        f"- MAE reduction (baseline − restored): {improvements['mae_reduction']:.8f}",
        f"- MSE reduction percent: {mse_pct_str}",
        f"- MAE reduction percent: {mae_pct_str}",
        "",
        "## 5. Project threshold status",
        "",
        f"- PSNR ≥ {thresholds['psnr_threshold_db']:.0f} dB: **{psnr_status}**",
        f"- SSIM ≥ {thresholds['ssim_threshold']:.2f}: **{ssim_status}**",
        "",
        "## 6. Brief analysis",
        "",
        "Higher PSNR/SSIM and lower MSE/MAE relative to the damaged baseline indicate "
        "quantitative improvement on the held-out test set. Threshold checks above "
        "refer only to the restored mean metrics. Qualitative visual inspection of "
        "sample outputs is deferred to Stage 5 and is required before drawing stronger "
        "conclusions about perceptual restoration quality.",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def print_evaluation_summary(summary: dict[str, Any], output_paths: dict[str, Path]) -> None:
    """Print the final evaluation tables and threshold status to the terminal."""
    baseline = summary["baseline"]
    restored = summary["restored"]
    improvements = summary["improvements"]
    thresholds = summary["thresholds"]

    psnr_status = "PASSED" if thresholds["psnr_passed"] else "NOT PASSED"
    ssim_status = "PASSED" if thresholds["ssim_passed"] else "NOT PASSED"

    print()
    print("=" * 60)
    print("Test Evaluation Results")
    print("=" * 60)
    print(
        f"{'Method':<18} {'PSNR (dB)':>10} {'SSIM':>10} {'MSE':>14} {'MAE':>14}"
    )
    print(
        f"{'Damaged Input':<18} "
        f"{baseline['psnr']['mean']:10.4f} "
        f"{baseline['ssim']['mean']:10.6f} "
        f"{baseline['mse']['mean']:14.8f} "
        f"{baseline['mae']['mean']:14.8f}"
    )
    print(
        f"{'Restored Output':<18} "
        f"{restored['psnr']['mean']:10.4f} "
        f"{restored['ssim']['mean']:10.6f} "
        f"{restored['mse']['mean']:14.8f} "
        f"{restored['mae']['mean']:14.8f}"
    )
    print()
    print("Average improvements:")
    print(f"PSNR: {improvements['psnr_improvement']:.4f} dB")
    print(f"SSIM: {improvements['ssim_improvement']:.6f}")
    print(f"MSE reduction: {improvements['mse_reduction']:.8f}")
    print(f"MAE reduction: {improvements['mae_reduction']:.8f}")
    if improvements["mse_reduction_percent"] is not None:
        print(f"MSE reduction percent: {improvements['mse_reduction_percent']:.2f}%")
    if improvements["mae_reduction_percent"] is not None:
        print(f"MAE reduction percent: {improvements['mae_reduction_percent']:.2f}%")
    print()
    print(f"PSNR >= {thresholds['psnr_threshold_db']:.0f} dB: {psnr_status}")
    print(f"SSIM >= {thresholds['ssim_threshold']:.2f}: {ssim_status}")
    print()
    print("Output files:")
    for name, path in output_paths.items():
        print(f"  {name}: {path.resolve()}")
    print()
    print("Evaluation completed successfully.")


def run_evaluation(
    *,
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    metadata: dict[str, Any],
    max_batches: Optional[int] = None,
) -> dict[str, Any]:
    """Run evaluation, write artifacts, and print the summary.

    Args:
        model: Loaded restoration model.
        test_loader: Test dataloader.
        device: Evaluation device.
        output_dir: Directory for CSV/JSON/Markdown outputs.
        metadata: Run metadata stored in JSON/Markdown.
        max_batches: Optional batch limit.

    Returns:
        Dictionary containing ``per_image``, ``summary``, and output paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    per_image = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        max_batches=max_batches,
    )
    elapsed = time.perf_counter() - start

    summary = summarize_metrics(per_image)
    metadata = {
        **metadata,
        "total_evaluation_time_seconds": elapsed,
        "number_of_test_samples": summary["num_samples"],
    }

    per_image_path = save_per_image_metrics(
        per_image, output_dir / "per_image_metrics.csv"
    )
    summary_csv_path, summary_json_path = save_summary_results(
        summary,
        csv_path=output_dir / "metrics_summary.csv",
        json_path=output_dir / "metrics_summary.json",
        metadata=metadata,
    )
    markdown_path = create_markdown_table(
        summary,
        metadata=metadata,
        path=output_dir / "evaluation_results.md",
    )

    output_paths = {
        "per_image_csv": per_image_path,
        "summary_csv": summary_csv_path,
        "summary_json": summary_json_path,
        "markdown": markdown_path,
    }
    print_evaluation_summary(summary, output_paths)

    return {
        "per_image": per_image,
        "summary": summary,
        "output_paths": output_paths,
        "metadata": metadata,
    }
