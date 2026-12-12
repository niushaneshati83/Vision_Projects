"""CLI entry point for qualitative restoration visualization (Stage 5)."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from typing import Optional

import torch

import config
from src.data_loader import create_dataloaders, set_seed
from src.evaluator import load_trained_model
from src.visualizer import run_qualitative_visualization, select_test_samples


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for qualitative visualization."""
    parser = argparse.ArgumentParser(
        description=(
            "Visualize damaged / ground-truth / restored triplets from the "
            "held-out test set (Stage 5)."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints_base16/best_model.pt",
        help="Path to the trained checkpoint (default: best_model.pt).",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=16,
        help="Expected U-Net base_channels width (must match the checkpoint).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of test samples to display (minimum 5 unless --smoke-test).",
    )
    parser.add_argument(
        "--selection",
        type=str,
        default="mixed",
        choices=["fixed", "random", "best", "worst", "mixed"],
        help="Sample selection strategy when --indices is not provided.",
    )
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit test indices (overrides --selection).",
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.QUALITATIVE_DIR,
        help="Directory for qualitative visualization outputs.",
    )
    parser.add_argument(
        "--metrics-csv",
        type=str,
        default=str(Path(config.EVALUATION_DIR) / "per_image_metrics.csv"),
        help="Path to per-image evaluation metrics CSV.",
    )
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Quick pipeline check with one sample. Writes to "
            "outputs/qualitative_smoke_test and does not overwrite the main "
            "qualitative directory."
        ),
    )
    return parser.parse_args(argv)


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


def main(argv: Optional[list[str]] = None) -> int:
    """Configure and run qualitative visualization."""
    args = parse_args(argv)

    output_dir = Path(args.output_dir)
    num_samples = args.num_samples
    smoke_test = bool(args.smoke_test)

    if smoke_test:
        num_samples = 1
        output_dir = Path(config.QUALITATIVE_SMOKE_DIR)
        print("=== SMOKE TEST MODE ===")
        print("Visualizing 1 test sample.")
        print(f"Outputs will be written under: {output_dir}")
        print()
    elif num_samples < 5:
        raise ValueError(
            f"--num-samples must be >= 5 for the main run, got {num_samples}. "
            "Use --smoke-test for a single-sample pipeline check."
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.checkpoint)
    model, checkpoint = load_trained_model(
        checkpoint_path=checkpoint_path,
        device=device,
        expected_base_channels=args.base_channels,
    )

    _, _, test_loader = create_dataloaders(
        image_size=config.IMAGE_SIZE,
        batch_size=1,
        validation_size=config.VALIDATION_SIZE,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    test_dataset = test_loader.dataset
    num_test_samples = len(test_dataset)

    selection_method = "explicit" if args.indices is not None else args.selection
    selected = select_test_samples(
        dataset_size=num_test_samples,
        num_samples=num_samples,
        selection=args.selection,
        seed=args.seed,
        metrics_csv=args.metrics_csv,
        indices=args.indices,
    )

    checkpoint_epoch = checkpoint.get("epoch", "N/A")
    image_size = checkpoint.get("image_size", config.IMAGE_SIZE)

    print_hardware_info(device)
    print(f"Checkpoint: {checkpoint_path.resolve()}")
    print(f"Checkpoint epoch: {checkpoint_epoch}")
    print(f"Base channels: {args.base_channels}")
    print(f"Number of test samples: {num_test_samples}")
    print(f"Number of selected samples: {len(selected)}")
    print(f"Selection method: {selection_method}")
    print()

    metadata = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "base_channels": args.base_channels,
        "device": str(device),
        "image_size": image_size,
        "number_of_displayed_samples": len(selected),
        "selection_method": selection_method,
        "seed": args.seed,
        "metrics_csv": str(Path(args.metrics_csv).resolve()),
        "smoke_test": smoke_test,
    }

    result = run_qualitative_visualization(
        model=model,
        dataset=test_dataset,
        device=device,
        output_dir=output_dir,
        selected=selected,
        metadata=metadata,
        metrics_csv=args.metrics_csv,
    )

    display_samples = result["display_samples"]
    print(f"{'Order':>5} | {'Test Index':>10} | {'Reason':<24} | "
          f"{'Restored PSNR':>13} | {'Restored SSIM':>13}")
    print("-" * 78)
    for order, sample in enumerate(display_samples, start=1):
        metrics = sample["metrics"]
        print(
            f"{order:>5} | {int(sample['sample_index']):>10} | "
            f"{str(sample.get('selection_reason', '')):<24} | "
            f"{metrics['restored_psnr']:13.4f} | "
            f"{metrics['restored_ssim']:13.6f}"
        )

    paths = result["output_paths"]
    print()
    print("Qualitative visualization completed successfully.")
    print(f"restoration_grid.png: {paths['restoration_grid'].resolve()}")
    for path in paths["individual_samples"]:
        print(f"{path.name}: {path.resolve()}")
    print(f"selected_samples.csv: {paths['selected_samples_csv'].resolve()}")
    print(
        f"qualitative_summary.json: {paths['qualitative_summary_json'].resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
