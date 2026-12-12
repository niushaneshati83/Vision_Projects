"""CLI entry point for quantitative test-set evaluation (Stage 4)."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from typing import Optional

import torch

import config
from src.data_loader import create_dataloaders, set_seed
from src.evaluator import load_trained_model, run_evaluation


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate UNetRestoration on the held-out test set (Stage 4)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/checkpoints_base16/best_model.pt",
        help="Path to the trained checkpoint (default: best_model.pt).",
    )
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument(
        "--base-channels",
        type=int,
        default=16,
        help="Expected U-Net base_channels width (must match the checkpoint).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.EVALUATION_DIR,
        help="Directory for evaluation artifacts.",
    )
    parser.add_argument(
        "--max-test-batches",
        type=int,
        default=None,
        help="Optional limit on test batches (for quick checks).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Evaluate only 2 test batches and write to outputs/evaluation_smoke_test.",
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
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
    """Configure and run quantitative test evaluation."""
    args = parse_args(argv)

    output_dir = Path(args.output_dir)
    max_test_batches = args.max_test_batches

    if args.smoke_test:
        max_test_batches = 2
        output_dir = Path(config.EVALUATION_SMOKE_DIR)
        print("=== SMOKE TEST MODE ===")
        print("Evaluating only 2 test batches.")
        print(f"Outputs will be written under: {output_dir}")
        print()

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
        batch_size=args.batch_size,
        validation_size=config.VALIDATION_SIZE,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    num_test_samples = len(test_loader.dataset)
    checkpoint_epoch = checkpoint.get("epoch", "N/A")
    image_size = checkpoint.get("image_size", config.IMAGE_SIZE)

    print_hardware_info(device)
    print(f"Checkpoint path: {checkpoint_path.resolve()}")
    print(f"Checkpoint epoch: {checkpoint_epoch}")
    print(f"Base channels: {args.base_channels}")
    print(f"Batch size: {args.batch_size}")
    print(f"Number of test samples: {num_test_samples}")
    print(f"Image size: {image_size}")
    if max_test_batches is not None:
        print(f"Max test batches: {max_test_batches}")
    print()

    metadata = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "base_channels": args.base_channels,
        "image_size": image_size,
        "batch_size": args.batch_size,
        "device": str(device),
        "seed": args.seed,
        "smoke_test": bool(args.smoke_test),
        "max_test_batches": max_test_batches,
        "data_range": [0.0, 1.0],
    }

    run_evaluation(
        model=model,
        test_loader=test_loader,
        device=device,
        output_dir=output_dir,
        metadata=metadata,
        max_batches=max_test_batches,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
