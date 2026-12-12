"""Data loading utilities for the OpenPhoto restore dataset."""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

import config


REQUIRED_COLUMNS = ("damaged_image", "pristine_image")


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across common libraries.

    Args:
        seed: Integer seed applied to random, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_validation_size(validation_size: float) -> None:
    """Raise ValueError if validation_size is not in (0, 1)."""
    if not 0.0 < validation_size < 1.0:
        raise ValueError(
            f"validation_size must be between 0 and 1 (exclusive), got {validation_size}."
        )


def _validate_columns(dataset: Dataset, split_name: str) -> None:
    """Ensure required image columns exist in the given split."""
    missing = [col for col in REQUIRED_COLUMNS if col not in dataset.column_names]
    if missing:
        raise KeyError(
            f"Split '{split_name}' is missing required columns: {missing}. "
            f"Available columns: {dataset.column_names}"
        )


def inspect_raw_dataset(dataset_dict: DatasetDict) -> None:
    """Print basic information about the raw Hugging Face dataset.

    Args:
        dataset_dict: Loaded DatasetDict containing at least train/test splits.
    """
    print("=" * 60)
    print("Dataset inspection (before processing)")
    print("=" * 60)
    print(f"Split names: {list(dataset_dict.keys())}")

    for split_name in ("train", "test"):
        if split_name in dataset_dict:
            print(f"Number of samples in '{split_name}': {len(dataset_dict[split_name])}")

    train_split = dataset_dict["train"]
    print(f"Column names: {train_split.column_names}")

    sample = train_split[0]
    damaged = sample["damaged_image"]
    pristine = sample["pristine_image"]

    print(
        f"Sample damaged_image type: {type(damaged).__name__}, "
        f"size: {getattr(damaged, 'size', None)}, mode: {getattr(damaged, 'mode', None)}"
    )
    print(
        f"Sample pristine_image type: {type(pristine).__name__}, "
        f"size: {getattr(pristine, 'size', None)}, mode: {getattr(pristine, 'mode', None)}"
    )
    print("=" * 60)


def load_and_split_dataset(
    dataset_name: str = config.DATASET_NAME,
    validation_size: float = config.VALIDATION_SIZE,
    seed: int = config.RANDOM_SEED,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Download (or load from cache) and split the dataset.

    The original test split is left unchanged. The original train split is
    divided into 90% train and 10% validation with a fixed seed.

    Args:
        dataset_name: Hugging Face dataset identifier.
        validation_size: Fraction of train used for validation (in (0, 1)).
        seed: Random seed for the train/validation split.

    Returns:
        A tuple of (train_dataset, validation_dataset, test_dataset).
    """
    _validate_validation_size(validation_size)

    # Uses Hugging Face default cache; does not force re-download.
    data: DatasetDict = load_dataset(dataset_name)
    inspect_raw_dataset(data)

    if "train" not in data or "test" not in data:
        raise KeyError(
            f"Dataset must contain 'train' and 'test' splits. Found: {list(data.keys())}"
        )

    _validate_columns(data["train"], "train")
    _validate_columns(data["test"], "test")

    split = data["train"].train_test_split(
        test_size=validation_size,
        seed=seed,
    )
    train_dataset: Dataset = split["train"]
    validation_dataset: Dataset = split["test"]
    test_dataset: Dataset = data["test"]

    print(f"After split -> train: {len(train_dataset)}")
    print(f"After split -> validation: {len(validation_dataset)}")
    print(f"After split -> test (unchanged): {len(test_dataset)}")

    return train_dataset, validation_dataset, test_dataset


class PhotoRestorationDataset(TorchDataset):
    """PyTorch Dataset that pairs damaged images with pristine targets.

    Geometric transforms are applied identically to both images in each pair.
    No independent random transforms are applied per image.
    """

    def __init__(
        self,
        hf_dataset: Dataset,
        image_size: int = config.IMAGE_SIZE,
    ) -> None:
        """Initialize the dataset wrapper.

        Args:
            hf_dataset: Hugging Face Dataset split.
            image_size: Output spatial size for both images (square resize).
        """
        _validate_columns(hf_dataset, "provided")
        self.hf_dataset = hf_dataset
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def _to_rgb(self, image: Any, index: int, column_name: str) -> Image.Image:
        """Convert an image-like object to a PIL RGB image."""
        try:
            if isinstance(image, Image.Image):
                pil_image = image
            else:
                pil_image = Image.fromarray(np.asarray(image))
            return pil_image.convert("RGB")
        except Exception as exc:  # noqa: BLE001 - surface clear sample-level error
            raise ValueError(
                f"Failed to convert '{column_name}' to RGB for sample index {index}."
            ) from exc

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Resize with BICUBIC and convert to a float tensor in [0, 1]."""
        resized = TF.resize(
            image,
            size=[self.image_size, self.image_size],
            interpolation=InterpolationMode.BICUBIC,
        )
        # ToTensor scales uint8 pixels from [0, 255] to [0.0, 1.0].
        return TF.to_tensor(resized)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        """Return a preprocessed damaged/target image pair.

        Args:
            index: Sample index within the wrapped Hugging Face dataset.

        Returns:
            Dictionary with keys ``damaged`` and ``target``.
        """
        sample = self.hf_dataset[index]

        damaged_image = self._to_rgb(
            sample["damaged_image"], index=index, column_name="damaged_image"
        )
        pristine_image = self._to_rgb(
            sample["pristine_image"], index=index, column_name="pristine_image"
        )

        # Identical deterministic resize/to_tensor pipeline for both images.
        damaged_tensor = self._preprocess(damaged_image)
        target_tensor = self._preprocess(pristine_image)

        return {
            "damaged": damaged_tensor,
            "target": target_tensor,
        }


def create_dataloaders(
    image_size: int = config.IMAGE_SIZE,
    batch_size: int = config.BATCH_SIZE,
    validation_size: float = config.VALIDATION_SIZE,
    seed: int = config.RANDOM_SEED,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test DataLoaders.

    Args:
        image_size: Square resize size applied to every image.
        batch_size: Batch size for all loaders.
        validation_size: Fraction of the original train split for validation.
        seed: Seed for splitting and reproducibility.
        num_workers: Number of DataLoader worker processes.
        pin_memory: Whether to pin memory. Defaults to True when CUDA is available.

    Returns:
        Tuple of (train_loader, validation_loader, test_loader).
    """
    _validate_validation_size(validation_size)
    set_seed(seed)

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_hf, validation_hf, test_hf = load_and_split_dataset(
        dataset_name=config.DATASET_NAME,
        validation_size=validation_size,
        seed=seed,
    )

    train_dataset = PhotoRestorationDataset(train_hf, image_size=image_size)
    validation_dataset = PhotoRestorationDataset(validation_hf, image_size=image_size)
    test_dataset = PhotoRestorationDataset(test_hf, image_size=image_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, validation_loader, test_loader
