"""Project configuration for photo restoration data, model, and training."""

from __future__ import annotations

from typing import Tuple

DATASET_NAME: str = "joshuachin/openphoto-restore-dataset"
IMAGE_SIZE: int = 256
BATCH_SIZE: int = 8
VALIDATION_SIZE: float = 0.1
RANDOM_SEED: int = 42
NUM_WORKERS: int = 0

# Stage 2: U-Net model
MODEL_IN_CHANNELS: int = 3
MODEL_OUT_CHANNELS: int = 3
MODEL_BASE_CHANNELS: int = 32

# Stage 3: Training
LEARNING_RATE: float = 1e-4
NUM_EPOCHS: int = 20
TRAIN_BATCH_SIZE: int = BATCH_SIZE  # reuse existing batch size
WEIGHT_DECAY: float = 0.0
ADAM_BETAS: Tuple[float, float] = (0.9, 0.999)
GRADIENT_CLIP_NORM: float = 1.0
CHECKPOINT_DIR: str = "outputs/checkpoints"
PLOT_DIR: str = "outputs/plots"
LOG_DIR: str = "outputs/logs"
BEST_CHECKPOINT_NAME: str = "best_model.pt"
LAST_CHECKPOINT_NAME: str = "last_checkpoint.pt"
TRAINING_HISTORY_NAME: str = "training_history.json"
LOSS_PLOT_NAME: str = "loss_curve.png"

# Stage 4: Evaluation
EVALUATION_DIR: str = "outputs/evaluation"
EVALUATION_SMOKE_DIR: str = "outputs/evaluation_smoke_test"
PSNR_THRESHOLD_DB: float = 20.0
SSIM_THRESHOLD: float = 0.65

# Stage 5: Qualitative visualization
QUALITATIVE_DIR: str = "outputs/qualitative"
QUALITATIVE_SMOKE_DIR: str = "outputs/qualitative_smoke_test"
