# Photo Restoration


## Stage 1: Data Preparation

This project prepares the Hugging Face dataset
[`joshuachin/openphoto-restore-dataset`](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset)
for a photo restoration model. Stage 1 covers data loading, splitting,
preprocessing, inspection, and tests.

### Project structure

```text
photo-restoration/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── model.py
│   ├── trainer.py
│   ├── metrics.py
│   ├── evaluator.py
│   └── visualizer.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_model.py
│   ├── test_trainer.py
│   ├── test_training_history.py
│   ├── test_metrics.py
│   ├── test_evaluator.py
│   └── test_visualizer.py
├── docs/
│   ├── model_architecture.md
│   ├── training_setup.md
│   ├── evaluation_results.md
│   └── qualitative_results.md
├── outputs/
│   ├── checkpoints/
│   ├── checkpoints_base16/
│   ├── plots/
│   ├── logs/
│   ├── evaluation/
│   └── qualitative/
├── config.py
├── inspect_dataset.py
├── inspect_model.py
├── train.py
├── evaluate.py
├── visualize_results.py
├── plot_training_history.py
├── requirements.txt
└── README.md
```

### Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

### Run Stage 1 inspection

From the `photo-restoration` directory:

```bash
python inspect_dataset.py
```

This script:

1. Downloads/loads the dataset from the Hugging Face cache
2. Splits the original train set into 90% train / 10% validation (`seed=42`)
3. Leaves the original test split unchanged
4. Builds PyTorch DataLoaders
5. Prints shapes and pixel value ranges
6. Saves four damaged/pristine pairs to `outputs/data_samples.png`

## Stage 2: Model Implementation

For image restoration, a **U-Net** architecture is implemented in `src/model.py`
as `UNetRestoration`.

Why U-Net:

- The task is supervised Image-to-Image with paired damaged/pristine photos
- Output must match the input spatial size (`[B, 3, H, W]`)
- Skip connections help preserve edges, textures, and fine spatial detail
- Training is typically more stable and simpler than GAN-based approaches
- Suitable for `256×256` images on moderate hardware

Model I/O:

- Input: damaged RGB image `[B, 3, 256, 256]` in `[0, 1]`
- Output: restored RGB image `[B, 3, 256, 256]` in `[0, 1]` (Sigmoid)

Architecture summary:

- Encoder: `3 → 32 → 64 → 128 → 256`
- Bottleneck: `256 → 512`
- Decoder: `512 → 256 → 128 → 64 → 32` with bilinear upsampling + skip concat
- Output: `1×1` convolution to 3 channels + Sigmoid

A written architecture report is available in
[`docs/model_architecture.md`](docs/model_architecture.md).

### Run Stage 2 inspection

```bash
python inspect_model.py
```

## Stage 3: Training

Stage 3 trains `UNetRestoration` with supervised L1 loss on paired damaged/pristine
images. Training uses only the train and validation splits; the test set is not used.

Default settings:

- Loss: `torch.nn.L1Loss`
- Optimizer: Adam (`lr=1e-4`, `betas=(0.9, 0.999)`)
- Batch size: 8
- Epochs: 20
- Image size: `256×256`
- AMP enabled automatically on CUDA

Training helpers live in `src/trainer.py`. The CLI entry point is `train.py`.
A written training report is available in
[`docs/training_setup.md`](docs/training_setup.md).

### Quick smoke test

Verify the full training pipeline quickly (1 epoch, 2 train/val batches):

```bash
python train.py --smoke-test
```

Smoke-test outputs are written under `outputs/smoke_test/`.

### Full training

```bash
python train.py --epochs 20 --batch-size 8
```

On CPU this can take a very long time. Prefer CUDA when available.

### Resume training

```bash
python train.py --resume outputs/checkpoints/last_checkpoint.pt
```

### Training outputs

| File | Description |
|---|---|
| `outputs/checkpoints/best_model.pt` | Best validation-loss checkpoint |
| `outputs/checkpoints/last_checkpoint.pt` | Latest epoch checkpoint |
| `outputs/logs/training_history.json` | Per-epoch metrics history |
| `outputs/plots/loss_curve.png` | Train / validation L1 loss curves |

### Run all tests

```bash
python -m pytest tests -v
```

Trainer and metric unit tests use synthetic tensors and do **not** download the Hugging Face dataset. Full Stage 1–5 coverage is described under Stage 5.

## Stage 4: Quantitative Evaluation

Stage 4 evaluates the trained `best_model.pt` checkpoint on the held-out **test** split only (500 images). Metrics are computed per image for both:

- **Baseline:** damaged input vs pristine target
- **Restored:** model output vs pristine target

Reported metrics: **PSNR**, **SSIM**, **MSE**, and **MAE**.

Project minimum thresholds (restored test-set means):

- PSNR ≥ 20 dB
- SSIM ≥ 0.65

Implementation lives in `src/metrics.py` and `src/evaluator.py`. The CLI entry point is `evaluate.py`. A written report template is available in [`docs/evaluation_results.md`](docs/evaluation_results.md).

### Quick smoke test

```bash
python evaluate.py --smoke-test
```

Smoke-test outputs are written under `outputs/evaluation_smoke_test/` and do **not** overwrite the full evaluation directory.

### Full test-set evaluation

```bash
python evaluate.py --checkpoint outputs/checkpoints_base16/best_model.pt --batch-size 8 --num-workers 2 --base-channels 16
```

### Evaluation outputs

| File | Description |
|---|---|
| `outputs/evaluation/per_image_metrics.csv` | Per-image baseline/restored metrics (500 rows) |
| `outputs/evaluation/metrics_summary.csv` | Mean/std/median/min/max by method and metric |
| `outputs/evaluation/metrics_summary.json` | Full summary with improvements and threshold status |
| `outputs/evaluation/evaluation_results.md` | Markdown report with comparison tables |

Stage 4 does **not** retrain the model, modify checkpoints, or generate visual sample grids (Stage 5).

## Stage 5: Qualitative Visualization

Stage 5 displays at least five held-out **test** samples as side-by-side triplets:

1. Damaged Input
2. Ground Truth
3. Restored Output

Selection defaults to `mixed` (seed `42`) using `outputs/evaluation/per_image_metrics.csv` so both strong and difficult cases are shown. Implementation lives in `src/visualizer.py`. The CLI entry point is `visualize_results.py`. A written report template is available in [`docs/qualitative_results.md`](docs/qualitative_results.md).

### Quick smoke test

```bash
python visualize_results.py --smoke-test
```

Smoke-test outputs are written under `outputs/qualitative_smoke_test/` and do **not** overwrite the main qualitative directory.

### Main qualitative run (5 samples)

```bash
python visualize_results.py --checkpoint outputs/checkpoints_base16/best_model.pt --base-channels 16 --num-samples 5 --selection mixed --num-workers 2
```

### Explicit test indices

```bash
python visualize_results.py --indices 0 25 100 250 499
```

### Qualitative outputs

| File | Description |
|---|---|
| `outputs/qualitative/restoration_grid.png` | 5×3 comparison grid |
| `outputs/qualitative/sample_001.png` … `sample_005.png` | Per-sample 1×3 figures |
| `outputs/qualitative/selected_samples.csv` | Selected indices, reasons, and metrics |
| `outputs/qualitative/qualitative_summary.json` | Run metadata and per-sample metrics |

Stage 5 does **not** retrain the model, modify checkpoints, or apply post-processing filters to model outputs.

### Run all tests

```bash
python -m pytest tests -v
```

This runs Stage 1–5 unit tests. Trainer/evaluator/visualizer tests use synthetic tensors and do **not** download the Hugging Face dataset.

## Configuration

Key settings live in `config.py`:

| Setting | Value |
|---|---|
| `DATASET_NAME` | `joshuachin/openphoto-restore-dataset` |
| `IMAGE_SIZE` | `256` |
| `BATCH_SIZE` / `TRAIN_BATCH_SIZE` | `8` |
| `VALIDATION_SIZE` | `0.1` |
| `RANDOM_SEED` | `42` |
| `NUM_WORKERS` | `0` |
| `MODEL_IN_CHANNELS` | `3` |
| `MODEL_OUT_CHANNELS` | `3` |
| `MODEL_BASE_CHANNELS` | `32` |
| `LEARNING_RATE` | `1e-4` |
| `NUM_EPOCHS` | `20` |
| `GRADIENT_CLIP_NORM` | `1.0` |

## Notes

- Images are converted to RGB, resized to `256×256` with BICUBIC interpolation,
  and scaled to `[0, 1]`.
- Geometric transforms are applied identically to each damaged/pristine pair.
- If a CUDA GPU is available, DataLoaders use `pin_memory=True` and training uses AMP.
- The Hugging Face datasets library uses its default cache; re-running the
  scripts does not force a fresh download.
- Stage 3 does **not** compute PSNR/SSIM or evaluate the held-out test set.
- Stage 4 evaluates the held-out test set quantitatively; visual sample inspection is Stage 5.
- Stage 5 shows damaged / ground-truth / restored triplets without modifying model outputs.
