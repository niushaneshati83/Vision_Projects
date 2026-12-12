# Evaluation Results

## 1. Evaluation settings

- Checkpoint: `C:\Users\Asus\Desktop\vision_ca4\photo-restoration\outputs\checkpoints_base16\best_model.pt`
- Checkpoint epoch: 5
- Base channels: 16
- Image size: 256
- Batch size: 8
- Device: cpu
- Test samples evaluated: 500
- Total evaluation time (s): 63.289996299999984

## 2. Main comparison table

| Method | PSNR Mean (dB) | SSIM Mean | MSE Mean | MAE Mean |
|---|---:|---:|---:|---:|
| Damaged Input | 19.2054 | 0.811051 | 0.02241743 | 0.10860493 |
| Restored Output | 21.0548 | 0.808179 | 0.01075105 | 0.07112218 |

## 3. Restored output statistics

| Metric | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| PSNR | 21.0548 | 3.1617 | 21.3685 | 7.0639 | 28.3505 |
| SSIM | 0.808179 | 0.094809 | 0.831799 | 0.310591 | 0.949262 |
| MSE | 0.01075105 | 0.01309006 | 0.00727457 | 0.00146202 | 0.19661047 |
| MAE | 0.07112218 | 0.03432568 | 0.06239799 | 0.02528384 | 0.37598178 |

## 4. Baseline vs restored improvements

- PSNR improvement (restored − baseline): 1.8495 dB
- SSIM improvement (restored − baseline): -0.002873
- MSE reduction (baseline − restored): 0.01166638
- MAE reduction (baseline − restored): 0.03748275
- MSE reduction percent: 52.04%
- MAE reduction percent: 34.51%

## 5. Project threshold status

- PSNR ≥ 20 dB: **PASSED**
- SSIM ≥ 0.65: **PASSED**

## 6. Brief analysis

Higher PSNR/SSIM and lower MSE/MAE relative to the damaged baseline indicate quantitative improvement on the held-out test set. Threshold checks above refer only to the restored mean metrics. Qualitative visual inspection of sample outputs is deferred to Stage 5 and is required before drawing stronger conclusions about perceptual restoration quality.
