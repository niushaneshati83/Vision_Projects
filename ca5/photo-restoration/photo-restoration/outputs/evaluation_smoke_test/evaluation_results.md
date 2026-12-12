# Evaluation Results

## 1. Evaluation settings

- Checkpoint: `C:\Users\Asus\Desktop\vision_ca4\photo-restoration\outputs\checkpoints_base16\best_model.pt`
- Checkpoint epoch: 5
- Base channels: 16
- Image size: 256
- Batch size: 8
- Device: cpu
- Test samples evaluated: 16
- Total evaluation time (s): 2.3269781999997576

## 2. Main comparison table

| Method | PSNR Mean (dB) | SSIM Mean | MSE Mean | MAE Mean |
|---|---:|---:|---:|---:|
| Damaged Input | 16.2134 | 0.775408 | 0.03254049 | 0.14386376 |
| Restored Output | 20.3968 | 0.790725 | 0.01588790 | 0.08322891 |

## 3. Restored output statistics

| Metric | Mean | Std | Median | Min | Max |
|---|---:|---:|---:|---:|---:|
| PSNR | 20.3968 | 4.0527 | 20.8873 | 10.1833 | 26.4992 |
| SSIM | 0.790725 | 0.104671 | 0.802552 | 0.531840 | 0.919567 |
| MSE | 0.01588790 | 0.02273474 | 0.00776122 | 0.00223914 | 0.09586682 |
| MAE | 0.08322891 | 0.05479665 | 0.06891400 | 0.03192175 | 0.26033893 |

## 4. Baseline vs restored improvements

- PSNR improvement (restored − baseline): 4.1835 dB
- SSIM improvement (restored − baseline): 0.015317
- MSE reduction (baseline − restored): 0.01665259
- MAE reduction (baseline − restored): 0.06063485
- MSE reduction percent: 51.17%
- MAE reduction percent: 42.15%

## 5. Project threshold status

- PSNR ≥ 20 dB: **PASSED**
- SSIM ≥ 0.65: **PASSED**

## 6. Brief analysis

Higher PSNR/SSIM and lower MSE/MAE relative to the damaged baseline indicate quantitative improvement on the held-out test set. Threshold checks above refer only to the restored mean metrics. Qualitative visual inspection of sample outputs is deferred to Stage 5 and is required before drawing stronger conclusions about perceptual restoration quality.
