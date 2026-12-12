# -*- coding: utf-8 -*-
"""Replace post-Otsu notebook cells with minimal OCR pipeline."""
import json
from pathlib import Path

NB = Path(__file__).resolve().parent / "CA2_810101583.ipynb"
nb = json.loads(NB.read_text(encoding="utf-8"))


def set_cell(idx: int, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    nb["cells"][idx]["source"] = [text]


# --- Cell 0: output dirs + Mapset uses normalize_char (alias prepare still works) ---
c0 = "".join(nb["cells"][0]["source"])
c0 = c0.replace(
    "        \"segmentation_viz\",\n",
    "        \"ocr_pipeline_debug\",\n        \"recognition_debug\",\n",
)
c0 = c0.replace(
    "        out64 = prepare_char_64(cleaned)\n",
    "        # Same pipeline as CAPTCHA segments: normalize_char (no stretch)\n        out64 = normalize_char(cleaned, size=64)\n",
)
set_cell(0, c0)

CELL18 = r'''"""Stage: segmentation (after Otsu folder exists).

Splits each Otsu image into exactly 4 character crops (equal width on text ROI),
then tight foreground crop per column. Saves:
- segmented_chars/*.png — raw crops before normalize_char
- segmented_chars_64/*.png — after normalize_char
"""
import os
import shutil

import cv2
from pathlib import Path

_UTILS = Path.cwd() / "hw2_cv_utils.py"
exec(compile(_UTILS.read_text(encoding="utf-8"), str(_UTILS), "exec"))

SEG_RAW = "segmented_chars"
SEG_NORM = "segmented_chars_64"
DBG = "ocr_pipeline_debug"

for folder in (SEG_RAW, SEG_NORM, DBG):
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)

files = sorted(f for f in os.listdir("otsu_threshold_captchas") if f.endswith(".png"))
n_total = 0
for fname in files:
    p = os.path.join("otsu_threshold_captchas", fname)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    base = fname.replace(".png", "")
    out = segment_captcha_four_chars(img, pad_x=2, pad_y=2)

    dbg_bgr = draw_segmentation_debug_bgr(out["binary"], out["cuts_x"], out["text_bbox"])
    cv2.imwrite(os.path.join(DBG, f"{base}_binary_cuts.png"), dbg_bgr)

    for i, crop in enumerate(out["crops_raw"]):
        cv2.imwrite(os.path.join(SEG_RAW, f"{base}_{i}.png"), crop)
        norm = normalize_char(crop, size=64)
        cv2.imwrite(os.path.join(SEG_NORM, f"{base}_{i}.png"), norm)
        n_total += 1

print("Segmentation:", len(files), "captchas,", n_total, "character PNGs.")
print("Debug overlays:", DBG)
'''

CELL19 = r'''"""Stage: Mapset + recognition (TM_CCOEFF_NORMED only) + CSV + accuracy.

- Loads templates through normalize_char (same as segments).
- Writes ocr_pipeline_debug/mapset_normalized_grid.png
- recognition_results.csv, captcha_predictions.csv
NO sklearn / ML."""
import os
import re
import warnings
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

_UTILS = Path.cwd() / "hw2_cv_utils.py"
exec(compile(_UTILS.read_text(encoding="utf-8"), str(_UTILS), "exec"))

SEG_NORM_DIR = Path("segmented_chars_64")
MAPSET_DIR = "Mapset"
DBG_DIR = Path("ocr_pipeline_debug")
DBG_DIR.mkdir(exist_ok=True)

# ----- Mapset -----
valid_entries, st, warns = validate_mapset(MAPSET_DIR)
for w in warns:
    print("Mapset:", w)
if st != "ok":
    raise RuntimeError("Need 36 templates a-z, 0-9.")

templates_f32 = {}
for ch, fp in valid_entries:
    g = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(fp)
    templates_f32[ch] = normalize_char(g, size=64).astype(np.float32)

order = sorted(templates_f32.keys(), key=lambda x: ("9" < x < "a", x))
cols = order
fig_g, axes = plt.subplots(6, 6, figsize=(12, 12))
axes = axes.ravel()
for i, ch in enumerate(cols):
    axes[i].imshow(templates_f32[ch].astype(np.uint8), cmap="gray", vmin=0, vmax=255)
    axes[i].set_title(ch, fontsize=8)
    axes[i].axis("off")
fig_g.suptitle("Mapset after normalize_char(64)")
fig_g.savefig(DBG_DIR / "mapset_normalized_grid.png", dpi=150, bbox_inches="tight")
plt.close(fig_g)
print("Wrote:", DBG_DIR / "mapset_normalized_grid.png")

# ----- Per-segment recognition -----
_seg_re = re.compile(r"^(\d{2})_([a-z0-9]{4})_(\d+)\.png$", re.I)

rows = []
if not SEG_NORM_DIR.is_dir():
    raise FileNotFoundError("Run segmentation cell first.")

for fn in sorted(f for f in os.listdir(SEG_NORM_DIR) if f.endswith(".png")):
    fp = SEG_NORM_DIR / fn
    g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
    if g is None:
        continue
    m = _seg_re.match(fn)
    if not m:
        continue
    word = m.group(2).lower()
    ix = int(m.group(3))
    if ix < 0 or ix >= 4:
        continue
    ytrue = word[ix]

    lab, score = match_best_ncc(g, templates_f32, size=64)
    rows.append(
        {
            "segment file": fn,
            "true label": ytrue,
            "predicted label": lab,
            "ncc score": round(score, 5),
            "correct": lab == ytrue,
        }
    )

if len(rows) < 4:
    raise RuntimeError("No segments found for recognition.")

results_df = pd.DataFrame(rows)
char_acc = float(results_df["correct"].mean())

# ----- Captcha-level (group 4 segments by captcha stem) -----
by = {}
for r in rows:
    base = r["segment file"].replace(".png", "")
    idx = int(base.rsplit("_", 1)[1])
    stem = base.rsplit("_", 1)[0]
    by.setdefault(stem, []).append((idx, r["predicted label"]))

cap_rows = []
for stem in sorted(by.keys()):
    parts = sorted(by[stem], key=lambda t: t[0])
    pred_w = "".join(p[1] for p in parts)
    truth_w = stem.split("_", 1)[1].lower()  # from filename 00_abcd_*.png
    cap_rows.append(
        {
            "captcha stem": stem,
            "true label": truth_w,
            "predicted label": pred_w,
            "correct": truth_w == pred_w and len(pred_w) == 4 and len(parts) == 4,
        }
    )
cap_df = pd.DataFrame(cap_rows)
cap_acc = float(cap_df["correct"].mean()) if len(cap_df) else 0.0

results_df.to_csv("recognition_results.csv", index=False)
cap_df.to_csv("captcha_predictions.csv", index=False)

print("\n=== OCR (NCC only) ===")
print(f"Per-character accuracy: {100 * char_acc:.1f}%  (n={len(results_df)})")
print(f"Captcha-level accuracy: {100 * cap_acc:.1f}%  (n={len(cap_df)})")
print("Saved recognition_results.csv, captcha_predictions.csv")

results_df.head(8)
'''

CELL20 = r'''"""Debug visualization: 10 random captchas — full OCR trace.

Shows: original | binarized Otsu | segmentation overlay | each char:
raw crop -> normalize_char -> winning template -> label + NCC score.
Output: recognition_debug/trace_<stem>.png
"""
import os
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

_UTILS = Path.cwd() / "hw2_cv_utils.py"
exec(compile(_UTILS.read_text(encoding="utf-8"), str(_UTILS), "exec"))

OUT = Path("recognition_debug")
OUT.mkdir(parents=True, exist_ok=True)
CAPDIR = Path("captchas")
OTSDIR = Path("otsu_threshold_captchas")

_mp_dbg, _st_dbg, _ = validate_mapset("Mapset")
if _st_dbg != "ok":
    raise RuntimeError("Mapset invalid (need 36 templates a-z, 0-9).")
_templates = {
    ch: normalize_char(cv2.imread(fp, cv2.IMREAD_GRAYSCALE), size=64).astype(np.float32)
    for ch, fp in _mp_dbg
}

caps = sorted(f for f in os.listdir(CAPDIR) if f.endswith(".png"))
random.seed(0)
chosen = random.sample(caps, min(10, len(caps)))

for fn in chosen:
    stem = Path(fn).stem
    cg = cv2.imread(str(CAPDIR / fn), cv2.IMREAD_GRAYSCALE)
    og = cv2.imread(str(OTSDIR / fn), cv2.IMREAD_GRAYSCALE)
    if cg is None or og is None:
        continue

    word = stem.split("_", 1)[1].lower() if "_" in stem else "????"

    seg = segment_captcha_four_chars(og, pad_x=2, pad_y=2)
    ov = draw_segmentation_debug_bgr(seg["binary"], seg["cuts_x"], seg["text_bbox"])

    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(6, 4, figure=fig, height_ratios=[1.2, 1.2, 1, 1, 1, 1])

    ax0 = fig.add_subplot(gs[0, :2])
    ax0.imshow(cg, cmap="gray")
    ax0.set_title("Original captcha (grayscale)")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 2:])
    ax1.imshow(seg["binary"], cmap="gray", vmin=0, vmax=255)
    ax1.set_title("Binary (white=ink) after polarity fix")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[1, :])
    ax2.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
    ax2.set_title("Text bbox + 4 vertical cuts")
    ax2.axis("off")

    for i in range(4):
        r = 2 + i
        raw = seg["crops_raw"][i]
        norm64 = normalize_char(raw, size=64)
        pl, sc = match_best_ncc(raw, _templates, size=64)
        tmpl = _templates.get(pl)

        axa = fig.add_subplot(gs[r, 0])
        axa.imshow(raw, cmap="gray", vmin=0, vmax=255)
        axa.set_title(f"c{i} BEFORE normalize")
        axa.axis("off")

        axb = fig.add_subplot(gs[r, 1])
        axb.imshow(norm64, cmap="gray", vmin=0, vmax=255)
        axb.set_title("AFTER normalize_char")
        axb.axis("off")

        axc = fig.add_subplot(gs[r, 2])
        if tmpl is not None:
            axc.imshow(np.clip(tmpl, 0, 255).astype(np.uint8), cmap="gray")
        axc.set_title(f"best template [{pl}]")
        axc.axis("off")

        tru = word[i] if i < len(word) else "?"
        axt = fig.add_subplot(gs[r, 3])
        axt.axis("off")
        axt.text(
            0,
            0.5,
            f"true: {tru}\npred: {pl}\nncc: {sc:.4f}",
            fontsize=13,
            family="monospace",
            va="center",
            transform=axt.transAxes,
        )

    fig.suptitle(f"TRACE {stem}  truth={word}", fontsize=14)
    outp = OUT / f"trace_{stem}.png"
    fig.savefig(outp, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", outp)

print("Open recognition_debug/trace_*.png to see where glyphs break.")
'''

STUB = '''# OCR pipeline continues in cells above (segmentation → recognition → debug).\npass\n'''

set_cell(18, CELL18)
set_cell(19, CELL19)
set_cell(20, CELL20)
for idx in range(21, 26):
    if idx < len(nb["cells"]):
        set_cell(idx, STUB)

NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook rebuilt: cells 18–20 OCR pipeline, 21+ stubs. Cell 0 updated.")
