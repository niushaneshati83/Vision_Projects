import os
import re
import string
from pathlib import Path
from collections import OrderedDict

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

"""Debug & visual trace: where shapes collapse / invert wrong (no ML).

Writes recognition_debug/mapset_after_prepare_64_grid.png
and recognition_debug/<stem>_pipeline_trace.png (up to 10 captchas).

Run AFTER: captchas, Otsu, segmentation, Mapset."""
rng = np.random.default_rng(seed=42)
OUT = Path("recognition_debug")
OUT.mkdir(exist_ok=True)

_HW2 = Path.cwd() / "hw2_cv_utils.py"
exec(compile(_HW2.read_text(encoding="utf-8"), str(_HW2), "exec"))

_SEG_PAT = re.compile(r"^(?P<stem>\d{2}_[a-z0-9]{4})_(?P<idx>\d+)\.png$", re.IGNORECASE)

entries, ms, warns = validate_mapset("Mapset")
for w in warns:
    print("Mapset:", w)
if ms != "ok":
    raise RuntimeError("Mapset incomplete.")

prep_u8 = {}
for ch, fp in entries:
    gi = cv2.imread(fp, cv2.IMREAD_GRAYSCALE)
    if gi is None:
        continue
    prep_u8[ch] = prepare_char_64(gi)

templates_f = {
    ch: prepare_char_64(cv2.imread(fp, cv2.IMREAD_GRAYSCALE)).astype(np.float32)
    for ch, fp in entries
}


def predict_ncc(patch: np.ndarray, tpl: dict) -> tuple[str, float]:
    q = prepare_char_64(patch).astype(np.float32)
    best_ch, best_s = None, -2.0
    for ch, ref_v in tpl.items():
        sc = float(cv2.matchTemplate(q, ref_v, cv2.TM_CCOEFF_NORMED)[0, 0])
        if sc > best_s:
            best_s, best_ch = sc, ch
    return best_ch, best_s


order = list(string.ascii_lowercase + string.digits)
fig_m, axm = plt.subplots(6, 6, figsize=(14, 14))
for i, ch in enumerate(order):
    r, c = divmod(i, 6)
    ax = axm[r, c]
    ax.imshow(prep_u8[ch], cmap="gray", vmin=0, vmax=255)
    ax.set_title(ch, fontsize=9)
    ax.axis("off")
fig_m.suptitle("Mapset after prepare_char_64 (64x64)", fontsize=12)
fp_grid = OUT / "mapset_after_prepare_64_grid.png"
fig_m.savefig(fp_grid, dpi=160, bbox_inches="tight")
plt.close(fig_m)
print("Wrote:", fp_grid)

seg_dir = Path("segmented_chars")
capt_dir = Path("captchas")
otsu_dir = Path("otsu_threshold_captchas")
if not seg_dir.is_dir():
    raise FileNotFoundError("segmented_chars/ missing — run segmentation first.")

stems = OrderedDict()
for fname in sorted(seg_dir.glob("*.png")):
    mm = _SEG_PAT.match(fname.name)
    if mm:
        stems[mm.group("stem")] = True
stem_list = list(stems.keys())
if not stem_list:
    raise RuntimeError("No segment PNG names matched pattern.")

pick = rng.choice(np.array(stem_list, dtype=object), size=min(10, len(stem_list)), replace=False).tolist()
first_verbose_stem = pick[0] if pick else None

for stem in pick:
    cap_fp = capt_dir / f"{stem}.png"
    oz_fp = otsu_dir / f"{stem}.png"
    orig_g = cv2.imread(str(cap_fp), cv2.IMREAD_GRAYSCALE)
    oz_g = cv2.imread(str(oz_fp), cv2.IMREAD_GRAYSCALE)
    if orig_g is None or oz_g is None:
        print("SKIP (missing captcha/Otsu file):", stem)
        continue

    word = stem.split("_", 1)[1].lower()
    fig = plt.figure(figsize=(16, 11))
    gs = GridSpec(5, 5, figure=fig, height_ratios=[1.0, 1.0, 1, 1, 1], hspace=0.5, wspace=0.35)

    axo = fig.add_subplot(gs[0, :2])
    axo.imshow(orig_g, cmap="gray")
    axo.set_title("Original captcha (grayscale)")
    axo.axis("off")

    axt = fig.add_subplot(gs[0, 2:])
    oz_vis = ensure_white_ink_black_bg(oz_g)
    axt.imshow(oz_vis, cmap="gray", vmin=0, vmax=255)
    axt.set_title("ensure_white_ink_black_bg(Otsu file)")
    axt.axis("off")

    for ci in range(4):
        rrow = 1 + ci
        raw_fp = seg_dir / f"{stem}_{ci}.png"
        raw_b = cv2.imread(str(raw_fp), cv2.IMREAD_GRAYSCALE)
        if raw_b is None:
            continue
        ytrue = word[ci] if ci < len(word) else "?"

        noisy = stem == first_verbose_stem and ci == 0
        prep64 = prepare_char_64(raw_b, verbose=noisy, tag=f" [{stem}#{ci}]")

        pred, sc = predict_ncc(raw_b, templates_f)
        tmpl = prep_u8.get(pred)

        axr = fig.add_subplot(gs[rrow, 0])
        axr.imshow(raw_b, cmap="gray", vmin=0, vmax=255)
        axr.set_title("seg BEFORE prepare")
        axr.axis("off")

        axp = fig.add_subplot(gs[rrow, 1])
        axp.imshow(prep64, cmap="gray", vmin=0, vmax=255)
        axp.set_title("AFTER prepare_char_64")
        axp.axis("off")

        axtmpl = fig.add_subplot(gs[rrow, 2])
        if tmpl is not None:
            axtmpl.imshow(tmpl, cmap="gray", vmin=0, vmax=255)
            axtmpl.set_title(f"best Mapset [{pred}]")
        else:
            axtmpl.set_title("no tmpl")
        axtmpl.axis("off")

        ax_txt = fig.add_subplot(gs[rrow, 3:])
        ax_txt.axis("off")
        ax_txt.text(
            0.02,
            0.5,
            (
                f"true label:       {ytrue}\n"
                f"predicted label: {pred}\n"
                f"NCC(best):       {sc:.4f}\n"
                f"RAW shape {raw_b.shape}, fg(px>127)={(raw_b > 127).sum()}"
            ),
            va="center",
            fontsize=11,
            family="monospace",
        )

    fig.suptitle(f"Trace: {stem}  ({word})", fontsize=13)
    outp = OUT / f"{stem}_pipeline_trace.png"
    fig.savefig(outp, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Wrote:", outp)

print("\nInspect PNGs under recognition_debug/ — collapse = thin fg count after resize.")
pass
