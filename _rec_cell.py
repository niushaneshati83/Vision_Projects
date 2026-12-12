import os

import cv2
import numpy as np
import pandas as pd

mapset_path = "Mapset"
segments_path = "segmented_chars_64"


def normalize_binary_64(img):
    """White ink on black; tight bbox; centered in 64x64."""
    if img is None or img.size == 0:
        return np.zeros((64, 64), dtype=np.uint8)
    if img.shape != (64, 64):
        img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST)
    near_bin = np.mean((img < 10) | (img > 245)) > 0.97
    if near_bin:
        _, b = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    else:
        _, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.sum(b == 255) > np.sum(b == 0):
        b = 255 - b
    nz = cv2.findNonZero(b)
    if nz is None:
        return b
    x, y, w, h = cv2.boundingRect(nz)
    crop = b[y : y + h, x : x + w]
    mh = max(h, w)
    scale = 54.0 / float(mh)
    nw = max(2, int(w * scale))
    nh = max(2, int(h * scale))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((64, 64), dtype=np.uint8)
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = crop
    return out


def pearson_ncc(a, b):
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    af = af - af.mean()
    bf = bf - bf.mean()
    da = np.linalg.norm(af)
    db = np.linalg.norm(bf)
    if da < 1e-6 or db < 1e-6:
        return -1.0
    return float(np.clip(np.dot(af, bf) / (da * db), -1.0, 1.0))


def dice_coef(a, b):
    xa = (a > 127).astype(np.float64).ravel()
    xb = (b > 127).astype(np.float64).ravel()
    s = xa.sum() + xb.sum()
    if s < 1e-6:
        return 0.0
    return float(2.0 * np.sum(np.minimum(xa, xb)) / s)


def edge_band(bin64):
    b = ((bin64 > 127).astype(np.uint8)) * 255
    return cv2.Canny(b, 40, 120)


def best_match_score(seg, tmpl):
    """ترکیب ناحیه پر + لبه؛ ضخامت کمتر برای «بریدن» شباهت با w/m پهن‌ها."""
    best = -1.0
    es = edge_band(seg)
    for sa, tb in (
        (seg, tmpl),
        (255 - seg, tmpl),
        (seg, 255 - tmpl),
        (255 - seg, 255 - tmpl),
    ):
        pn = pearson_ncc(sa, tb)
        dc = dice_coef(sa, tb)
        et = edge_band(tb)
        ed = dice_coef(es, et)
        combo = (
            0.32 * ((pn + 1.0) / 2.0)
            + 0.48 * dc
            + 0.20 * ed
        )
        best = max(best, combo, dc, ed, (pn + 1.0) / 2.0)
    return best


mapset_images = []
for file in sorted(os.listdir(mapset_path)):
    if not file.lower().endswith(".png"):
        continue
    label = os.path.splitext(file)[0]
    if len(label) == 1 and label.isalpha():
        label = label.lower()
    tmpl_raw = cv2.imread(os.path.join(mapset_path, file), cv2.IMREAD_GRAYSCALE)
    if tmpl_raw is None:
        continue
    tmpl_bin = normalize_binary_64(
        cv2.resize(tmpl_raw, (64, 64), interpolation=cv2.INTER_NEAREST)
    )
    mapset_images.append((label, tmpl_bin))

if not mapset_images:
    print(
        "WARNING: Mapset has no readable PNG templates; copy a-z and 0-9 "
        "reference images from the homework materials into the Mapset folder."
    )

results = []
for seg_file in sorted(os.listdir(segments_path)):
    if not seg_file.lower().endswith(".png"):
        continue
    raw = cv2.imread(os.path.join(segments_path, seg_file), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        continue
    seg = normalize_binary_64(raw)
    best_lbl = "?"
    best_sc = -2.0
    for lbl, tmpl in mapset_images:
        sc = best_match_score(seg, tmpl)
        if sc > best_sc:
            best_sc, best_lbl = sc, lbl
    results.append(
        {
            "segment file": seg_file,
            "predicted label": best_lbl,
            "similarity metric": round(best_sc, 4),
        }
    )


results_df = pd.DataFrame(results)
results_df.to_csv("character_match_results.csv", index=False)
print(
    "Per-character CSV: character_match_results.csv,", len(results_df), "rows"
)
results_df.head(10)

