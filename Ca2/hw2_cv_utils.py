"""
Minimal CAPTCHA OCR helpers (post Otsu): segmentation, normalize_char, Mapset, NCC match.

Pipeline convention:
- Binary images use foreground (ink) = 255, background = 0.
- Otsu output from the notebook is already white-on-black after polarity fix here.
"""

from __future__ import annotations

import os
import string
from typing import Dict, List, Literal, Sequence, Tuple

import cv2
import numpy as np

# Default canvas for normalized glyphs
CHAR_SIZE = 64
# Total margin budget (like previous INNER_RESERVE): fit glyph in (size - margin)
INNER_MARGIN = 16

ALLOWED_MAPSET = {f"{c}.png" for c in string.ascii_lowercase} | {
    f"{i}.png" for i in "0123456789"
}


def to_binary_white_fg(gray: np.ndarray) -> np.ndarray:
    """
    Convert to single-channel binary: ink = 255, background = 0.

    - Near-binary inputs: hard split at 127 (no second Otsu — avoids glyph damage).
    - Otherwise: Otsu once, then harden to {0,255}.

    Polarity: if white pixels are the majority, assume background is white → invert
    so that ink becomes the minority in white (255).
    """
    if gray is None or gray.size == 0:
        return np.zeros((CHAR_SIZE, CHAR_SIZE), dtype=np.uint8)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.uint8)
    near_bin = float(np.mean((g < 10) | (g > 245))) > 0.92
    if near_bin:
        b = np.where(g > 127, np.uint8(255), np.uint8(0)).astype(np.uint8)
    else:
        _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        b = np.where(b > 127, np.uint8(255), np.uint8(0)).astype(np.uint8)

    nw = int(np.count_nonzero(b == 255))
    nb = int(np.count_nonzero(b == 0))
    if nw > nb:
        b = (255 - b).astype(np.uint8)
    return b


def normalize_char(
    img: np.ndarray, size: int = CHAR_SIZE, margin: int = INNER_MARGIN
) -> np.ndarray:
    """
    Normalize one character to size×size.

    - Binary (255 ink / 0 bg) after internal to_binary_white_fg.
    - Tight bbox on ink, preserve aspect ratio.
    - Resize with cv2.INTER_NEAREST only (no direct stretch to full canvas).
    - Center-paste on black canvas.
    """
    b = to_binary_white_fg(img)
    coords = cv2.findNonZero(b)
    if coords is None:
        return np.zeros((size, size), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    char = b[y : y + h, x : x + w]

    inner = size - int(margin)
    if inner <= 1:
        inner = size - 1
    scale = float(inner) / float(max(w, h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    char_r = cv2.resize(char, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    out = np.zeros((size, size), dtype=np.uint8)
    x0 = (size - new_w) // 2
    y0 = (size - new_h) // 2
    out[y0 : y0 + new_h, x0 : x0 + new_w] = char_r
    return out


def _tight_fg_crop_in_band(
    roi_bin: np.ndarray, x0: int, x1: int, pad: int = 1
) -> np.ndarray:
    """One horizontal strip [x0:x1] of ROI, then tight bbox on ink."""
    slab = roi_bin[:, x0:x1]
    ink = slab > 127
    ys, xs = np.where(ink)
    if ys.size == 0:
        return slab
    yy0 = max(0, int(ys.min()) - pad)
    yy1 = min(slab.shape[0], int(ys.max()) + 1 + pad)
    xx0 = max(0, int(xs.min()) - pad)
    xx1 = min(slab.shape[1], int(xs.max()) + 1 + pad)
    return slab[yy0:yy1, xx0:xx1]


def segment_captcha_four_chars(
    otsu_gray: np.ndarray, pad_x: int = 2, pad_y: int = 2
) -> dict:
    """
    CAPTCHA = 4 characters (fixed).

    1) Binarize (white ink).
    2) Bounding box of all foreground → crop text region.
    3) Split cropped width into 4 equal columns.
    4) Each column: tight crop around ink (whitespace removed); centering in normalize_char.
    """
    full = to_binary_white_fg(otsu_gray)
    h, w = full.shape[:2]
    ink = full > 127
    if not np.any(ink):
        roi = full
        gx0, gy0, gx1, gy1 = 0, 0, w, h
    else:
        ys, xs = np.where(ink)
        gy0 = max(0, int(ys.min()) - pad_y)
        gy1 = min(h, int(ys.max()) + 1 + pad_y)
        gx0 = max(0, int(xs.min()) - pad_x)
        gx1 = min(w, int(xs.max()) + 1 + pad_x)
        roi = full[gy0:gy1, gx0:gx1]

    rw = roi.shape[1]
    bands = [(rw * i // 4, rw * (i + 1) // 4) for i in range(4)]
    crops_raw = [_tight_fg_crop_in_band(roi, a, b) for a, b in bands]
    cuts_global_x = [gx0 + bands[i][1] for i in range(3)]
    text_bbox = (gx0, gy0, gx1, gy1)

    return {
        "binary": full,
        "text_bbox": text_bbox,
        "cuts_x": cuts_global_x,
        "crops_raw": crops_raw,
    }


def draw_segmentation_debug_bgr(
    binary_white_fg: np.ndarray,
    cuts_x: Sequence[int],
    text_bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    """Optional BGR overlay: green text box, red cut lines."""
    vis = cv2.cvtColor(binary_white_fg, cv2.COLOR_GRAY2BGR)
    hh, ww = vis.shape[:2]
    for cx in cuts_x:
        xa = int(np.clip(cx, 0, ww - 1))
        cv2.line(vis, (xa, 0), (xa, hh - 1), (0, 0, 255), max(1, hh // 120))
    x0, y0, x1, y1 = text_bbox
    cv2.rectangle(
        vis,
        (max(0, x0), max(0, y0)),
        (min(ww - 1, x1 - 1), min(hh - 1, y1 - 1)),
        (0, 255, 0),
        1,
    )
    return vis


def validate_mapset(
    path: str = "Mapset",
) -> Tuple[List[Tuple[str, str]], Literal["ok", "incomplete"], List[str]]:
    """Only a.png–z.png and 0.png–9.png count; warn and ignore extras."""
    msgs: List[str] = []
    if not os.path.isdir(path):
        msgs.append(f"Mapset folder missing: {path!r}")
        return [], "incomplete", msgs

    pngs = [f for f in os.listdir(path) if f.lower().endswith(".png")]
    extras = [f for f in pngs if f.lower() not in ALLOWED_MAPSET]

    pairs: List[Tuple[str, str]] = []
    seen = set()
    for fname in pngs:
        if fname.lower() not in ALLOWED_MAPSET:
            continue
        ch = fname[:-4].lower()
        if len(ch) != 1:
            continue
        fp = os.path.join(path, fname)
        if ch in seen:
            msgs.append(f"Duplicate label ignored for {ch!r}: {fp}")
            continue
        seen.add(ch)
        pairs.append((ch, fp))

    pairs.sort(key=lambda t: t[0])

    if extras:
        msgs.append(
            "Ignoring {:d} invalid Mapset PNG(s): {}".format(
                len(extras), extras[:15] + (["…"] if len(extras) > 15 else [])
            )
        )

    if len(pairs) != 36:
        msgs.append(
            f"Mapset has {len(pairs)} valid template(s); need exactly 36 (a-z, 0-9)."
        )
        return pairs, "incomplete", msgs

    return pairs, "ok", msgs


def match_best_ncc(
    segment_gray: np.ndarray,
    templates_f32: Dict[str, np.ndarray],
    size: int = CHAR_SIZE,
) -> Tuple[str, float]:
    """
    Recognition: TM_CCOEFF_NORMED only — highest score wins.
    Templates must be float32, shape (size,size), already normalized same as segments.
    """
    q = normalize_char(segment_gray, size=size).astype(np.float32)
    best_lab: str | None = None
    best_sc = -2.0
    for lab, ref in templates_f32.items():
        rf = ref.astype(np.float32)
        sc = float(cv2.matchTemplate(q, rf, cv2.TM_CCOEFF_NORMED)[0, 0])
        if sc > best_sc:
            best_sc, best_lab = sc, lab
    assert best_lab is not None
    return best_lab, best_sc


# Back-compat names used by older notebook cells:
def ensure_white_ink_black_bg(x: np.ndarray) -> np.ndarray:
    return to_binary_white_fg(x)


def prepare_char_64(img: np.ndarray, **kw) -> np.ndarray:
    return normalize_char(img, size=kw.get("size", CHAR_SIZE), margin=kw.get("margin", INNER_MARGIN))


__all__ = [
    "CHAR_SIZE",
    "INNER_MARGIN",
    "ALLOWED_MAPSET",
    "to_binary_white_fg",
    "normalize_char",
    "segment_captcha_four_chars",
    "draw_segmentation_debug_bgr",
    "validate_mapset",
    "match_best_ncc",
    "ensure_white_ink_black_bg",
    "prepare_char_64",
]
