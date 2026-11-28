"""Automated Otsu thresholding and largest connected-component cranial cropping."""

from typing import Tuple
import numpy as np
from PIL import Image
from scipy.ndimage import label


def _otsu_threshold(gray: np.ndarray) -> float:
    """Compute global Otsu intensity threshold over a 2D grayscale array."""
    vals = np.clip(gray, 0, 255).astype(np.uint8)
    hist = np.bincount(vals.ravel(), minlength=256).astype(np.float64)
    total = vals.size
    if total == 0:
        return 0.0
    sum_total = np.dot(np.arange(256), hist)
    sum_bg, w_bg, max_var, thresh = 0.0, 0.0, -1.0, 0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var_between = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var_between > max_var:
            max_var = var_between
            thresh = t
    return float(thresh)


def cranial_otsu_crop(
    image: np.ndarray,
    target_size: Tuple[int, int] = (160, 160),
) -> Image.Image:
    """Isolate cranial mask via Otsu + largest connected component and resize bilinearly."""
    arr = np.asarray(image, dtype=np.float32)
    gray = arr.mean(axis=-1) if arr.ndim == 3 else arr
    tau = _otsu_threshold(gray)
    mask = gray > tau

    labeled, num_features = label(mask)
    if num_features > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest_id = int(np.argmax(counts))
        ys, xs = np.where(labeled == largest_id)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        cropped = arr[y0:y1, x0:x1]
    else:
        cropped = arr

    if cropped.ndim == 2:
        cropped = np.repeat(cropped[..., None], 3, axis=-1)
    pil_img = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).convert("RGB")
    return pil_img.resize(target_size, Image.Resampling.BILINEAR)
