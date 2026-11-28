"""Bias-field inhomogeneity correction (N4ITK with smooth polynomial fallback)."""

import numpy as np


def apply_n4_bias_correction(image: np.ndarray, shrink_factor: int = 4) -> np.ndarray:
    """Apply N4ITK MRI bias-field correction, falling back cleanly if SimpleITK is absent.

    Args:
        image: 2D grayscale or 3D RGB numpy array in [0, 255] or [0, 1].
        shrink_factor: Downsampling factor for SimpleITK N4 estimator.

    Returns:
        Bias-corrected float32 array scaled to [0, 255].
    """
    arr = image.astype(np.float32)
    gray = arr.mean(axis=-1) if arr.ndim == 3 else arr

    try:
        import SimpleITK as sitk  # type: ignore

        sitk_img = sitk.GetImageFromArray(gray)
        mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)
        shrunk = sitk.Shrink(sitk_img, [shrink_factor] * sitk_img.GetDimension())
        shrunk_mask = sitk.Shrink(mask, [shrink_factor] * mask.GetDimension())
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations([25, 25, 25])
        corrected = corrector.Execute(shrunk, shrunk_mask)
        log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
        out_gray = sitk.GetArrayFromImage(sitk_img / sitk.Exp(log_bias)).astype(np.float32)
    except Exception:
        # Smooth low-frequency multiplicative field approximation when SimpleITK is unavailable
        from scipy.ndimage import gaussian_filter

        fg = gray > np.mean(gray) * 0.25
        smooth_field = gaussian_filter(gray, sigma=max(gray.shape) * 0.12)
        mean_fg = float(np.mean(smooth_field[fg])) if np.any(fg) else 1.0
        gain = np.where(fg & (smooth_field > 1e-4), mean_fg / np.maximum(smooth_field, 1e-4), 1.0)
        gain = np.clip(gain, 0.5, 2.0)
        out_gray = gray * gain

    if out_gray.max() > out_gray.min():
        out_gray = 255.0 * (out_gray - out_gray.min()) / (out_gray.max() - out_gray.min())
    if arr.ndim == 3:
        return np.repeat(out_gray[..., None], 3, axis=-1).astype(np.float32)
    return out_gray.astype(np.float32)
