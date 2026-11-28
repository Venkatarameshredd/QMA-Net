"""Stage 01 entrypoint: demonstrate deterministic N4ITK + Otsu cranial preprocessing."""

import numpy as np

from .config import PreprocessingConfig
from .n4itk_bias import apply_n4_bias_correction
from .otsu_crop import cranial_otsu_crop
from .dataset_loader import build_transforms


def main() -> None:
    cfg = PreprocessingConfig()
    rng = np.random.default_rng(cfg.seed)
    # Synthetic phantom slice simulating hyperintense intracranial mask inside dark background
    yy, xx = np.ogrid[:256, :256]
    phantom = np.where((xx - 128) ** 2 + (yy - 128) ** 2 <= 85 ** 2, 175.0, 5.0)
    phantom = (phantom + rng.normal(0, 6.0, size=phantom.shape)).clip(0, 255).astype(np.float32)

    corrected = apply_n4_bias_correction(phantom, shrink_factor=cfg.n4_shrink_factor)
    cropped_pil = cranial_otsu_crop(corrected, target_size=cfg.image_size)
    tensor = build_transforms(cfg, is_train=False)(cropped_pil)
    print(f"[Stage 01] Preprocessed MRI tensor shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


if __name__ == "__main__":
    main()
