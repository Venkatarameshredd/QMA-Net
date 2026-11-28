"""Configuration for Stage 01 clinical CE-MRI preprocessing."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class PreprocessingConfig:
    """Hyperparameters matching QMA-Net Section 4.1 (Methods)."""

    image_size: Tuple[int, int] = (160, 160)
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    flip_prob: float = 0.5
    rotation_deg: float = 15.0
    intensity_jitter: float = 0.10
    n4_shrink_factor: int = 4
    classes: Tuple[str, ...] = ("glioma", "meningioma", "pituitary", "notumor")
    seed: int = 42
