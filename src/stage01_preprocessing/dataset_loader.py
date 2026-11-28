"""PyTorch Dataset and clinical augmentations for multi-center brain CE-MRI."""

import os
from typing import Callable, List, Optional, Tuple
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .config import PreprocessingConfig
from .n4itk_bias import apply_n4_bias_correction
from .otsu_crop import cranial_otsu_crop


def build_transforms(cfg: PreprocessingConfig, is_train: bool = True) -> Callable:
    """Construct torchvision normalization and augmentation transforms."""
    steps = []
    if is_train:
        steps.extend([
            transforms.RandomHorizontalFlip(p=cfg.flip_prob),
            transforms.RandomRotation(degrees=cfg.rotation_deg),
            transforms.ColorJitter(brightness=cfg.intensity_jitter, contrast=cfg.intensity_jitter),
        ])
    steps.extend([
        transforms.Resize(cfg.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.imagenet_mean, std=cfg.imagenet_std),
    ])
    return transforms.Compose(steps)


class BrainMRIDataset(Dataset):
    """Directory-indexed CE-MRI dataset applying N4ITK and Otsu cranial cropping."""

    def __init__(
        self,
        root_dir: str,
        cfg: Optional[PreprocessingConfig] = None,
        is_train: bool = True,
        apply_n4: bool = False,
    ) -> None:
        self.cfg = cfg or PreprocessingConfig()
        self.transform = build_transforms(self.cfg, is_train=is_train)
        self.apply_n4 = apply_n4
        self.samples: List[Tuple[str, int]] = []

        for label_idx, cls_name in enumerate(self.cfg.classes):
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".bmp")):
                    self.samples.append((os.path.join(cls_dir, fname), label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        if self.apply_n4:
            arr = apply_n4_bias_correction(arr, shrink_factor=self.cfg.n4_shrink_factor)
        cropped = cranial_otsu_crop(arr, target_size=self.cfg.image_size)
        return self.transform(cropped), label
