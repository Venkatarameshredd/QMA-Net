"""Configuration for Stage 02 dual-stream feature extractors."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DualEncoderConfig:
    """Architectural dimensions matching QMA-Net Section 4.2 (Methods)."""

    in_channels: int = 3
    spatial_dim: int = 64
    wavelet_dim: int = 32
    pretrained_backbone: bool = False
    freeze_early_stage: bool = True
