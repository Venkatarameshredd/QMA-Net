"""Configuration for Stage 04 QGFR attention and classification head."""

from dataclasses import dataclass


@dataclass(frozen=True)
class QGFRHeadConfig:
    """Dimensions matching QMA-Net Section 4.3 (Methods)."""

    n_qubits: int = 6
    spatial_dim: int = 64
    wavelet_dim: int = 32
    num_classes: int = 4
    pretrained_backbone: bool = False
    noise_p: float = 0.0
