"""Configuration for Stage 03 6-qubit dual-axis quantum core."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PQCConfig:
    """Hyperparameters matching QMA-Net Section 4.3 (Methods)."""

    n_qubits: int = 6
    spatial_dim: int = 64
    wavelet_dim: int = 32
    device_name: str = "default.qubit"
    diff_method: str = "backprop"
