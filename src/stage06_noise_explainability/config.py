"""Configuration for Stage 06 NISQ noise robustness and explainability."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class NoiseExplainabilityConfig:
    """Noise sweep and quantum dynamics settings matching QMA-Net Section 4.4."""

    noise_levels: Tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.035, 0.05)
    top_k_acs: int = 4
    n_qubits: int = 6
