"""Post-Quantum BatchNorm1d expectation stabilization."""

import torch
import torch.nn as nn


class PostQuantumBatchNorm(nn.Module):
    """Standardizes 12 dual-basis quantum expectations (<Z>, <X>) prior to QGFR gating."""

    def __init__(self, num_observables: int = 12) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(num_observables)

    def forward(self, q_obs: torch.Tensor) -> torch.Tensor:
        return self.bn(q_obs)
