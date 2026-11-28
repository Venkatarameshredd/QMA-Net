"""Quantum-Gated Feature Recalibration (QGFR) spatial channel attention."""

from typing import Tuple
import torch
import torch.nn as nn


class QGFRModule(nn.Module):
    """Computes g = sigmoid(W_g * q_tilde + b_g) and h_recal = h_sp * g (832 params)."""

    def __init__(self, obs_dim: int = 12, spatial_dim: int = 64) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(obs_dim, spatial_dim)

    def forward(self, h_sp: torch.Tensor, q_tilde: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate_proj(q_tilde))
        h_recal = h_sp * g
        return h_recal, g
