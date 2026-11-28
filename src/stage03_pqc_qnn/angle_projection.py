"""Non-saturating bounded (pi/2)*tanh(.) angle embedding into [-pi/2, +pi/2]^6."""

import math
from typing import Tuple
import torch
import torch.nn as nn


class BoundedAngleProjection(nn.Module):
    """Maps spatial (64-dim) and wavelet (32-dim) latents into bounded Bloch angles."""

    def __init__(self, spatial_dim: int = 64, wavelet_dim: int = 32, n_qubits: int = 6) -> None:
        super().__init__()
        self.proj_sp = nn.Linear(spatial_dim, n_qubits)
        self.proj_wv = nn.Linear(wavelet_dim, n_qubits)
        self.scale = math.pi / 2.0

    def forward(self, h_sp: torch.Tensor, h_wv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q_sp = self.scale * torch.tanh(self.proj_sp(h_sp))
        q_wv = self.scale * torch.tanh(self.proj_wv(h_wv))
        return q_sp, q_wv
