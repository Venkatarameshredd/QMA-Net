"""Parameter-free orthogonal 2D Haar Discrete Wavelet Transform (DWT)."""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class HaarDWT2D(nn.Module):
    """Exact orthonormal 2D Haar decomposition via separable Kronecker filters.

    Implements I_{alpha beta}(x,y) = [(h_alpha otimes h_beta) * I](2x, 2y) with
    h_L = [1, 1]/sqrt(2) and h_H = [1, -1]/sqrt(2), preserving Parseval L2 energy.
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        inv_s2 = 1.0 / math.sqrt(2.0)
        h_l = torch.tensor([inv_s2, inv_s2], dtype=torch.float32)
        h_h = torch.tensor([inv_s2, -inv_s2], dtype=torch.float32)

        kernels = torch.stack([
            torch.outer(h_l, h_l),  # LL approximation
            torch.outer(h_l, h_h),  # LH horizontal detail
            torch.outer(h_h, h_l),  # HL vertical detail
            torch.outer(h_h, h_h),  # HH diagonal detail
        ], dim=0)  # (4, 2, 2)

        # Tile per input channel for depthwise strided convolution: (4*C, 1, 2, 2)
        weight = kernels.repeat(in_channels, 1, 1).unsqueeze(1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decompose (B, C, H, W) tensor into (I_LL, I_HF).

        Returns:
            I_LL: Coarse approximation (B, C, H//2, W//2).
            I_HF: Concatenated high-frequency detail [I_LH || I_HL || I_HH] of shape (B, 3*C, H//2, W//2).
        """
        b, c, _, _ = x.shape
        out = F.conv2d(x, self.weight, bias=None, stride=2, padding=0, groups=c)
        # out has per-channel groups [LL_c, LH_c, HL_c, HH_c]
        out = out.view(b, c, 4, out.shape[2], out.shape[3])
        ll = out[:, :, 0]
        lh = out[:, :, 1]
        hl = out[:, :, 2]
        hh = out[:, :, 3]
        hf = torch.cat([lh, hl, hh], dim=1)
        return ll, hf
