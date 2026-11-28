"""Convolutional compressor over concatenated high-frequency Haar sub-bands."""

import torch
import torch.nn as nn


class WaveletCompressor(nn.Module):
    """Compresses 9-channel edge tensor [LH || HL || HH] -> 32-dim latent descriptor."""

    def __init__(self, in_channels: int = 9, out_dim: int = 32) -> None:
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )

    def forward(self, x_hf: torch.Tensor) -> torch.Tensor:
        feat = self.gap(self.conv_block(x_hf)).flatten(1)
        return self.head(feat)
