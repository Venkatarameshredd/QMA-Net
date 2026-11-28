"""Parallel ResNet-18 + 2D Haar DWT dual-stream encoder."""

from typing import Tuple
import torch
import torch.nn as nn

from .config import DualEncoderConfig
from .haar_dwt import HaarDWT2D
from .resnet_spatial import ResNetSpatialEncoder
from .wavelet_compressor import WaveletCompressor


class DualStreamEncoder(nn.Module):
    """Combines semantic spatial encoding (h_sp) with orthogonal Haar sub-bands (h_wv)."""

    def __init__(self, cfg: DualEncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or DualEncoderConfig()
        self.spatial = ResNetSpatialEncoder(
            out_dim=self.cfg.spatial_dim,
            pretrained=self.cfg.pretrained_backbone,
            freeze_early_stage=self.cfg.freeze_early_stage,
        )
        self.dwt = HaarDWT2D(in_channels=self.cfg.in_channels)
        self.wavelet_net = WaveletCompressor(
            in_channels=self.cfg.in_channels * 3,
            out_dim=self.cfg.wavelet_dim,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_sp = self.spatial(x)
        _, x_hf = self.dwt(x)
        h_wv = self.wavelet_net(x_hf)
        return h_sp, h_wv
