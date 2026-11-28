"""Controlled ablation configurations matching Table 3 of the manuscript."""

import torch
import torch.nn as nn

from src.stage04_qgfr_head import QGFRHeadConfig, QMANet


class AblationQMANet(nn.Module):
    """Provides the four stripped architectural variants from Table 3.

    Variants:
        - 'full': Full QMA-Net
        - 'wo_qgfr': Concatenation only (removes QGFR channel gating)
        - 'wo_dual_axis': RY-only re-uploading (omits wavelet RZ axis)
        - 'wo_dwt': Spatial-only stream (zeros wavelet latent branch)
        - 'wo_pqc': Replaces 6-qubit PQC with a classical dense head
    """

    def __init__(self, variant: str = "full", cfg: QGFRHeadConfig | None = None) -> None:
        super().__init__()
        self.variant = variant
        self.base = QMANet(cfg or QGFRHeadConfig())
        obs_dim = self.base.cfg.n_qubits * 2
        if variant == "wo_pqc":
            self.classical_proxy = nn.Sequential(
                nn.Linear(self.base.cfg.spatial_dim + self.base.cfg.wavelet_dim, obs_dim),
                nn.GELU(),
            )
        else:
            self.classical_proxy = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_sp, h_wv = self.base.encoder(x)
        if self.variant == "wo_dwt":
            h_wv = torch.zeros_like(h_wv)

        q_sp, q_wv = self.base.angle_proj(h_sp, h_wv)
        if self.variant == "wo_dual_axis":
            q_wv = torch.zeros_like(q_wv)

        if self.variant == "wo_pqc" and self.classical_proxy is not None:
            q_tilde = self.classical_proxy(torch.cat([h_sp, h_wv], dim=1))
        else:
            q_tilde = self.base.pq_bn(self.base.pqc(q_sp, q_wv))

        if self.variant in ("wo_qgfr", "wo_pqc"):
            h_feat = h_sp
        else:
            h_feat, _ = self.base.qgfr(h_sp, q_tilde)

        return self.base.classifier(torch.cat([q_tilde, h_feat], dim=1))
