"""Full QMA-Net hybrid quantum-classical neural architecture."""

from typing import Dict
import torch
import torch.nn as nn

from src.stage02_dual_encoder import DualEncoderConfig, DualStreamEncoder
from src.stage03_pqc_qnn import BoundedAngleProjection, DualAxisPQCLayer, PostQuantumBatchNorm
from .config import QGFRHeadConfig
from .qgfr_attention import QGFRModule


class QMANet(nn.Module):
    """End-to-end QMA-Net unifying ResNet-18, 2D Haar DWT, 6-qubit PQC, and QGFR."""

    def __init__(self, cfg: QGFRHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or QGFRHeadConfig()
        obs_dim = self.cfg.n_qubits * 2

        enc_cfg = DualEncoderConfig(
            spatial_dim=self.cfg.spatial_dim,
            wavelet_dim=self.cfg.wavelet_dim,
            pretrained_backbone=self.cfg.pretrained_backbone,
        )
        self.encoder = DualStreamEncoder(enc_cfg)
        self.angle_proj = BoundedAngleProjection(
            spatial_dim=self.cfg.spatial_dim,
            wavelet_dim=self.cfg.wavelet_dim,
            n_qubits=self.cfg.n_qubits,
        )
        self.pqc = DualAxisPQCLayer(
            n_qubits=self.cfg.n_qubits,
            noise_p=self.cfg.noise_p,
        )
        self.pq_bn = PostQuantumBatchNorm(num_observables=obs_dim)
        self.qgfr = QGFRModule(obs_dim=obs_dim, spatial_dim=self.cfg.spatial_dim)
        self.classifier = nn.Linear(obs_dim + self.cfg.spatial_dim, self.cfg.num_classes)

    def forward_with_diagnostics(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass exposing intermediate latents, quantum observables, and QGFR gates."""
        h_sp, h_wv = self.encoder(x)
        q_sp, q_wv = self.angle_proj(h_sp, h_wv)
        q_obs = self.pqc(q_sp, q_wv)
        q_tilde = self.pq_bn(q_obs)
        h_recal, gate = self.qgfr(h_sp, q_tilde)
        fused = torch.cat([q_tilde, h_recal], dim=1)
        logits = self.classifier(fused)
        return {
            "logits": logits,
            "h_sp": h_sp,
            "h_wv": h_wv,
            "q_sp": q_sp,
            "q_wv": q_wv,
            "q_obs": q_obs,
            "q_tilde": q_tilde,
            "gate": gate,
            "fused": fused,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_diagnostics(x)["logits"]

    def parameter_audit(self) -> Dict[str, int]:
        """Return trainable, frozen, and quantum parameter counts across submodules."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        quantum = sum(p.numel() for p in self.pqc.parameters() if p.requires_grad)
        return {
            "trainable": trainable,
            "frozen": frozen,
            "total": trainable + frozen,
            "quantum": quantum,
            "qgfr": sum(p.numel() for p in self.qgfr.parameters()),
            "pq_bn": sum(p.numel() for p in self.pq_bn.parameters()),
            "classifier": sum(p.numel() for p in self.classifier.parameters()),
        }
