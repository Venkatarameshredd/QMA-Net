"""Stage 03 entrypoint: verify 36-parameter 6-qubit PQC forward and gradient pass."""

import torch
from .config import PQCConfig
from .angle_projection import BoundedAngleProjection
from .dual_axis_pqc import DualAxisPQCLayer
from .post_quantum_bn import PostQuantumBatchNorm


def main() -> None:
    cfg = PQCConfig()
    proj = BoundedAngleProjection(cfg.spatial_dim, cfg.wavelet_dim, cfg.n_qubits)
    pqc = DualAxisPQCLayer(cfg.n_qubits, cfg.device_name, cfg.diff_method)
    pq_bn = PostQuantumBatchNorm(cfg.n_qubits * 2)

    h_sp = torch.randn(4, cfg.spatial_dim)
    h_wv = torch.randn(4, cfg.wavelet_dim)
    q_sp, q_wv = proj(h_sp, h_wv)
    q_obs = pqc(q_sp, q_wv)
    q_tilde = pq_bn(q_obs)
    loss = q_tilde.pow(2).mean()
    loss.backward()

    n_q_params = sum(p.numel() for p in pqc.parameters() if p.requires_grad)
    print(f"[Stage 03] PQC trainable params={n_q_params}, observables shape={tuple(q_tilde.shape)}, grad_norm={pqc.theta_1.grad.norm():.4f}")


if __name__ == "__main__":
    main()
