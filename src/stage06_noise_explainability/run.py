"""Stage 06 entrypoint: run depolarizing noise sweep, ACS/entropy, and Grad-CAM++ verification."""

import numpy as np
import torch

from src.stage04_qgfr_head import QGFRHeadConfig, QMANet
from .config import NoiseExplainabilityConfig
from .depolarizing_noise import evaluate_noise_sweep
from .quantum_dynamics import state_crystallization_report
from .gradcam_pp import GradCAMPlusPlus


def main() -> None:
    cfg = NoiseExplainabilityConfig()
    model = QMANet(QGFRHeadConfig()).eval()
    q_sp = torch.zeros(2, cfg.n_qubits)
    q_wv = torch.zeros(2, cfg.n_qubits)
    drifts = evaluate_noise_sweep(model.pqc, q_sp, q_wv, noise_levels=(0.0, 0.01, 0.05))
    print("[Stage 06] Noise drift summary:", {k: round(float(v), 4) for k, v in drifts.items()})

    uniform_probs = np.full(64, 1.0 / 64.0)
    print("[Stage 06] Uniform baseline state dynamics:", state_crystallization_report(uniform_probs))

    cam_engine = GradCAMPlusPlus(model)
    x = torch.randn(1, 3, 160, 160)
    saliency = cam_engine.generate(x)
    cam_engine.close()
    print(f"[Stage 06] Grad-CAM++ saliency shape={tuple(saliency.shape)}, min={saliency.min():.3f}, max={saliency.max():.3f}")


if __name__ == "__main__":
    main()
