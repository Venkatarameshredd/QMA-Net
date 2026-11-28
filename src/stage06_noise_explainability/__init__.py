"""Stage 06: NISQ Depolarizing Noise, Quantum Dynamics, Grad-CAM++, and Ablations."""

from .config import NoiseExplainabilityConfig
from .depolarizing_noise import evaluate_noise_sweep
from .quantum_dynamics import compute_acs, compute_shannon_entropy, state_crystallization_report
from .gradcam_pp import GradCAMPlusPlus
from .ablation_variants import AblationQMANet

__all__ = [
    "NoiseExplainabilityConfig",
    "evaluate_noise_sweep",
    "compute_acs",
    "compute_shannon_entropy",
    "state_crystallization_report",
    "GradCAMPlusPlus",
    "AblationQMANet",
]
