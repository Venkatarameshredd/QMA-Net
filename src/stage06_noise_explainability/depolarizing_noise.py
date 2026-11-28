"""Single- and two-qubit depolarizing channel evaluation on PennyLane default.mixed."""

from typing import Dict, Iterable
import torch

from src.stage03_pqc_qnn import DualAxisPQCLayer


@torch.no_grad()
def evaluate_noise_sweep(
    clean_pqc: DualAxisPQCLayer,
    q_sp: torch.Tensor,
    q_wv: torch.Tensor,
    noise_levels: Iterable[float] = (0.0, 0.01, 0.03, 0.05),
) -> Dict[float, torch.Tensor]:
    """Transfer learned quantum parameters to noisy mixed-state simulator and measure drift."""
    clean_obs = clean_pqc(q_sp, q_wv)
    results: Dict[float, torch.Tensor] = {}

    for p in noise_levels:
        noisy_pqc = DualAxisPQCLayer(
            n_qubits=clean_pqc.n_qubits,
            device_name="default.mixed" if p > 0 else "default.qubit",
            noise_p=float(p),
        )
        noisy_pqc.load_state_dict(clean_pqc.state_dict())
        obs_p = noisy_pqc(q_sp, q_wv)
        max_abs_drift = (obs_p - clean_obs).abs().max()
        results[float(p)] = max_abs_drift
    return results
