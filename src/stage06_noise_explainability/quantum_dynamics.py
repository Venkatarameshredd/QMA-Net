"""Hilbert-space probability concentration (ACS) and Shannon entropy metrics."""

from typing import Dict
import numpy as np


def compute_acs(probs: np.ndarray, top_k: int = 4) -> float:
    """Amplitude Concentration Score: cumulative mass in top-k eigenstates."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.maximum(p.sum(), 1e-12)
    top = np.sort(p)[::-1][:top_k]
    return float(np.sum(top))


def compute_shannon_entropy(probs: np.ndarray) -> float:
    """Shannon entropy H = -sum_k p_k ln(p_k) in nats."""
    p = np.asarray(probs, dtype=np.float64)
    p = p / np.maximum(p.sum(), 1e-12)
    mask = p > 1e-12
    return float(-np.sum(p[mask] * np.log(p[mask])))


def state_crystallization_report(probs: np.ndarray, top_k: int = 4) -> Dict[str, float]:
    """Return ACS and Shannon entropy summary for an eigenbasis probability vector."""
    return {
        "acs": compute_acs(probs, top_k=top_k),
        "entropy_nats": compute_shannon_entropy(probs),
    }
