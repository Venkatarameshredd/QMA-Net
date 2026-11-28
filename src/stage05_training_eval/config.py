"""Configuration for Stage 05 optimization and 20-fold evaluation protocol."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters matching QMA-Net Section 4.3 (Methods)."""

    epochs: int = 100
    batch_size: int = 32
    classical_lr: float = 1e-4
    quantum_lr: float = 1e-3
    max_lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    n_folds: int = 20
    alpha: float = 0.001
    seed: int = 42
