"""Stage 05: Training Protocol, Calibration Metrics, and Statistical Validation."""

from .config import TrainingConfig
from .losses import LabelSmoothedCrossEntropy
from .metrics import compute_ece, evaluate_classification_metrics
from .statistical_tests import paired_significance
from .trainer import QMANetTrainer

__all__ = [
    "TrainingConfig",
    "LabelSmoothedCrossEntropy",
    "compute_ece",
    "evaluate_classification_metrics",
    "paired_significance",
    "QMANetTrainer",
]
