"""Diagnostic performance, calibration (ECE, Brier), and reliability metrics."""

from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def evaluate_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Compute complete clinical discrimination and calibration suite."""
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, preds)
    num_classes = probs.shape[1]

    specificities = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        specificities.append(tn / max(tn + fp, 1))

    one_hot = np.eye(num_classes)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    try:
        auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, average="macro", zero_division=0)),
        "sensitivity": float(recall_score(y_true, preds, average="macro", zero_division=0)),
        "specificity": float(np.mean(specificities)),
        "f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "macro_auroc": auroc,
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_true, preds)),
        "ece": compute_ece(y_true, probs, n_bins=10),
        "brier": brier,
    }
