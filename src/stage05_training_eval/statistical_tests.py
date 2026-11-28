"""Paired statistical significance tests across stratified CV runs."""

from typing import Dict
import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def paired_significance(scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
    """Compute two-tailed Wilcoxon signed-rank, paired Student's t-test, and Cohen's d."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b

    t_stat, t_p = ttest_rel(a, b)
    try:
        w_stat, w_p = wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    std_diff = np.std(diff, ddof=1)
    cohens_d = float(np.mean(diff) / std_diff) if std_diff > 1e-12 else 0.0
    return {
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p": float(w_p),
        "t_stat": float(t_stat),
        "t_p": float(t_p),
        "cohens_d": cohens_d,
    }
