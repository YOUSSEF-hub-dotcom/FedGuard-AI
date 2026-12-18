"""Torch-free threshold-calibration maths shared by the hybrid scorer and its tests."""
from __future__ import annotations

import numpy as np

import config


def fpr_calibration_scale(hybrid_scores_normal: np.ndarray, target_fpr: float = config.TARGET_FPR) -> float:
    """Common factor ``s`` for both detector thresholds so the OR rule hits ``target_fpr`` on Normal data.

    ``hybrid_score = max(rec / tau_rec, cluster / cluster_threshold)`` and a flow is anomalous iff
    ``hybrid_score > 1`` (reconstruction flag OR cluster flag). Multiplying *both* thresholds by ``s``
    divides the hybrid score by ``s``, so the flow is flagged iff its old score exceeds ``s``. Choosing
    ``s`` = the ``(1 - target_fpr)`` quantile of the validation-Normal scores flags ``target_fpr`` of them.
    Severity rules (HIGH = both flags, MEDIUM = one) stay consistent because both thresholds scale together.
    """
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be in (0, 1)")
    scores = np.asarray(hybrid_scores_normal, dtype=np.float64).reshape(-1)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("need a non-empty, finite array of validation-Normal hybrid scores")
    return float(max(np.quantile(scores, 1.0 - target_fpr), 1e-12))
