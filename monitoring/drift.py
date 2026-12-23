"""Population-Stability-Index (PSI) drift detection on the SCALED input features (torch-free).

A reference is built once per client from its Normal training rows (quantile bins + expected bin proportions) and
stored as JSON next to the model artifacts. At runtime the proportions of a rolling window of scored flows are
compared with it:  ``PSI = sum_i (a_i - e_i) * ln(a_i / e_i)``.  Common reading: < 0.1 stable, 0.1-0.25 moderate
shift, > 0.25 significant shift.

Zero-inflated / discrete features (Idle*/Active*, packet counts, flag counts) put many flows EXACTLY on a quantile edge.
Two things keep PSI from reacting to float noise instead of drift:
* edges closer than ``2 * EDGE_TOL`` are merged (such a feature simply has fewer bins), and
* a value within ``EDGE_TOL`` below an edge counts as ``>= edge``.
Without the tolerance a reference built from parquet written on one machine and a window scaled on another (e.g. a Windows
host vs a Linux container, whose ``log1p`` can differ in the last bit) put the same flows in different bins: baseline PSI of
a discrete feature jumped from 0.006 to > 1 under a 1e-7 relative perturbation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

REFERENCE_NAME = "drift_reference.json"
PSI_EPS = 1e-4                      # proportion floor so empty bins do not give infinite PSI
EDGE_TOL = 1e-5                     # absolute tolerance when comparing a (scaled) value with a bin edge
PSI_MODERATE, PSI_SIGNIFICANT = 0.10, 0.25


def _bin_index(edges: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Bin of every value: number of edges ``<= x`` (up to ``EDGE_TOL``)."""
    return np.searchsorted(np.asarray(edges, dtype=np.float64) - EDGE_TOL, np.asarray(x, dtype=np.float64), side="right")


def build_reference(X: np.ndarray, names: Sequence[str], bins: int = 10) -> dict:
    """Quantile-bin reference of ``X`` (n, d): per feature the inner edges and the expected proportions."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("X must be (n, len(names))")
    if len(X) < bins * 10:
        raise ValueError(f"need at least {bins * 10} reference rows")
    qs = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    features = {}
    for j, name in enumerate(names):
        edges = np.unique(np.quantile(X[:, j], qs))
        edges = edges[np.r_[True, np.diff(edges) > 2 * EDGE_TOL]]            # merge (near-)duplicate edges
        idx = _bin_index(edges, X[:, j])
        expected = np.bincount(idx, minlength=len(edges) + 1) / len(X)
        features[name] = {"edges": edges.tolist(), "expected": expected.tolist()}
    return {"bins": bins, "n_reference": int(len(X)), "features": features}


def feature_psi(entry: Mapping, x: np.ndarray) -> float:
    """PSI of one feature column ``x`` against its reference ``entry``."""
    edges = np.asarray(entry["edges"], dtype=np.float64)
    expected = np.clip(np.asarray(entry["expected"], dtype=np.float64), PSI_EPS, None)
    actual = np.bincount(_bin_index(edges, x), minlength=len(expected))[:len(expected)] / max(len(x), 1)
    actual = np.clip(actual, PSI_EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_scores(reference: Mapping, X: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """PSI of every feature of the window ``X`` (n, d)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != len(names):
        raise ValueError("X must be (n, len(names))")
    return {name: feature_psi(reference["features"][name], X[:, j]) for j, name in enumerate(names)}


def summarise_drift(scores: Mapping[str, float], top: int = 5) -> dict:
    """Max / mean PSI, how many features are above the thresholds, and the most drifted features."""
    values = np.array(list(scores.values()), dtype=np.float64)
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])[:top]
    return {"psi_max": float(values.max()), "psi_mean": float(values.mean()),
            "n_moderate": int((values >= PSI_MODERATE).sum()), "n_significant": int((values >= PSI_SIGNIFICANT).sum()),
            "top": [{"feature": k, "psi": float(v)} for k, v in ordered]}


def save_reference(reference: Mapping, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference), encoding="utf-8")
    return path


def load_reference(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
