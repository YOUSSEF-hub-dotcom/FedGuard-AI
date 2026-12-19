"""Attribution computations for the hybrid scorer: exact reconstruction decomposition and PermutationExplainer SHAP."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import torch

from models.anomaly_scoring import HybridAnomalyScorer
from models.autoencoder import NetworkAutoencoder


@torch.no_grad()
def reconstruction_feature_errors(model: NetworkAutoencoder, X: np.ndarray, device: Optional[torch.device] = None,
                                  batch_size: int = 8192) -> np.ndarray:
    """(n, d) per-feature contributions to the MSE: ``(x_j - xhat_j)^2 / d`` (each row sums to the sample's MSE)."""
    device = device or next(model.parameters()).device
    model.eval()
    X = np.ascontiguousarray(X, dtype=np.float32)
    out = []
    for i in range(0, len(X), batch_size):
        x = torch.from_numpy(X[i:i + batch_size]).to(device)
        out.append(((x - model(x)) ** 2 / x.shape[1]).cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, X.shape[1]), np.float32)


def top_reconstruction_contributors(model: NetworkAutoencoder, x: np.ndarray, names: Sequence[str], k: int = 5,
                                    device: Optional[torch.device] = None) -> list[dict]:
    """Fast per-flow explanation (no SHAP): the ``k`` features contributing most to this flow's reconstruction error."""
    err = reconstruction_feature_errors(model, np.asarray(x, dtype=np.float32).reshape(1, -1), device)[0]
    total = float(err.sum())
    order = np.argsort(-err)[:k]
    return [{"feature": names[i], "contribution": float(err[i]), "share": float(err[i] / total) if total > 0 else 0.0}
            for i in order]


def hybrid_score_fn(scorer: HybridAnomalyScorer) -> Callable[[np.ndarray], np.ndarray]:
    """The deployed score as a plain numpy function (float64) for SHAP."""
    return lambda X: scorer.score_arrays(np.asarray(X, dtype=np.float32))["hybrid_score"].astype(np.float64)


def background_summary(X_pool: np.ndarray, k: int = 10, seed: int = 0) -> np.ndarray:
    """``k`` k-means centroids of Normal flows used as the SHAP reference distribution."""
    from sklearn.cluster import KMeans
    k = int(min(k, len(X_pool)))
    return KMeans(n_clusters=k, n_init=3, random_state=seed).fit(np.asarray(X_pool, dtype=np.float64)).cluster_centers_.astype(np.float32)


def permutation_shap(f: Callable[[np.ndarray], np.ndarray], X: np.ndarray, background: np.ndarray, *,
                     permutations: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """SHAP values (n, d) and base values (n,) with ``shap.explainers.Permutation``.

    PermutationExplainer was chosen over KernelExplainer because the hybrid score (a ``max`` of a reconstruction error
    and a nearest-neighbour distance) is not smooth: on this model the aggregate feature ranking was reproducible
    across seeds with Permutation (Spearman 0.98, top-10 overlap 10/10) but not with Kernel (0.37, 5/10).
    Additivity holds by construction: ``base + values.sum(1) == f(X)``.
    """
    try:
        import shap
    except ImportError as exc:                                                # pragma: no cover
        raise ImportError("explainability needs SHAP: pip install shap==0.46.0") from exc
    X = np.ascontiguousarray(X, dtype=np.float32)
    explainer = shap.explainers.Permutation(f, np.asarray(background, dtype=np.float32), seed=seed)
    explanation = explainer(X, max_evals=2 * X.shape[1] * int(permutations) + 1, silent=True)
    return np.asarray(explanation.values, dtype=np.float64), np.asarray(explanation.base_values, dtype=np.float64).reshape(-1)
