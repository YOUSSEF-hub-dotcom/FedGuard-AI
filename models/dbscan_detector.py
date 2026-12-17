"""DBSCAN detector: fit on a Normal-latent subsample, infer via nearest core point (cKDTree)."""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

import config
from models.clustering_base import ClusterAnomalyDetector


def estimate_eps(Z: np.ndarray, k: int = 10, quantile: float = 0.95, max_samples: int = 5000,
                 seed: int = config.RANDOM_SEED) -> float:
    """k-distance heuristic: ``quantile`` of every point's distance to its k-th neighbour."""
    Z = ClusterAnomalyDetector.subsample(Z, max_samples, seed)
    k = min(k, len(Z) - 1)
    d, _ = cKDTree(Z).query(Z, k=k + 1)          # column 0 is the point itself
    return float(np.quantile(d[:, -1], quantile))


class DBSCANAnomalyDetector(ClusterAnomalyDetector):
    """Score = distance to nearest core point / eps, so ``1.0`` is exactly the DBSCAN noise rule
    (``dist > eps`` -> label ``-1``). ``calibrate`` may move the threshold off 1.0."""

    name = "dbscan"

    def __init__(self, eps: Optional[float] = None, min_samples: int = 10, eps_quantile: float = 0.95,
                 max_fit_samples: int = config.CLUSTER_MAX_FIT_SAMPLES, seed: int = config.RANDOM_SEED):
        self.eps, self.min_samples, self.eps_quantile = eps, min_samples, eps_quantile
        self.max_fit_samples, self.seed = max_fit_samples, seed
        self.threshold = 1.0
        self.components_ = np.zeros((0, 0), np.float32)
        self.core_labels_ = np.zeros(0, np.int32)
        self.train_noise_fraction_ = float("nan")
        self._tree: Optional[cKDTree] = None

    def fit(self, Z_train: np.ndarray) -> "DBSCANAnomalyDetector":
        Z = self.subsample(self._check(Z_train), self.max_fit_samples, self.seed)
        if self.eps is None:
            self.eps = estimate_eps(Z, self.min_samples, self.eps_quantile, seed=self.seed)
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(Z)
        for _ in range(5):                       # degenerate latent space: widen eps until core points exist
            if len(db.core_sample_indices_):
                break
            self.eps *= 1.5
            db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(Z)
        if len(db.core_sample_indices_) == 0:
            raise ValueError("DBSCAN found no core points; increase eps or lower min_samples")
        self.components_ = Z[db.core_sample_indices_].astype(np.float32)
        self.core_labels_ = db.labels_[db.core_sample_indices_].astype(np.int32)
        self.train_noise_fraction_ = float(np.mean(db.labels_ == -1))
        self._tree = cKDTree(self.components_)
        return self

    def _assign(self, Z):
        if self._tree is None:
            self._tree = cKDTree(self.components_)
        d, i = self._tree.query(Z, k=1, workers=-1)
        return self.core_labels_[i], (d / self.eps).astype(np.float32)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_tree"] = None            # rebuilt lazily after joblib.load
        return s
