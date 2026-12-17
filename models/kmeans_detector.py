"""K-Means baseline: anomaly score = Euclidean distance to the nearest centroid."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

import config
from models.clustering_base import ClusterAnomalyDetector


class KMeansAnomalyDetector(ClusterAnomalyDetector):
    name = "kmeans"

    def __init__(self, n_clusters: int = 8, minibatch: bool = True, max_fit_samples: int = 200_000,
                 seed: int = config.RANDOM_SEED):
        self.n_clusters, self.minibatch = n_clusters, minibatch
        self.max_fit_samples, self.seed = max_fit_samples, seed
        self.centers_: np.ndarray = np.zeros((0, 0), np.float32)
        self.threshold = np.inf

    def fit(self, Z_train: np.ndarray) -> "KMeansAnomalyDetector":
        Z = self.subsample(self._check(Z_train), self.max_fit_samples, self.seed)
        k = max(1, min(self.n_clusters, len(Z)))
        km = (MiniBatchKMeans(k, n_init=3, batch_size=4096, random_state=self.seed) if self.minibatch
              else KMeans(k, n_init=3, random_state=self.seed))
        self.centers_ = km.fit(Z).cluster_centers_.astype(np.float32)
        return self

    def _assign(self, Z):
        # squared-distance expansion: fast batched inference, no Python loop
        d2 = (Z ** 2).sum(1, keepdims=True) - 2.0 * Z @ self.centers_.T + (self.centers_ ** 2).sum(1)[None, :]
        idx = d2.argmin(1)
        return idx.astype(np.int32), np.sqrt(np.maximum(d2[np.arange(len(Z)), idx], 0.0)).astype(np.float32)
