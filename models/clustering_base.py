"""Shared interface for the three interchangeable latent-space clustering detectors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np

import config

Prediction = Tuple[np.ndarray, np.ndarray, np.ndarray]   # (cluster_labels, anomaly_scores, is_cluster_anomaly)


class ClusterAnomalyDetector(ABC):
    """``fit(Z_train)`` on Normal latents; ``predict(Z)`` -> (labels, scores, is_cluster_anomaly).

    * ``labels``: int cluster id, ``-1`` = noise / anomalous.
    * ``scores``: float32, continuous, larger = more anomalous.
    * ``is_cluster_anomaly``: bool, ``scores > self.threshold``.
    ``calibrate(Z_val_normal, percentile)`` sets ``threshold`` from Normal-only validation latents
    (label-free, i.e. a fixed false-positive budget).
    """

    name: str = "base"
    threshold: float = 1.0

    @abstractmethod
    def fit(self, Z_train: np.ndarray) -> "ClusterAnomalyDetector": ...

    @abstractmethod
    def _assign(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """-> (nearest-cluster labels ignoring threshold, raw scores)."""

    def score(self, Z: np.ndarray) -> np.ndarray:
        return self._assign(self._check(Z))[1]

    def predict(self, Z: np.ndarray) -> Prediction:
        labels, scores = self._assign(self._check(Z))
        anomalous = scores > self.threshold
        labels = np.where(anomalous, -1, labels).astype(np.int32)
        return labels, scores.astype(np.float32), anomalous

    def calibrate(self, Z_val_normal: np.ndarray, percentile: float = config.CLUSTER_CALIB_PERCENTILE) -> float:
        s = self.score(Z_val_normal)
        self.threshold = float(np.percentile(s, percentile))
        return self.threshold

    @staticmethod
    def _check(Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        if Z.ndim != 2:
            raise ValueError("Z must be 2-D (n, latent_dim)")
        return Z

    @staticmethod
    def subsample(Z: np.ndarray, max_samples: Optional[int], seed: int = config.RANDOM_SEED) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float32)
        if max_samples and len(Z) > max_samples:
            return Z[np.sort(np.random.default_rng(seed).choice(len(Z), max_samples, replace=False))]
        return Z
