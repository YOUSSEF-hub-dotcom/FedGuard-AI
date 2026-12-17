"""HDBSCAN detector - hierarchical density clustering (single dense blob allowed), robust to varying densities (Non-IID clients).

``sklearn.cluster.HDBSCAN`` has no ``predict`` for unseen points, so inference is done in the style
of ``hdbscan.approximate_predict``: a new point is attached to its nearest *clustered* training point
and judged against that point's LOCAL density scale (its core distance, k = min_samples). The score
``d(new, nearest) / local_scale`` is therefore density-relative: it tolerates sparse-but-normal
regions and flags points that are far outside a dense one. Points whose score exceeds
``threshold`` get label ``-1`` (noise). Training-set noise points (label -1) are not used as anchors.
"""
from __future__ import annotations

from typing import Optional

import warnings

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import HDBSCAN

import config
from models.clustering_base import ClusterAnomalyDetector


class HDBSCANAnomalyDetector(ClusterAnomalyDetector):
    name = "hdbscan"

    def __init__(self, min_cluster_size: int = 50, min_samples: Optional[int] = 10,
                 max_fit_samples: int = config.CLUSTER_MAX_FIT_SAMPLES, cluster_selection_method: str = "eom",
                 allow_single_cluster: bool = True, seed: int = config.RANDOM_SEED):
        self.min_cluster_size, self.min_samples = min_cluster_size, min_samples
        self.cluster_selection_method, self.allow_single_cluster = cluster_selection_method, allow_single_cluster
        self.max_fit_samples, self.seed = max_fit_samples, seed
        self.threshold = 1.0
        self.anchors_ = np.zeros((0, 0), np.float32)
        self.anchor_labels_ = np.zeros(0, np.int32)
        self.anchor_scale_ = np.zeros(0, np.float32)
        self.centroids_ = np.zeros((0, 0), np.float32)
        self.n_clusters_ = 0
        self.train_noise_fraction_ = float("nan")
        self._tree: Optional[cKDTree] = None

    def fit(self, Z_train: np.ndarray) -> "HDBSCANAnomalyDetector":
        Z = self.subsample(self._check(Z_train), self.max_fit_samples, self.seed)
        ms = self.min_samples or self.min_cluster_size
        with warnings.catch_warnings():          # sklearn 1.7-1.9 FutureWarning about the `copy` default
            warnings.simplefilter("ignore", FutureWarning)
            h = HDBSCAN(min_cluster_size=self.min_cluster_size, min_samples=ms, store_centers="centroid",
                        cluster_selection_method=self.cluster_selection_method,
                        allow_single_cluster=self.allow_single_cluster).fit(Z)
        keep = h.labels_ >= 0
        if not keep.any():
            raise ValueError("HDBSCAN found no clusters; lower min_cluster_size / min_samples")
        self.anchors_ = Z[keep].astype(np.float32)
        self.anchor_labels_ = h.labels_[keep].astype(np.int32)
        k = min(ms, len(self.anchors_) - 1)
        tree = cKDTree(self.anchors_)
        d, _ = tree.query(self.anchors_, k=k + 1)                      # col 0 = self
        self.anchor_scale_ = np.maximum(d[:, -1], 1e-6).astype(np.float32)   # local core distance
        self.centroids_ = np.asarray(h.centroids_, dtype=np.float32)
        self.n_clusters_ = int(h.labels_.max() + 1)
        self.train_noise_fraction_ = float(np.mean(~keep))
        self._tree = tree
        return self

    def _assign(self, Z):
        if self._tree is None:
            self._tree = cKDTree(self.anchors_)
        d, i = self._tree.query(Z, k=1, workers=-1)
        return self.anchor_labels_[i], (d / self.anchor_scale_[i]).astype(np.float32)

    def __getstate__(self):
        s = self.__dict__.copy()
        s["_tree"] = None
        return s
