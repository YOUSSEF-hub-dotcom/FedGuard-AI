"""Client data loading helpers (Phase 3/4).

Contract: ``row_id``, ``y`` and ``attack_category`` are metadata and are ALWAYS dropped before
features reach a model. ``y`` is used only for threshold calibration / evaluation, never training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

import config

META_COLS = (config.ROW_ID_COL, config.Y_COL, config.ATTACK_CAT_COL)
PathLike = Union[str, Path]


def client_name(client_id: Union[int, str]) -> str:
    """1 / "1" / "client_1" -> "client_1"."""
    s = str(client_id)
    return s if s.startswith("client_") else f"client_{int(s)}"


def load_schema(schema_path: Optional[PathLike] = None) -> dict:
    path = Path(schema_path) if schema_path else config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME
    return json.loads(path.read_text())


def feature_columns(schema_path: Optional[PathLike] = None) -> List[str]:
    return list(load_schema(schema_path)["features"])


def n_features(schema_path: Optional[PathLike] = None) -> int:
    return int(load_schema(schema_path)["n_features"])


def split_xy(df: pd.DataFrame, features: List[str],
             clip: Optional[float] = config.SCALED_CLIP) -> Tuple[np.ndarray, np.ndarray]:
    """Drop metadata, return (X float32 [n, N_FEAT], y int8). Re-applies the symmetric clip."""
    X = df[features].to_numpy(dtype=np.float32)          # metadata columns never enter X
    if clip is not None:
        X = np.clip(X, -clip, clip)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values")
    return np.ascontiguousarray(X), df[config.Y_COL].to_numpy(dtype=np.int8)


class ClientData:
    """Lazy loader for ONE client's partition (no cross-client access by construction)."""

    def __init__(self, client_id: Union[int, str], clients_dir: Optional[PathLike] = None,
                 schema_path: Optional[PathLike] = None, clip: Optional[float] = config.SCALED_CLIP,
                 max_train_rows: Optional[int] = None, seed: int = config.RANDOM_SEED):
        self.name = client_name(client_id)
        self.dir = Path(clients_dir or config.CLIENTS_DIR) / self.name
        self.features = feature_columns(schema_path)
        self.clip, self.max_train_rows, self.seed = clip, max_train_rows, seed
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def load(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        if split not in self._cache:
            df = pd.read_parquet(self.dir / f"{split}.parquet")
            X, y = split_xy(df, self.features, self.clip)
            if split == "train":
                assert (y == 0).all(), "train split must be Normal-only"
                if self.max_train_rows and len(X) > self.max_train_rows:
                    idx = np.random.default_rng(self.seed).choice(len(X), self.max_train_rows, replace=False)
                    X, y = X[np.sort(idx)], y[np.sort(idx)]
            self._cache[split] = (X, y)
        return self._cache[split]

    @property
    def X_train(self) -> np.ndarray:
        return self.load("train")[0]

    def val_normal(self) -> np.ndarray:
        X, y = self.load("val")
        return X[y == 0]
