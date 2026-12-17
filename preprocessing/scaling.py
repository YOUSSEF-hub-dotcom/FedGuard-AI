"""Phase 2b - leak-free *local* scaling.

Each client fits its own scaler exclusively on its local train features and only
applies ``transform`` to its val/test features.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.preprocessing import MinMaxScaler, RobustScaler

import config
from preprocessing.partitioning import Splits

logger = logging.getLogger(__name__)


def build_scaler(name: str = config.SCALER_NAME) -> BaseEstimator:
    """Instantiate a fresh, unfitted scaler (``robust`` or ``minmax``)."""
    if name == "robust":
        return RobustScaler()
    if name == "minmax":
        return MinMaxScaler()
    raise ValueError(f"Unknown scaler '{name}'")


def scale_client_splits(
    splits: Splits,
    feature_cols: List[str],
    scaler_name: str = config.SCALER_NAME,
    clip: Optional[float] = config.SCALED_CLIP,
) -> Tuple[Splits, BaseEstimator]:
    """Fit a scaler on ``train`` only; transform ``val`` and ``test``.

    Returns the scaled splits (features as float32, ``row_id``/``y``/``attack_category``
    preserved) and the fitted scaler. Raises if any scaled value is non-finite.
    """
    scaler = build_scaler(scaler_name)
    scaled: Splits = {}
    for split in ("train", "val", "test"):  # train first: fit_transform
        frame = splits[split]
        X = frame[feature_cols].to_numpy(dtype=np.float64)
        X = scaler.fit_transform(X) if split == "train" else scaler.transform(X)
        if clip is not None:
            X = np.clip(X, -clip, clip)
        X = X.astype(np.float32)
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite values after scaling ({split})")
        out = pd.DataFrame(X, columns=feature_cols)
        out.insert(0, config.ROW_ID_COL, frame[config.ROW_ID_COL].to_numpy())
        out[config.Y_COL] = frame[config.Y_COL].to_numpy(dtype=np.int8)
        out[config.ATTACK_CAT_COL] = frame[config.ATTACK_CAT_COL].to_numpy()
        scaled[split] = out
    return scaled, scaler


def compute_client_stats(client: str, family: str, scaled: Splits,
                         feature_cols: List[str], scaler_name: str) -> dict:
    """Row counts, class distribution and per-feature min/max/median per split."""
    stats: dict = {"client": client, "attack_family": family, "scaler": scaler_name,
                   "n_features": len(feature_cols), "splits": {}}
    for split, df in scaled.items():
        X = df[feature_cols].to_numpy()
        n_atk = int((df[config.Y_COL] == 1).sum())
        stats["splits"][split] = {
            "n_rows": int(len(df)),
            "n_normal": int(len(df) - n_atk),
            "n_attack": n_atk,
            "attack_ratio": float(n_atk / max(len(df), 1)),
            "class_distribution": {k: int(v) for k, v in df[config.ATTACK_CAT_COL].value_counts().items()},
            "feature_summary": {
                c: {"min": float(mn), "max": float(mx), "median": float(md)}
                for c, mn, mx, md in zip(feature_cols, X.min(0), X.max(0), np.median(X, axis=0))
            },
        }
    return stats


def save_client_artifacts(client_dir: Path, scaled: Splits, scaler: BaseEstimator, stats: dict) -> None:
    """Persist train/val/test parquet files, ``scaler.joblib`` and ``stats.json``."""
    client_dir.mkdir(parents=True, exist_ok=True)
    for split, df in scaled.items():
        df.to_parquet(client_dir / f"{split}.parquet", index=False)
    joblib.dump(scaler, client_dir / "scaler.joblib")
    (client_dir / "stats.json").write_text(json.dumps(stats, indent=2))
