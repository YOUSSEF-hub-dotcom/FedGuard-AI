"""Phase 2b - leak-free *local* scaling.

Each client fits its own scaler exclusively on its local train features and only
applies ``transform`` to its val/test features. With ``config.LOG1P_TRANSFORM`` the scaler is a
``Pipeline(signed log1p -> RobustScaler)``: the log compresses CICIDS2017's heavy tails so that the
robust scaling no longer produces values in the 1e6-1e8 range that must then be clipped away.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler

import config
from preprocessing.partitioning import Splits

logger = logging.getLogger(__name__)


def signed_log1p(x):
    """``sign(x) * log1p(|x|)`` - monotone, defined for the few negative CICFlowMeter features."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def signed_expm1(x):
    """Exact inverse of :func:`signed_log1p`."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.expm1(np.abs(x))


class RobustStdScaler(BaseEstimator, TransformerMixin):
    """``RobustScaler`` (median / IQR) that falls back to the standard deviation for zero-IQR features.

    Identical to :class:`sklearn.preprocessing.RobustScaler` for every feature whose inter-quartile range is > 0.
    For zero-inflated features (IQR == 0, e.g. Idle*/Active*) sklearn would use scale 1 and leave their log-scale
    magnitude untouched; here the scale is ``max(std, std_floor)`` so such a feature carries unit-ish variance
    like every other feature, and a feature that is almost always constant cannot be amplified without bound.
    """

    def __init__(self, std_floor: float = config.ZERO_IQR_STD_FLOOR):
        self.std_floor = std_floor

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        q1, q3 = np.percentile(X, [25.0, 75.0], axis=0)
        iqr = q3 - q1
        self.center_ = np.median(X, axis=0)
        self.fallback_mask_ = iqr <= 10 * np.finfo(np.float64).eps
        self.scale_ = np.where(self.fallback_mask_, np.maximum(X.std(axis=0), self.std_floor), iqr)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.center_) / self.scale_

    def inverse_transform(self, X):
        return np.asarray(X, dtype=np.float64) * self.scale_ + self.center_


def build_scaler(name: str = config.SCALER_NAME, log1p: bool = config.LOG1P_TRANSFORM,
                 std_fallback: bool = config.ROBUST_STD_FALLBACK) -> BaseEstimator:
    """Instantiate a fresh, unfitted scaler (``robust`` or ``minmax``), optionally behind a signed log1p."""
    if name == "robust":
        base: BaseEstimator = RobustStdScaler() if std_fallback else RobustScaler()
    elif name == "minmax":
        base = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaler '{name}'")
    if not log1p:
        return base
    return Pipeline([
        ("log1p", FunctionTransformer(signed_log1p, inverse_func=signed_expm1, validate=False)),
        ("scale", base),
    ])


def scaler_label(name: str = config.SCALER_NAME, log1p: bool = config.LOG1P_TRANSFORM,
                 std_fallback: bool = config.ROBUST_STD_FALLBACK) -> str:
    """Human-readable scaler description stored in ``stats.json``."""
    label = f"{name}+stdfallback" if (name == "robust" and std_fallback) else name
    return f"log1p+{label}" if log1p else label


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


def variance_concentration(X: np.ndarray, feature_cols: List[str], top: int = 8) -> dict:
    """How concentrated the (scaled) training variance is: share held by the ``top`` highest-variance features.

    A healthy scaling keeps this close to its fair share ``top / n_features``; before the zero-IQR fix the 8
    Idle*/Active* features held ~89 % of the variance.
    """
    var = np.asarray(X, dtype=np.float64).var(axis=0)
    top = int(min(top, len(feature_cols)))
    total = float(var.sum())
    order = np.argsort(-var)[:top]
    return {"top": top, "top_share": float(var[order].sum() / total) if total > 0 else float("nan"),
            "fair_share": float(top / len(feature_cols)),
            "top_features": [{"feature": feature_cols[i], "variance": float(var[i])} for i in order],
            "mean_variance": float(var.mean())}


def compute_client_stats(client: str, family: str, scaled: Splits,
                         feature_cols: List[str], scaler_name: str) -> dict:
    """Row counts, class distribution and per-feature min/max/median per split."""
    stats: dict = {"client": client, "attack_family": family, "scaler": scaler_name,
                   "n_features": len(feature_cols), "splits": {}}
    if "train" in scaled:
        stats["train_variance"] = variance_concentration(scaled["train"][feature_cols].to_numpy(), feature_cols)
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
