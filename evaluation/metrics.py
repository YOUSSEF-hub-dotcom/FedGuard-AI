"""Leak-free Phase 6 evaluation metrics.

The public evaluation boundary is deliberately prediction-first: callers receive the
feature matrix from a client's held-out ``test.parquet`` and produce scores/decisions
before this module reads ``y`` or ``attack_category``.  Test labels are never used for
calibration, model selection, or threshold selection.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

import config

ATTACK_FAMILIES: tuple[str, ...] = ("DoS", "DDoS", "PortScan", "Brute Force", "Web Attacks")
RATE_METRICS: tuple[str, ...] = ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc",
                                 "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")
COUNT_METRICS: tuple[str, ...] = ("tp", "fp", "tn", "fn")


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Highest TPR reachable with FPR <= ``target_fpr`` (conservative, no interpolation); nan if one class."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(tpr[np.searchsorted(fpr, target_fpr, side="right") - 1])


def detection_metrics(y_true: Sequence[int], scores: Sequence[float],
                      predictions: Sequence[bool]) -> Dict[str, float | int]:
    """Compute binary detection metrics; PR-AUC is average precision.

    ROC-AUC and PR-AUC are undefined for a one-class slice and are returned as
    ``nan`` rather than fabricating a value.  Confusion counts always use the
    explicit ``[0, 1]`` label order.
    """
    y = np.asarray(y_true, dtype=np.int8).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    p = np.asarray(predictions, dtype=bool).reshape(-1)
    if not (len(y) == len(s) == len(p)):
        raise ValueError("y_true, scores, and predictions must have the same length")
    if len(y) == 0:
        raise ValueError("cannot evaluate an empty test slice")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only binary labels 0/1")
    if not np.isfinite(s).all():
        raise ValueError("anomaly scores must be finite")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y, s)) if two_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, s)) if two_classes else float("nan"),
        # Prevalence-aware companions: PR-AUC of a random scorer equals the attack prevalence, so the
        # normalised lift (0 = random, 1 = perfect) is comparable across clients/slices; TPR@FPR does not
        # depend on prevalence at all.
        "prevalence": float(y.mean()),
        "pr_auc_lift": (float((average_precision_score(y, s) - y.mean()) / (1.0 - y.mean()))
                        if two_classes else float("nan")),
        "tpr_at_1pct_fpr": tpr_at_fpr(y, s, 0.01),
        "tpr_at_5pct_fpr": tpr_at_fpr(y, s, 0.05),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# Compatibility alias: the Phase-3 module exposes the same function name.
compute_detection_metrics = detection_metrics


def macro_average(per_client: Mapping[str, Mapping[str, Any]]) -> Dict[str, float]:
    """Unweighted macro mean of client-level rates (not a pooled/micro score)."""
    out: Dict[str, float] = {}
    for key in RATE_METRICS:
        values = []
        for metrics in per_client.values():
            value = metrics.get(key)
            if value is not None:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    values.append(number)
        out[key] = float(np.mean(values)) if values else float("nan")
    return out


def pooled_confusion_counts(per_client: Mapping[str, Mapping[str, Any]]) -> Dict[str, int]:
    """Sum confusion counts across clients; kept separate from macro-averaged rates."""
    return {key: int(sum(int(m.get(key, 0) or 0) for m in per_client.values()))
            for key in COUNT_METRICS}


def per_attack_family_metrics(y_true: Sequence[int], scores: Sequence[float],
                              predictions: Sequence[bool], attack_categories: Sequence[str],
                              families: Sequence[str] = ATTACK_FAMILIES) -> Dict[str, Dict[str, Any]]:
    """Evaluate each family against Normal rows in the same test split.

    The slice for family F is ``Normal ∪ F``.  This gives a meaningful family-specific
    false-positive denominator while avoiding contamination by other attack families.
    """
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    p = np.asarray(predictions, dtype=bool)
    cats = np.asarray(attack_categories, dtype=str)
    if not (len(y) == len(s) == len(p) == len(cats)):
        raise ValueError("test labels, scores, predictions, and categories must align")
    out: Dict[str, Dict[str, Any]] = {}
    for family in families:
        mask = (cats == config.NORMAL) | (cats == family)
        n_attack = int(np.sum(cats == family))
        n_normal = int(np.sum(cats == config.NORMAL))
        if not mask.any() or n_attack == 0:
            out[family] = {"status": "no_samples", "n_attack": n_attack, "n_normal": n_normal,
                           **{k: float("nan") for k in RATE_METRICS},
                           **{k: 0 for k in COUNT_METRICS}}
            continue
        out[family] = {"status": "ok", "n_attack": n_attack, "n_normal": n_normal,
                       **detection_metrics(y[mask], s[mask], p[mask])}
    return out


def _sync_device(device: Any = None) -> None:
    """Synchronize CUDA around wall-clock inference timing when relevant."""
    try:
        import torch
        if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except Exception:
        # Timing should remain usable for CPU-only and lightweight test doubles.
        return


def measure_latency(predict_fn: Callable[[np.ndarray], Any], X: np.ndarray, *,
                    batch_size: int = 512, repeats: int = 5, warmup: int = 1,
                    device: Any = None) -> Dict[str, float | int]:
    """Measure one representative inference batch and report ms/batch and ms/flow.

    Median wall-clock latency is used (less sensitive to a single scheduler pause).
    The batch is drawn from X only; no labels are accepted by this API.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D feature matrix")
    if len(X) == 0:
        return {"batch_size": 0, "latency_ms_per_batch": float("nan"),
                "latency_ms_per_flow": float("nan"), "repeats": int(max(1, repeats))}
    if batch_size <= 0 or repeats <= 0 or warmup < 0:
        raise ValueError("batch_size/repeats must be positive and warmup non-negative")
    batch = np.ascontiguousarray(X[:min(len(X), batch_size)], dtype=np.float32)
    for _ in range(warmup):
        predict_fn(batch)
    elapsed = []
    for _ in range(repeats):
        _sync_device(device)
        start = time.perf_counter()
        predict_fn(batch)
        _sync_device(device)
        elapsed.append(time.perf_counter() - start)
    ms = float(np.median(elapsed) * 1000.0)
    return {"batch_size": int(len(batch)), "latency_ms_per_batch": ms,
            "latency_ms_per_flow": ms / len(batch), "repeats": int(repeats)}


def measure_detector_latency(model: Any, detector: Any, X: np.ndarray, *,
                             device: Any = None, batch_size: int = 512,
                             repeats: int = 5, warmup: int = 1) -> Dict[str, Dict[str, float | int]]:
    """Time the AE reconstruction stage, latent+winning-detector stage, and full hybrid path."""
    from models.autoencoder import extract_latents, get_device, reconstruction_errors

    dev = get_device(str(device) if device is not None else None)
    model = model.to(dev).eval()

    def ae_fn(batch: np.ndarray):
        return reconstruction_errors(model, batch, dev)

    def cluster_fn(batch: np.ndarray):
        latent = extract_latents(model, batch, dev)
        return detector.predict(latent)

    def hybrid_fn(batch: np.ndarray):
        # Mirror HybridAnomalyScorer.score_arrays without reading labels.
        reconstruction_errors(model, batch, dev)
        latent = extract_latents(model, batch, dev)
        return detector.predict(latent)

    return {
        "autoencoder": measure_latency(ae_fn, X, batch_size=batch_size, repeats=repeats, warmup=warmup, device=dev),
        "winning_clustering_detector": measure_latency(cluster_fn, X, batch_size=batch_size,
                                                         repeats=repeats, warmup=warmup, device=dev),
        "combined": measure_latency(hybrid_fn, X, batch_size=batch_size, repeats=repeats,
                                     warmup=warmup, device=dev),
    }


def _load_feature_schema(schema_path: Optional[Path]) -> dict:
    path = Path(schema_path) if schema_path else config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_client_test_split(client_id: str, predictor: Callable[[np.ndarray], Mapping[str, Any] | tuple], *,
                               clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                               clip: Optional[float] = config.SCALED_CLIP,
                               families: Sequence[str] = ATTACK_FAMILIES) -> Dict[str, Any]:
    """Run a prediction-first evaluation on exactly one client's isolated test.parquet.

    ``predictor`` receives only float32 feature columns and must return either
    ``{"scores": ..., "predictions": ...}`` or ``(scores, predictions)``.
    Ground-truth labels and attack-family metadata are read only after prediction.
    """
    name = str(client_id)
    if not name.startswith("client_"):
        name = f"client_{int(name)}"
    root = Path(clients_dir or config.CLIENTS_DIR)
    test_path = root / name / "test.parquet"
    schema = _load_feature_schema(schema_path)
    feature_names = list(schema["features"])
    # Read feature columns only. Ground truth is not loaded into memory before prediction.
    frame = pd.read_parquet(test_path, columns=feature_names)
    missing = [c for c in feature_names if c not in frame.columns]
    if missing:
        raise ValueError(f"{name}/test.parquet is missing feature columns: {missing[:5]}")
    X = frame[feature_names].to_numpy(dtype=np.float32)
    if clip is not None:
        X = np.clip(X, -float(clip), float(clip))
    if not np.isfinite(X).all():
        raise ValueError(f"{name}/test.parquet contains non-finite feature values")
    X = np.ascontiguousarray(X, dtype=np.float32)

    # Important: do not access frame[y] or frame[attack_category] until predictor returns.
    predicted = predictor(X)
    if isinstance(predicted, Mapping):
        scores = predicted.get("scores", predicted.get("anomaly_scores"))
        flags = predicted.get("predictions", predicted.get("is_anomaly"))
    else:
        scores, flags = predicted

    # Ground truth is fetched only after the predictor has completed.
    labels = pd.read_parquet(test_path, columns=[config.Y_COL, config.ATTACK_CAT_COL])
    y = labels[config.Y_COL].to_numpy(dtype=np.int8)
    categories = labels[config.ATTACK_CAT_COL].astype(str).to_numpy()
    main = detection_metrics(y, scores, flags)
    return {"client": name, "n_test": int(len(X)), "metrics": main,
            "per_attack_family": per_attack_family_metrics(y, scores, flags, categories, families)}


def communication_cost(history: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Normalize Phase-4/5 round history into upload/download bytes and decimal MB."""
    history = history or {}
    raw = history.get("communication_bytes") or {}
    if not raw and history.get("rounds"):
        raw = {key: sum(int((r.get("bytes") or {}).get(key, 0) or 0) for r in history["rounds"])
               for key in ("down_fit", "up_fit", "down_eval")}
    upload = int(raw.get("up_fit", raw.get("upload_bytes", 0)) or 0)
    download = int(raw.get("down_fit", 0) or 0) + int(raw.get("down_eval", 0) or 0)
    protocol = int(sum(int((r.get("secagg") or {}).get("protocol_bytes", 0) or 0)
                       for r in history.get("rounds", [])))
    payload_total = upload + download
    # RoundRecorder's total covers model payloads; SecAgg+ protocol overhead is
    # logged separately per round and is included here exactly once.
    total = payload_total + protocol
    if not history.get("rounds") and not payload_total:
        total = int(raw.get("total", 0) or 0)
    return {"upload_bytes": upload, "download_bytes": download,
            "payload_total_bytes": payload_total, "protocol_bytes": protocol, "total_bytes": total,
            "upload_mb": upload / 1_000_000.0, "download_mb": download / 1_000_000.0,
            "payload_total_mb": payload_total / 1_000_000.0, "protocol_mb": protocol / 1_000_000.0,
            "total_mb": total / 1_000_000.0,
            "rounds": int(len(history.get("rounds", [])))}


def training_time_seconds(history: Optional[Mapping[str, Any]] = None,
                          local_results: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    """Extract wall-clock training times without confusing cumulative and per-round values."""
    out: Dict[str, float] = {}
    rounds = (history or {}).get("rounds", [])
    elapsed = [float(r["elapsed_s"]) for r in rounds if r.get("elapsed_s") is not None]
    if elapsed:
        # RoundRecorder.elapsed_s is measured from the run's t0, hence last = wall time.
        out["federated_wall_seconds"] = max(elapsed)
    clients = (local_results or {}).get("clients", {})
    local_seconds = []
    for row in clients.values():
        value = (row.get("autoencoder") or {}).get("train_seconds")
        if value is not None and math.isfinite(float(value)):
            local_seconds.append(float(value))
    if local_seconds:
        out["local_training_seconds_sum"] = float(sum(local_seconds))
        out["local_training_seconds_mean"] = float(np.mean(local_seconds))
    return out


def privacy_budget(history: Optional[Mapping[str, Any]] = None,
                   privacy_report: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return each client's final cumulative (epsilon, delta), plus max epsilon/delta."""
    per_client: Dict[str, Dict[str, float]] = {}
    if privacy_report:
        for cid, rows in privacy_report.items():
            if rows:
                last = max(rows, key=lambda r: int(r.get("round", 0)))
                per_client[cid] = {"epsilon": float(last["epsilon"]), "delta": float(last["delta"])}
    if not per_client and history:
        for rnd in history.get("rounds", []):
            clients = ((rnd.get("fit") or {}).get("clients") or {})
            for cid, row in clients.items():
                if row.get("epsilon") is not None and row.get("delta") is not None:
                    per_client[cid] = {"epsilon": float(row["epsilon"]), "delta": float(row["delta"])}
    return {"per_client": per_client,
            "max_epsilon": max((v["epsilon"] for v in per_client.values()), default=None),
            "max_delta": max((v["delta"] for v in per_client.values()), default=None),
            "available": bool(per_client)}
