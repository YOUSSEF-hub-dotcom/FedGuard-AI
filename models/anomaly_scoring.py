"""Clustering benchmark, automatic winner selection and the Hybrid Anomaly Scorer (Phase 3)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

import config
from models.calibration import fpr_calibration_scale
from models.autoencoder import NetworkAutoencoder, extract_latents, get_device, load_checkpoint, reconstruction_errors
from models.clustering_base import ClusterAnomalyDetector
from models.dbscan_detector import DBSCANAnomalyDetector
from models.hdbscan_detector import HDBSCANAnomalyDetector
from models.kmeans_detector import KMeansAnomalyDetector

DETECTOR_FACTORIES: Dict[str, Callable[..., ClusterAnomalyDetector]] = {
    "kmeans": KMeansAnomalyDetector, "dbscan": DBSCANAnomalyDetector, "hdbscan": HDBSCANAnomalyDetector,
}
SEVERITY_RULES = {"HIGH": "reconstruction_error > tau_rec AND cluster_anomaly",
                  "MEDIUM": "reconstruction_error > tau_rec XOR cluster_anomaly", "NORMAL": "neither"}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def detection_metrics(y_true: np.ndarray, scores: np.ndarray, flags: np.ndarray) -> Dict[str, float]:
    """Precision / Recall / F1 / FPR for ``flags`` plus threshold-free PR-AUC / ROC-AUC for ``scores``."""
    y_true, flags = np.asarray(y_true).astype(int), np.asarray(flags).astype(bool)
    p, r, f1, _ = precision_recall_fscore_support(y_true, flags, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, flags, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {"precision": float(p), "recall": float(r), "f1": float(f1), "fpr": float(fp / max(fp + tn, 1)),
            "pr_auc": float(average_precision_score(y_true, scores)) if both else float("nan"),
            "roc_auc": float(roc_auc_score(y_true, scores)) if both else float("nan"),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def evaluate_detector(det: ClusterAnomalyDetector, Z: np.ndarray, y: np.ndarray, repeats: int = 3) -> Dict[str, float]:
    """Metrics + inference latency (ms per 1000 flows and ms for the whole batch; best of ``repeats``)."""
    best = float("inf")
    for _ in range(max(1, repeats)):
        t = time.perf_counter()
        _, scores, flags = det.predict(Z)
        best = min(best, time.perf_counter() - t)
    m = detection_metrics(y, scores, flags)
    m["latency_ms_batch"] = best * 1e3
    m["latency_ms_per_1k"] = best * 1e3 / max(len(Z), 1) * 1000.0
    m["threshold"] = float(det.threshold)
    m["flag_rate"] = float(np.mean(flags))
    return m


# --------------------------------------------------------------------------- #
# Benchmark + selection
# --------------------------------------------------------------------------- #
def benchmark_detectors(Z_train: np.ndarray, Z_val: np.ndarray, y_val: np.ndarray,
                        names: Sequence[str] = config.CLUSTER_DETECTORS,
                        calib_percentile: float = config.CLUSTER_CALIB_PERCENTILE,
                        detector_kwargs: Optional[Dict[str, dict]] = None):
    """Fit + calibrate (on val Normal only) + evaluate each detector on val.

    Returns ``(fitted_detectors, results)``; ``results[name]`` holds the metric dict + fit time.
    """
    detector_kwargs = detector_kwargs or {}
    dets, results = {}, {}
    Zv_normal = Z_val[np.asarray(y_val) == 0]
    for name in names:
        t = time.perf_counter()
        det = DETECTOR_FACTORIES[name](**detector_kwargs.get(name, {})).fit(Z_train)
        fit_s = time.perf_counter() - t
        det.calibrate(Zv_normal, calib_percentile)
        res = evaluate_detector(det, Z_val, y_val)
        res["fit_seconds"] = fit_s
        res["train_noise_fraction"] = float(getattr(det, "train_noise_fraction_", float("nan")))
        dets[name], results[name] = det, res
    return dets, results


def select_best_detector(results: Dict[str, Dict[str, float]], metric: str = config.SELECTION_METRIC) -> str:
    """Highest ``metric`` wins ("f1" or "pr_auc"); the other metric breaks ties, then lowest FPR."""
    if metric not in ("f1", "pr_auc"):
        raise ValueError("metric must be 'f1' or 'pr_auc'")
    other = "pr_auc" if metric == "f1" else "f1"

    def key(n: str):
        r = results[n]
        nz = lambda v: -1.0 if v is None or np.isnan(v) else v          # NaN never wins
        return (round(nz(r[metric]), 6), round(nz(r[other]), 6), -r.get("fpr", 0.0))

    return max(results, key=key)


def comparison_table_md(per_client: Dict[str, Dict[str, Dict[str, float]]], winners: Dict[str, str],
                        title: str = "Validation") -> str:
    cols = [("precision", "Prec"), ("recall", "Rec"), ("f1", "F1"), ("pr_auc", "PR-AUC"), ("fpr", "FPR"),
            ("latency_ms_per_1k", "Latency ms/1k")]
    lines = [f"### {title}", "", "| Client | Detector | " + " | ".join(c[1] for c in cols) + " | Winner |",
             "|---|---|" + "---:|" * len(cols) + ":---:|"]
    for client, res in per_client.items():
        for name, m in res.items():
            lines.append(f"| {client} | {name} | " + " | ".join(f"{m[k]:.4f}" for k, _ in cols)
                         + f" | {'**yes**' if winners.get(client) == name else ''} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Hybrid scorer
# --------------------------------------------------------------------------- #
class HybridAnomalyScorer:
    """Fuses reconstruction error with the winning cluster detector.

    HIGH   = E(x) > tau_rec AND cluster anomaly      MEDIUM = exactly one of the two      NORMAL = neither
    """

    VERSION = "1.0.0"

    def __init__(self, model: NetworkAutoencoder, detector: ClusterAnomalyDetector, tau_rec: float,
                 device: Optional[str] = None, client_id: Optional[str] = None):
        self.device = get_device(device)
        self.model = model.to(self.device).eval()
        self.detector, self.tau_rec, self.client_id = detector, float(tau_rec), client_id

    def calibrate_tau(self, X_val_normal: np.ndarray, percentile: float = config.REC_CALIB_PERCENTILE) -> float:
        self.tau_rec = float(np.percentile(reconstruction_errors(self.model, X_val_normal, self.device), percentile))
        return self.tau_rec

    def score_arrays(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        X = np.ascontiguousarray(X, dtype=np.float32)
        rec = reconstruction_errors(self.model, X, self.device)
        labels, cscore, cflag = self.detector.predict(extract_latents(self.model, X, self.device))
        rflag = rec > self.tau_rec
        high, medium = rflag & cflag, rflag ^ cflag
        severity = np.where(high, "HIGH", np.where(medium, "MEDIUM", "NORMAL"))
        hybrid = np.maximum(rec / max(self.tau_rec, 1e-12), cscore / max(self.detector.threshold, 1e-12))
        return {"anomaly_score": rec, "rec_anomaly": rflag, "cluster_label": labels, "cluster_score": cscore,
                "cluster_anomaly": cflag, "is_anomaly": high | medium, "severity": severity,
                "hybrid_score": hybrid.astype(np.float32)}

    def score(self, X: np.ndarray) -> List[dict]:
        """Per-flow dicts: contract keys (``anomaly_score``, ``is_anomaly``, ``threshold``) + hybrid details."""
        a = self.score_arrays(X)
        return [{"anomaly_score": float(a["anomaly_score"][i]), "is_anomaly": bool(a["is_anomaly"][i]),
                 "threshold": self.tau_rec, "severity": str(a["severity"][i]),
                 "reconstruction_anomaly": bool(a["rec_anomaly"][i]), "cluster_anomaly": bool(a["cluster_anomaly"][i]),
                 "cluster_label": int(a["cluster_label"][i]), "cluster_score": float(a["cluster_score"][i]),
                 "hybrid_score": float(a["hybrid_score"][i])} for i in range(len(X))]

    def calibrate_target_fpr(self, X_val_normal: np.ndarray, target_fpr: float = config.TARGET_FPR) -> float:
        """Rescale ``tau_rec`` and the detector threshold together so the OR rule flags ``target_fpr`` of val-Normal.

        Call AFTER ``calibrate_tau`` and the detector calibration. Uses validation-Normal data only
        (label-free). Returns the scale factor that was applied (1.0 = unchanged).
        """
        scale = fpr_calibration_scale(self.score_arrays(X_val_normal)["hybrid_score"], target_fpr)
        self.tau_rec = float(self.tau_rec) * scale
        self.detector.threshold = float(self.detector.threshold) * scale
        self.target_fpr, self.fpr_scale = float(target_fpr), scale
        return scale

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Hybrid (MEDIUM+), HIGH-only, reconstruction-only and cluster-only metrics."""
        a = self.score_arrays(X)
        return {"hybrid": detection_metrics(y, a["hybrid_score"], a["is_anomaly"]),
                "high_only": detection_metrics(y, a["hybrid_score"], a["severity"] == "HIGH"),
                "reconstruction_only": detection_metrics(y, a["anomaly_score"], a["rec_anomaly"]),
                "cluster_only": detection_metrics(y, a["cluster_score"], a["cluster_anomaly"]),
                "severity_counts": {s: int((a["severity"] == s).sum()) for s in ("NORMAL", "MEDIUM", "HIGH")}}

    # --- persistence ------------------------------------------------------ #
    def save_config(self, out_dir: Path, model_path: str = "autoencoder.pt", detector_file: Optional[str] = None,
                    extra: Optional[dict] = None) -> Path:
        out_dir = Path(out_dir)
        cfg = {"client_id": self.client_id, "version": self.VERSION, "model_path": model_path,
               "n_features": self.model.input_dim, "latent_dim": self.model.latent_dim,
               "score": "reconstruction_mse", "tau_rec": self.tau_rec,
               "tau_rec_percentile": config.REC_CALIB_PERCENTILE, "cluster_detector": self.detector.name,
               "cluster_detector_file": detector_file or f"{self.detector.name}.joblib",
               "cluster_threshold": float(self.detector.threshold), "severity_rules": SEVERITY_RULES,
               "dtype": "float32"}
        if getattr(self, "target_fpr", None) is not None:
            cfg.update({"target_fpr": self.target_fpr, "fpr_scale": self.fpr_scale})
        cfg.update(extra or {})
        path = out_dir / "scorer_config.json"
        path.write_text(json.dumps(cfg, indent=2))
        return path

    @classmethod
    def load(cls, artifact_dir: Path, device: Optional[str] = None) -> "HybridAnomalyScorer":
        d = Path(artifact_dir)
        cfg = json.loads((d / "scorer_config.json").read_text())
        model = load_checkpoint(d / cfg["model_path"], device)
        det = joblib.load(d / cfg["cluster_detector_file"])
        det.threshold = cfg["cluster_threshold"]
        return cls(model, det, cfg["tau_rec"], device, cfg.get("client_id"))
