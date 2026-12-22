"""Prometheus metrics + rolling-window drift monitoring for the inference API.

``RuntimeMonitor.observe`` is called by ``InferenceService.predict`` after every scored batch and never raises into the
request path. Only the scaled feature rows and the scores are kept (in memory, bounded), never raw payloads.

Reading the metrics (deployment has no labels):
* ``fedguard_flag_rate`` is the share of recent flows flagged. The detector is calibrated to flag ``target_flag_rate``
  (5 %) of NORMAL traffic, so a rate far above it means either attacks or a shifted environment - it is NOT an FPR.
* ``fedguard_feature_psi*`` compares the recent scaled inputs with the training reference. It tells you the INPUTS changed,
  not why: in the replay demo (``python -m monitoring.simulate``) another site's normal traffic gave PSI 0.28 and an attack
  mix gave PSI 0.24, so PSI cannot separate "new environment" from "attack". Look at WHICH features drifted
  (``fedguard_feature_psi{feature=...}``) and confirm with a trusted Normal sample from the site before recalibrating.
"""
from __future__ import annotations

import logging
import threading
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

import config
from monitoring.drift import PSI_SIGNIFICANT, REFERENCE_NAME, drift_scores, load_reference, summarise_drift

logger = logging.getLogger("fedguard.monitoring")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class RuntimeMonitor:
    def __init__(self, features: Sequence[str], artifacts_dir: Path, *, window: int = 2000, min_window: int = 500,
                 target_flag_rate: float = config.TARGET_FPR, registry: Any = None):
        from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
        self.features = list(features)
        self.artifacts_dir = Path(artifacts_dir)
        self.window, self.min_window = int(window), int(min_window)
        self.registry = registry or CollectorRegistry()
        self.content_type = CONTENT_TYPE_LATEST
        self._generate = generate_latest
        r = self.registry
        self.flows = Counter("fedguard_flows_scored_total", "Flows scored", ["client"], registry=r)
        self.flagged = Counter("fedguard_flows_flagged_total", "Flows flagged, by severity", ["client", "severity"], registry=r)
        self.errors = Counter("fedguard_predict_errors_total", "Failed predict requests", ["kind"], registry=r)
        self.latency = Histogram("fedguard_predict_latency_seconds", "Scoring latency per request", buckets=LATENCY_BUCKETS, registry=r)
        self.flag_rate = Gauge("fedguard_flag_rate", "Share of flows flagged in the rolling window", ["client"], registry=r)
        self.target = Gauge("fedguard_target_flag_rate", "Share of NORMAL flows the detector is calibrated to flag", registry=r)
        self.score_p95 = Gauge("fedguard_hybrid_score_p95", "95th percentile of the hybrid score in the rolling window", ["client"], registry=r)
        self.window_flows = Gauge("fedguard_window_flows", "Flows currently in the rolling window", ["client"], registry=r)
        self.psi = Gauge("fedguard_feature_psi", "PSI of a scaled input feature vs the training reference", ["client", "feature"], registry=r)
        self.psi_max = Gauge("fedguard_feature_psi_max", "Maximum feature PSI in the rolling window", ["client"], registry=r)
        self.drifted = Gauge("fedguard_features_drifted", f"Features with PSI >= {PSI_SIGNIFICANT}", ["client"], registry=r)
        self.ref_loaded = Gauge("fedguard_drift_reference_loaded", "1 if a drift reference exists for the client", ["client"], registry=r)
        self.target.set(float(target_flag_rate))
        self._lock = threading.Lock()
        self._rows: dict[str, deque] = {}
        self._flags: dict[str, deque] = {}
        self._scores: dict[str, deque] = {}
        self._counts: dict[str, int] = {}
        self._reference: dict[str, Optional[dict]] = {}

    # ------------------------------------------------------------------ public
    def record_error(self, kind: str) -> None:
        self.errors.labels(kind=kind).inc()

    def render(self) -> bytes:
        return self._generate(self.registry)

    def observe(self, client: str, X: np.ndarray, output: Mapping[str, Any], latency_ms: float) -> None:
        X = np.asarray(X, dtype=np.float32)
        severity = np.asarray(output["severity"]).astype(str)
        flagged = np.asarray(output["is_anomaly"], dtype=bool)
        self.flows.labels(client=client).inc(len(X))
        for level in ("MEDIUM", "HIGH"):
            n = int((severity == level).sum())
            if n:
                self.flagged.labels(client=client, severity=level).inc(n)
        self.latency.observe(float(latency_ms) / 1000.0)
        with self._lock:
            rows = self._rows.setdefault(client, deque())
            flags = self._flags.setdefault(client, deque())
            scores = self._scores.setdefault(client, deque())
            rows.append(X); flags.append(flagged); scores.append(np.asarray(output["hybrid_score"], dtype=np.float64))
            self._counts[client] = self._counts.get(client, 0) + len(X)
            while self._counts[client] - len(rows[0]) >= self.window and len(rows) > 1:   # drop oldest whole batches
                self._counts[client] -= len(rows[0])
                rows.popleft(); flags.popleft(); scores.popleft()
            window_X, window_flags = np.concatenate(rows), np.concatenate(flags)
            window_scores = np.concatenate(scores)
        self.window_flows.labels(client=client).set(len(window_X))
        self.flag_rate.labels(client=client).set(float(window_flags.mean()))
        self.score_p95.labels(client=client).set(float(np.percentile(window_scores, 95)))
        if len(window_X) >= self.min_window:
            self._update_drift(client, window_X)

    # ------------------------------------------------------------------ drift
    def _reference_for(self, client: str) -> Optional[dict]:
        if client not in self._reference:
            self._reference[client] = load_reference(self.artifacts_dir / client / REFERENCE_NAME)
            self.ref_loaded.labels(client=client).set(1.0 if self._reference[client] else 0.0)
        return self._reference[client]

    def _update_drift(self, client: str, X: np.ndarray) -> None:
        reference = self._reference_for(client)
        if reference is None or X.shape[1] != len(self.features):
            return
        scores = drift_scores(reference, X, self.features)
        summary = summarise_drift(scores)
        for name, value in scores.items():
            self.psi.labels(client=client, feature=name).set(value)
        self.psi_max.labels(client=client).set(summary["psi_max"])
        self.drifted.labels(client=client).set(summary["n_significant"])
