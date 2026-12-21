"""Client-isolated inference, traffic replay, artifact loading and dashboard read models.

Only this backend service reads client parquet files. Test labels are never loaded for
traffic replay: the parquet reader requests the ordered feature columns only.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import torch

import config
from models.anomaly_scoring import HybridAnomalyScorer
from models.autoencoder import NetworkAutoencoder, get_device, load_checkpoint, reconstruction_errors
from models.kmeans_detector import KMeansAnomalyDetector

logger = logging.getLogger("fedguard.backend.inference")


class AlertStore:
    """Thread-safe bounded alert/prediction ring buffer with optional JSON persistence."""

    def __init__(self, maxlen: int = 1_000, path: str | Path | None = None):
        self.maxlen = max(1, int(maxlen))
        self.path = Path(path) if path else None
        self._records: deque[dict[str, Any]] = deque(maxlen=self.maxlen)
        self._lock = threading.RLock()
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self._records.extend(item for item in loaded[-self.maxlen:] if isinstance(item, dict))
            except (OSError, ValueError):
                logger.warning("Could not load alert history from %s", self.path)

    def append_many(self, records: Iterable[dict[str, Any]]) -> None:
        with self._lock:
            self._records.extend(dict(row) for row in records)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text(json.dumps(list(self._records), indent=2, allow_nan=False), encoding="utf-8")
                tmp.replace(self.path)

    def list(self, *, limit: int = 100, client_id: str | None = None,
             anomalies_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            rows = list(self._records)
        if client_id:
            rows = [row for row in rows if row.get("client_id") == client_id]
        if anomalies_only:
            rows = [row for row in rows if row.get("is_anomaly")]
        return list(reversed(rows[-max(1, int(limit)):]))

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


class InferenceService:
    """Loads a separate local scorer/scaler per client and serves feature-only inference."""

    MODEL_VERSION = "1.0.0"

    def __init__(self, *, device: str | None = None, clients_dir: Path | None = None,
                 artifacts_dir: Path | None = None, fed_artifacts_dir: Path | None = None,
                 evaluation_dir: Path | None = None, schema_path: Path | None = None,
                 alerts: AlertStore | None = None):
        self.device = get_device(device or os.getenv("FEDGUARD_DEVICE", "auto"))
        self.clients_dir = Path(clients_dir or config.CLIENTS_DIR)
        self.artifacts_dir = Path(artifacts_dir or config.ARTIFACTS_DIR)
        self.fed_artifacts_dir = Path(fed_artifacts_dir or config.FED_ARTIFACTS_DIR)
        self.evaluation_dir = Path(evaluation_dir or config.EVALUATION_DIR)
        self.schema_path = Path(schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
        self.features = self._load_features()
        self.n_features = len(self.features)
        # Read the legacy single-scorer contract at service startup. Per-client Phase-3
        # scorer_config.json artifacts take precedence when present.
        self.legacy_scorer_config = self._load_legacy_scorer_config()
        alert_path = os.getenv("FEDGUARD_ALERT_LOG")
        self.alerts = alerts or AlertStore(path=alert_path)
        self._bundles: dict[str, dict[str, Any]] = {}
        self._bundle_lock = threading.RLock()

    def _load_features(self) -> list[str]:
        try:
            schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
            features = list(schema["features"])
            if int(schema.get("n_features", len(features))) != len(features):
                raise ValueError("feature schema n_features does not match feature list")
            return features
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Feature schema unavailable (%s); using 63-feature demo schema", exc)
            return [f"feature_{index}" for index in range(63)]

    def _load_legacy_scorer_config(self) -> dict[str, Any] | None:
        path = self.artifacts_dir / "scorer.json"
        if not path.exists():
            return None
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            configured_features = cfg.get("feature_names")
            if configured_features and list(configured_features) != self.features:
                logger.warning("Ignoring legacy scorer.json: feature order does not match feature_schema.json")
                return None
            if int(cfg.get("n_features", self.n_features)) != self.n_features:
                logger.warning("Ignoring legacy scorer.json: n_features does not match feature_schema.json")
                return None
            return cfg
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Could not read legacy scorer.json: %s", exc)
            return None

    @staticmethod
    def normalize_client_id(client_id: int | str) -> str:
        try:
            number = int(str(client_id).replace("client_", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError("client_id must be 1..5 or client_1..client_5") from exc
        if number not in range(1, config.NUM_CLIENTS + 1):
            raise ValueError("client_id must be between 1 and 5")
        return f"client_{number}"

    def _synthetic_normal(self, client_id: str, n: int = 512) -> np.ndarray:
        number = int(client_id.split("_")[-1])
        rng = np.random.default_rng(config.RANDOM_SEED + number)
        return rng.normal(0.0, 0.10, size=(n, self.n_features)).astype(np.float32)

    def _seeded_demo_scorer(self, client_id: str) -> HybridAnomalyScorer:
        number = int(client_id.split("_")[-1])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.RANDOM_SEED + number)
            model = NetworkAutoencoder(self.n_features)
        model = model.to(self.device).eval()
        normal = self._synthetic_normal(client_id)
        with torch.inference_mode():
            latent = model.encode(torch.as_tensor(normal, dtype=torch.float32, device=self.device)).cpu().numpy()
        detector = KMeansAnomalyDetector(n_clusters=4, minibatch=True, max_fit_samples=2_000,
                                         seed=config.RANDOM_SEED + number).fit(latent)
        detector.calibrate(latent, config.CLUSTER_CALIB_PERCENTILE)
        tau = float(np.percentile(reconstruction_errors(model, normal, self.device), config.REC_CALIB_PERCENTILE))
        return HybridAnomalyScorer(model, detector, tau, str(self.device), client_id)

    def _load_bundle(self, client_id: str) -> dict[str, Any]:
        local_dir = self.artifacts_dir / client_id
        scorer_cfg_path = local_dir / "scorer_config.json"
        scaler_path = self.clients_dir / client_id / "scaler.joblib"
        scaler = None
        if scaler_path.exists():
            try:
                scaler = joblib.load(scaler_path)
            except Exception as exc:  # corrupted/old sklearn artifact should not take down API boot
                logger.warning("%s scaler could not be loaded: %s", client_id, exc)

        scorer: HybridAnomalyScorer | None = None
        mode = "seeded_demo"
        version = self.MODEL_VERSION
        detector_name = "kmeans (seeded demo)"

        if scorer_cfg_path.exists():
            try:
                cfg = json.loads(scorer_cfg_path.read_text(encoding="utf-8"))
                scorer = HybridAnomalyScorer.load(local_dir, str(self.device))
                mode = "trained"
                version = str(cfg.get("version", self.MODEL_VERSION))
                detector_name = str(cfg.get("cluster_detector", "unknown"))
            except Exception as exc:
                logger.exception("Local scorer artifact for %s is not loadable; using fallback: %s", client_id, exc)

        if scorer is None and self.legacy_scorer_config is not None:
            try:
                legacy_cfg = self.legacy_scorer_config
                configured_path = Path(legacy_cfg["model_path"])
                model_path = configured_path if configured_path.is_absolute() else config.BASE_DIR / configured_path
                model = load_checkpoint(model_path, str(self.device))
                normal = self._synthetic_normal(client_id)
                with torch.inference_mode():
                    latent = model.encode(torch.as_tensor(normal, dtype=torch.float32, device=self.device)).cpu().numpy()
                detector = KMeansAnomalyDetector(n_clusters=4, seed=config.RANDOM_SEED + int(client_id[-1])).fit(latent)
                detector.calibrate(latent, config.CLUSTER_CALIB_PERCENTILE)
                fallback_tau = float(np.percentile(reconstruction_errors(model, normal, self.device), config.REC_CALIB_PERCENTILE))
                tau = float(legacy_cfg.get("threshold", legacy_cfg.get("tau_rec", fallback_tau)))
                scorer = HybridAnomalyScorer(model, detector, tau, str(self.device), client_id)
                mode = "global_fallback"
                version = str(legacy_cfg.get("version", self.MODEL_VERSION))
                detector_name = "kmeans (legacy scorer.json fallback)"
            except Exception as exc:
                logger.warning("Legacy scorer.json could not be used for %s: %s", client_id, exc)

        if scorer is None:
            # Prefer a federated global AE when present, but keep the detector local to this
            # client. The fallback detector is fitted on deterministic synthetic Normal rows.
            model_path = local_dir / "autoencoder.pt"
            model_source = "local"
            if not model_path.exists():
                global_path = self.fed_artifacts_dir / "global_autoencoder.pt"
                if global_path.exists():
                    model_path, model_source = global_path, "global"
            if model_path.exists():
                try:
                    model = load_checkpoint(model_path, str(self.device))
                    normal = self._synthetic_normal(client_id)
                    with torch.inference_mode():
                        latent = model.encode(torch.as_tensor(normal, dtype=torch.float32, device=self.device)).cpu().numpy()
                    detector = KMeansAnomalyDetector(n_clusters=4, seed=config.RANDOM_SEED + int(client_id[-1])).fit(latent)
                    detector.calibrate(latent, config.CLUSTER_CALIB_PERCENTILE)
                    tau = float(np.percentile(reconstruction_errors(model, normal, self.device), config.REC_CALIB_PERCENTILE))
                    scorer = HybridAnomalyScorer(model, detector, tau, str(self.device), client_id)
                    mode = "partial_fallback" if model_source == "local" else "global_fallback"
                    version = f"{self.MODEL_VERSION}-{model_source}-fallback"
                    detector_name = "kmeans (fallback; client-local calibration)"
                except Exception as exc:
                    logger.warning("Could not load %s model for %s: %s", model_source, client_id, exc)

        if scorer is None:
            scorer = self._seeded_demo_scorer(client_id)
        return {"scorer": scorer, "scaler": scaler, "artifact_mode": mode,
                "model_version": version, "detector_name": detector_name,
                "scaler_loaded": scaler is not None,
                "artifact_dir": str(local_dir)}

    def _bundle(self, client_id: int | str) -> tuple[str, dict[str, Any]]:
        name = self.normalize_client_id(client_id)
        with self._bundle_lock:
            if name not in self._bundles:
                self._bundles[name] = self._load_bundle(name)
            return name, self._bundles[name]

    def loaded_clients(self) -> list[str]:
        with self._bundle_lock:
            return sorted(self._bundles)

    def artifact_modes(self) -> dict[str, str]:
        with self._bundle_lock:
            return {cid: bundle["artifact_mode"] for cid, bundle in self._bundles.items()}

    def _prepare_matrix(self, client_id: str, flows: np.ndarray | list[list[float]], *, already_scaled: bool) -> np.ndarray:
        _, bundle = self._bundle(client_id)
        X = np.asarray(flows, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"flows must have shape (N, {self.n_features})")
        if not np.isfinite(X).all():
            raise ValueError("flows contain NaN or infinity")
        if not already_scaled and bundle["scaler"] is not None:
            X = bundle["scaler"].transform(X).astype(np.float32, copy=False)
        if config.SCALED_CLIP is not None:
            X = np.clip(X, -config.SCALED_CLIP, config.SCALED_CLIP)
        return np.ascontiguousarray(X, dtype=np.float32)

    def load_test_sample(self, client_id: int | str, sample_size: int) -> tuple[str, np.ndarray, str]:
        """Return feature-only rows from this client's test split, or deterministic demo flows."""
        name = self.normalize_client_id(client_id)
        parquet = self.clients_dir / name / "test.parquet"
        if parquet.exists():
            try:
                # Explicit columns list is the leakage boundary: y/attack_category are not read.
                frame = pd.read_parquet(parquet, columns=self.features)
                if len(frame):
                    count = min(int(sample_size), len(frame))
                    rng = np.random.default_rng(config.RANDOM_SEED + int(name[-1]))
                    positions = np.sort(rng.choice(len(frame), count, replace=False)) if count < len(frame) else np.arange(len(frame))
                    raw = frame.iloc[positions][self.features].to_numpy(dtype=np.float32)
                    return name, self._prepare_matrix(name, raw, already_scaled=True), "client_test_parquet"
            except Exception as exc:
                logger.warning("Test parquet unavailable for %s (%s); using synthetic replay", name, exc)
        rng = np.random.default_rng(config.RANDOM_SEED + 100 + int(name[-1]))
        demo = rng.normal(0.0, 0.10, size=(int(sample_size), self.n_features)).astype(np.float32)
        # Add a small deterministic tail to make the demo alert chart non-empty while keeping
        # values finite and within the feature-only contract.
        if len(demo) >= 8:
            demo[-max(1, len(demo) // 16):] += 1.5
        return name, self._prepare_matrix(name, demo, already_scaled=True), "synthetic_demo"

    def iter_test_batches(self, client_id: int | str, batch_size: int = 128,
                          max_batches: int | None = None):
        """Yield feature-only replay batches for one client.

        When PyArrow is available, Parquet row groups are streamed with a feature-column
        projection. The pandas fallback also requests feature columns only. If no usable
        parquet is present, deterministic synthetic 63-D batches are yielded for demos.
        """
        name = self.normalize_client_id(client_id)
        batch_size = max(1, int(batch_size))
        parquet_path = self.clients_dir / name / "test.parquet"
        if parquet_path.exists():
            try:
                import pyarrow.parquet as pq
                parquet_file = pq.ParquetFile(parquet_path)
                for index, record_batch in enumerate(parquet_file.iter_batches(
                        batch_size=batch_size, columns=self.features)):
                    frame = record_batch.to_pandas()
                    X = frame[self.features].to_numpy(dtype=np.float32)
                    yield self._prepare_matrix(name, X, already_scaled=True), "client_test_parquet"
                    if max_batches is not None and index + 1 >= max_batches:
                        return
                return
            except ImportError:
                try:
                    frame = pd.read_parquet(parquet_path, columns=self.features)
                    for index, start in enumerate(range(0, len(frame), batch_size)):
                        X = frame.iloc[start:start + batch_size][self.features].to_numpy(dtype=np.float32)
                        yield self._prepare_matrix(name, X, already_scaled=True), "client_test_parquet"
                        if max_batches is not None and index + 1 >= max_batches:
                            return
                    return
                except Exception as exc:
                    logger.warning("Could not stream %s test parquet (%s); using synthetic replay", name, exc)
            except Exception as exc:
                logger.warning("Could not stream %s test parquet (%s); using synthetic replay", name, exc)

        rng = np.random.default_rng(config.RANDOM_SEED + 100 + int(name[-1]))
        count = max_batches if max_batches is not None else 1
        for batch_index in range(max(1, int(count))):
            demo = rng.normal(0.0, 0.10, size=(batch_size, self.n_features)).astype(np.float32)
            if len(demo) >= 8:
                demo[-max(1, len(demo) // 16):] += 1.5
            yield self._prepare_matrix(name, demo, already_scaled=True), "synthetic_demo"

    def predict(self, client_id: int | str, flows: np.ndarray | list[list[float]], *,
                already_scaled: bool = False) -> dict[str, Any]:
        name, bundle = self._bundle(client_id)
        X = self._prepare_matrix(name, flows, already_scaled=already_scaled)
        if len(X) == 0:
            raise ValueError("at least one flow is required")
        scorer: HybridAnomalyScorer = bundle["scorer"]
        start = time.perf_counter()
        output = scorer.score_arrays(X)
        latency_ms = (time.perf_counter() - start) * 1000.0
        predictions = []
        now = datetime.now(timezone.utc).isoformat()
        for index in range(len(X)):
            row = {
                "flow_index": index,
                "reconstruction_error": float(output["anomaly_score"][index]),
                "cluster_label": int(output["cluster_label"][index]),
                "cluster_anomaly_score": float(output["cluster_score"][index]),
                "combined_score": float(output["hybrid_score"][index]),
                "is_anomaly": bool(output["is_anomaly"][index]),
                "severity": str(output["severity"][index]),
            }
            predictions.append(row)
        alert_rows = [{
            "timestamp": now, "client_id": name, "flow_index": row["flow_index"],
            "is_anomaly": row["is_anomaly"], "severity": row["severity"],
            "reconstruction_error": row["reconstruction_error"], "combined_score": row["combined_score"],
            "model_version": bundle["model_version"],
        } for row in predictions]
        self.alerts.append_many(alert_rows)
        rec = output["anomaly_score"]
        severity_counts = {severity: int(np.sum(output["severity"] == severity))
                           for severity in ("NORMAL", "MEDIUM", "HIGH")}
        monitor = getattr(self, "monitor", None)
        if monitor is not None:
            try:
                monitor.observe(name, X, output, latency_ms)
            except Exception:               # monitoring must never break inference
                logger.exception("monitoring hook failed")
        return {
            "client_id": name, "model_version": bundle["model_version"],
            "artifact_mode": bundle["artifact_mode"], "predictions": predictions,
            "total_flows": int(len(X)), "suspicious_flows": int(np.sum(output["is_anomaly"])),
            "high_severity_alerts": severity_counts["HIGH"], "severity_counts": severity_counts,
            "reconstruction_threshold": float(scorer.tau_rec),
            "reconstruction_error_mean": float(np.mean(rec)),
            "reconstruction_error_p95": float(np.percentile(rec, 95)),
            "latency_ms": float(latency_ms), "latency_ms_per_flow": float(latency_ms / max(len(X), 1)),
        }

    def score_named_flows(self, client_id: str, flows: list[dict[str, float]]) -> dict[str, Any]:
        name = self.normalize_client_id(client_id)
        expected = set(self.features)
        rows: list[list[float]] = []
        for index, flow in enumerate(flows):
            keys = set(flow)
            missing, extra = expected - keys, keys - expected
            if missing or extra:
                raise ValueError(f"flow {index} feature mismatch; missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")
            rows.append([float(flow[feature]) for feature in self.features])
        result = self.predict(name, np.asarray(rows, dtype=np.float32), already_scaled=False)
        bundle = self._bundle(name)[1]
        threshold = float(bundle["scorer"].tau_rec)
        return {"results": [{"anomaly_score": row["reconstruction_error"],
                             "is_anomaly": bool(row["reconstruction_error"] > threshold), "threshold": threshold}
                            for row in result["predictions"]],
                "model_version": result["model_version"]}

    # ------------------------------------------------------------------ read models
    def get_client_statuses(self) -> list[dict[str, Any]]:
        local_path = self.evaluation_dir / "local_baseline_results.json"
        eval_path = self.evaluation_dir / "all_experiments.json"
        local_data: dict[str, Any] = {}
        eval_data: dict[str, Any] = {}
        try:
            local_data = json.loads(local_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        local_clients = local_data.get("clients", {})
        test_clients = eval_data.get("per_client_test", {})
        participation: dict[str, dict[str, str]] = {}
        for history_path in sorted(self.evaluation_dir.glob("fl_history_*.json")):
            history = self._read_json(history_path) or {}
            rounds = history.get("rounds", [])
            if not rounds:
                continue
            last_fit = (rounds[-1].get("fit", {}) or {}).get("clients", {}) or {}
            strategy_name = str(history.get("strategy", history_path.stem))
            for participant in last_fit:
                participation[participant] = {"status": "participated", "strategy": strategy_name}
        rows = []
        for cid, family in config.CLIENT_ATTACKS.items():
            stats_path = self.clients_dir / cid / "stats.json"
            stats = {}
            try:
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            splits = stats.get("splits", {})
            local = local_clients.get(cid, {})
            scorer_cfg = self.artifacts_dir / cid / "scorer_config.json"
            winner = local.get("winner")
            if scorer_cfg.exists():
                try:
                    winner = json.loads(scorer_cfg.read_text(encoding="utf-8")).get("cluster_detector", winner)
                except (OSError, ValueError):
                    pass
            with self._bundle_lock:
                loaded_bundle = self._bundles.get(cid)
            if loaded_bundle is not None:
                mode = loaded_bundle["artifact_mode"]
                winner = loaded_bundle.get("detector_name", winner)
            elif scorer_cfg.exists() and (self.artifacts_dir / cid / "autoencoder.pt").exists():
                mode = "trained"
            elif (self.artifacts_dir / cid / "autoencoder.pt").exists():
                mode = "partial_fallback"
            elif (self.fed_artifacts_dir / "global_autoencoder.pt").exists():
                mode = "global_fallback"
            else:
                mode = "seeded_demo"
            metrics = test_clients.get(cid, {}).get("metrics", {}) if isinstance(test_clients, dict) else {}
            if not metrics and local.get("hybrid_test"):
                metrics = local["hybrid_test"].get("hybrid", {})
            rows.append({
                "client_id": cid, "attack_profile": family,
                "status": "trained" if mode == "trained" else "demo fallback",
                "participation_status": participation.get(cid, {}).get("status", "not_recorded"),
                "last_seen_strategy": participation.get(cid, {}).get("strategy"),
                "artifact_mode": mode,
                "training_rows": splits.get("train", {}).get("n_rows"),
                "validation_rows": splits.get("val", {}).get("n_rows"),
                "test_rows": splits.get("test", {}).get("n_rows"),
                "winning_clustering_algorithm": winner,
                "local_detection_metrics": metrics or {},
            })
        return rows

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def get_federated_progress(self) -> dict[str, Any]:
        # Keep the ordinary FedAvg/FedProx comparison separate from the DP FedProx
        # privacy run. Never relabel a DP history as the non-DP FedProx baseline.
        result: dict[str, Any] = {"available": False, "strategies": {}}
        for strategy in ("fedavg", "fedprox"):
            path = self.evaluation_dir / f"fl_history_{strategy}.json"
            history = self._read_json(path) if path.exists() else None
            if history is None:
                result["strategies"][strategy] = {"available": False, "rounds": [], "source": None}
                continue
            result["strategies"][strategy] = {
                "available": True, "source": path.name,
                "config": history.get("config", {}), "rounds": history.get("rounds", []),
                "communication_bytes": history.get("communication_bytes", {}),
            }
            result["available"] = True
        return result

    def get_privacy_summary(self) -> dict[str, Any]:
        audit_path = self.evaluation_dir / "privacy_metrics.json"
        audit = self._read_json(audit_path) or {}
        checks = audit.get("checks", {})
        tls_files = [config.CERTS_DIR / config.TLS_CA_CERT_NAME,
                     config.CERTS_DIR / config.TLS_SERVER_CERT_NAME,
                     config.CERTS_DIR / config.TLS_SERVER_KEY_NAME]
        tls = {"configured": all(path.exists() for path in tls_files),
               "certificate_files_present": all(path.exists() for path in tls_files),
               "audit": checks.get("tls", {})}
        try:
            if tls["configured"]:
                from privacy.encryption import validate_tls_materials
                tls["validation"] = validate_tls_materials(config.CERTS_DIR).to_dict()
        except Exception as exc:
            tls["validation_error"] = str(exc)
        secagg = checks.get("secure_aggregation", {})
        secagg_record = secagg.get("audit_record", {}) if isinstance(secagg, dict) else {}
        dp = {
            "enabled": bool(audit.get("run", {}).get("config", {}).get("dp", {}).get("dp_enabled", False)),
            "config": audit.get("run", {}).get("config", {}).get("dp", {}),
            "accounting": checks.get("dp_accounting", {}),
            "mechanics": checks.get("dp_mechanics", {}),
        }
        privacy_report = self._read_json(config.PRIVACY_ARTIFACTS_DIR / config.PRIVACY_REPORT_NAME)
        if privacy_report:
            dp["per_client_report"] = privacy_report
        return {
            "tls": tls,
            "secure_aggregation": {"enabled": bool(secagg_record.get("active", False)),
                                    "audit": secagg, "audit_record": secagg_record},
            "differential_privacy": dp,
            "audit_available": bool(audit),
        }

    def get_evaluation_summary(self) -> dict[str, Any]:
        data = self._read_json(self.evaluation_dir / "all_experiments.json")
        if not data:
            return {"available": False, "data_source": None, "num_clients": 0,
                    "comparisons": {}, "summary": {"status": "evaluation artifact unavailable"}}
        return {
            "available": True, "data_source": data.get("data_source"),
            "num_clients": int(data.get("num_clients", config.NUM_CLIENTS)),
            "comparisons": data.get("comparisons", {}),
            "summary": {"macro_test": data.get("macro_test", {}),
                        "per_attack_family": data.get("per_attack_family", {}),
                        "system": data.get("system", {})},
        }

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model_loaded": bool(self.loaded_clients()),
                "loaded_clients": self.loaded_clients(), "artifact_modes": self.artifact_modes()}
