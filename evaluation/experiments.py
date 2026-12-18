"""Phase 6 master evaluation runner.

Run a complete benchmark:
    python -m evaluation.experiments --run --device auto

Fast synthetic smoke run (five organisations, small training budgets):
    python -m evaluation.experiments --synthetic --fast --reference-fl --skip-dp

Aggregate already-produced Phase 3-5 artifacts without retraining:
    python -m evaluation.experiments --aggregate-only

The evaluation path trains/calibrates on train/val only. Test labels are accessed by
``evaluation.metrics.evaluate_client_test_split`` after a prediction function returns.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import joblib
import numpy as np
import torch

import config
from evaluation.metrics import (ATTACK_FAMILIES, communication_cost, evaluate_client_test_split,
                                macro_average, measure_detector_latency, pooled_confusion_counts,
                                privacy_budget, training_time_seconds)
from evaluation.reports import json_safe, write_reports
from models.anomaly_scoring import HybridAnomalyScorer, benchmark_detectors, select_best_detector
from models.autoencoder import (NetworkAutoencoder, TrainConfig, evaluate_mse,
                                extract_latents, get_device, save_checkpoint,
                                train_autoencoder)
from models.data import ClientData, load_schema

logger = logging.getLogger("fedguard.phase6")


# --------------------------------------------------------------------------- #
# Reusable data / scorer helpers
# --------------------------------------------------------------------------- #
def _client_ids() -> list[str]:
    return [f"client_{i}" for i in range(1, config.NUM_CLIENTS + 1)]


def _normal_val(data: ClientData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_val, y_val = data.load("val")
    return X_val, y_val, X_val[y_val == 0]


def fit_hybrid_scorer(model: NetworkAutoencoder, X_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray, *,
                      client_id: str = "pooled", detector_name: Optional[str] = None,
                      device: Optional[str] = None,
                      detector_kwargs: Optional[dict] = None,
                      detector_names: Optional[Sequence[str]] = None) -> tuple[HybridAnomalyScorer, dict, str]:
    """Fit detector(s) on Normal-train latents and select/calibrate on validation only."""
    dev = get_device(device)
    model = model.to(dev).eval()
    Z_train = extract_latents(model, X_train, dev)
    Z_val = extract_latents(model, X_val, dev)
    names = (detector_name,) if detector_name else tuple(detector_names or config.CLUSTER_DETECTORS)
    detectors, val_results = benchmark_detectors(Z_train, Z_val, y_val, names=names,
                                                  detector_kwargs=detector_kwargs)
    winner = detector_name or select_best_detector(val_results, config.SELECTION_METRIC)
    scorer = HybridAnomalyScorer(model, detectors[winner], 0.0, str(dev), client_id)
    scorer.calibrate_tau(X_val[y_val == 0])
    scorer.calibrate_target_fpr(X_val[y_val == 0], config.TARGET_FPR)
    return scorer, val_results, winner


def _test_metrics_for_scorer(client_id: str, scorer: HybridAnomalyScorer, *,
                             clients_dir: Path, schema_path: Path) -> dict:
    def predict(X: np.ndarray) -> dict:
        out = scorer.score_arrays(X)
        return {"scores": out["hybrid_score"], "predictions": out["is_anomaly"]}
    return evaluate_client_test_split(client_id, predict, clients_dir=clients_dir,
                                      schema_path=schema_path)


def _test_feature_matrix(client_id: str, clients_dir: Path, schema_path: Path) -> np.ndarray:
    import pandas as pd
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    path = Path(clients_dir) / client_id / "test.parquet"
    frame = pd.read_parquet(path, columns=schema["features"])
    X = frame[schema["features"]].to_numpy(dtype=np.float32)
    if config.SCALED_CLIP is not None:
        X = np.clip(X, -config.SCALED_CLIP, config.SCALED_CLIP)
    if not np.isfinite(X).all():
        raise ValueError(f"non-finite test features in {client_id}")
    return np.ascontiguousarray(X, dtype=np.float32)


def _macro_test(results: Mapping[str, Mapping[str, Any]]) -> dict:
    metrics = {cid: row["metrics"] for cid, row in results.items()}
    return macro_average(metrics)


def _family_macro(results: Mapping[str, Mapping[str, Any]]) -> dict:
    out: dict[str, dict] = {}
    for family in ATTACK_FAMILIES:
        rows = {cid: entry["per_attack_family"][family]
                for cid, entry in results.items()
                if entry.get("per_attack_family", {}).get(family, {}).get("status") == "ok"}
        if not rows:
            out[family] = {"status": "no_samples", "n_attack": 0, "n_normal": 0,
                           **{k: float("nan") for k in ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")}}
            continue
        macro = macro_average(rows)
        out[family] = {"status": "ok", "n_attack": int(sum(r.get("n_attack", 0) for r in rows.values())),
                       "n_normal": int(sum(r.get("n_normal", 0) for r in rows.values())), **macro}
    return out


def _average_latency(latencies: Sequence[Mapping[str, Mapping[str, Any]]]) -> dict:
    out = {}
    for stage in ("autoencoder", "winning_clustering_detector", "combined"):
        rows = [entry[stage] for entry in latencies if stage in entry]
        out[stage] = {
            "batch_size": int(round(np.mean([r["batch_size"] for r in rows]))) if rows else 0,
            "latency_ms_per_batch": float(np.mean([r["latency_ms_per_batch"] for r in rows])) if rows else float("nan"),
            "latency_ms_per_flow": float(np.mean([r["latency_ms_per_flow"] for r in rows])) if rows else float("nan"),
        }
    return out


def _aggregate_clustering(local_results: Mapping[str, Mapping[str, Any]]) -> dict:
    detector_rows = {}
    for name in config.CLUSTER_DETECTORS:
        per_client = {cid: row["val_benchmark"][name] for cid, row in local_results.items()
                      if name in row.get("val_benchmark", {})}
        macro = macro_average(per_client)
        latency = [float(v["latency_ms_per_1k"]) for v in per_client.values()
                   if v.get("latency_ms_per_1k") is not None and math.isfinite(float(v["latency_ms_per_1k"]))]
        detector_rows[name] = {**macro, "latency_ms_per_1k": float(np.mean(latency)) if latency else float("nan")}
    if detector_rows and any(math.isfinite(float(v.get(config.SELECTION_METRIC, float("nan")))) for v in detector_rows.values()):
        winner = select_best_detector(detector_rows, config.SELECTION_METRIC)
        tie = "PR-AUC" if config.SELECTION_METRIC == "f1" else "F1"
        justification = (f"Selected by highest macro validation {config.SELECTION_METRIC.upper()}, with {tie} as the tie-breaker; "
                         "FPR is the final tie-break. Latency is reported but is not used to tune on test data.")
    else:
        winner, justification = None, "No Phase-3 validation benchmark artifacts were available."
    return {"detectors": detector_rows, "winner": winner, "justification": justification}


# --------------------------------------------------------------------------- #
# Phase 6 comparison helpers requested as public API
# --------------------------------------------------------------------------- #
def train_centralized_reference(train_by_client: Mapping[str, np.ndarray],
                                val_by_client: Mapping[str, tuple[np.ndarray, np.ndarray]], *,
                                train_cfg: Optional[TrainConfig] = None,
                                device: Optional[str] = None,
                                detector_names: Sequence[str] = config.CLUSTER_DETECTORS,
                                detector_kwargs: Optional[dict] = None) -> dict:
    """Train an offline upper-bound AE/detector on pooled Normal train rows.

    All inputs are client train/validation arrays. No test data or test labels are
    accepted by this function. The pooled representation is the already client-scaled
    feature space supplied by Phase 2; see the report's methodological caveat.
    """
    if not train_by_client or not val_by_client:
        raise ValueError("centralized reference needs at least one client train and validation split")
    X_train = np.concatenate([np.asarray(v, dtype=np.float32) for v in train_by_client.values()], axis=0)
    X_val_parts, y_val_parts = [], []
    for cid in train_by_client:
        if cid not in val_by_client:
            raise ValueError(f"missing validation split for {cid}")
        Xv, yv = val_by_client[cid]
        X_val_parts.append(np.asarray(Xv, dtype=np.float32))
        y_val_parts.append(np.asarray(yv, dtype=np.int8))
    X_val, y_val = np.concatenate(X_val_parts), np.concatenate(y_val_parts)
    X_val_normal = X_val[y_val == 0]
    cfg = train_cfg or TrainConfig(device=device)
    model, history = train_autoencoder(X_train, X_val_normal, NetworkAutoencoder(X_train.shape[1]), cfg, verbose=False)
    scorer, val_benchmark, winner = fit_hybrid_scorer(
        model, X_train, X_val, y_val, client_id="centralized_reference", device=device,
        detector_names=detector_names, detector_kwargs=detector_kwargs)
    return {"model": model, "scorer": scorer, "history": history,
            "val_benchmark": val_benchmark, "winner": winner,
            "n_train": int(len(X_train)), "n_val": int(len(X_val)),
            "val_mse_normal": float(evaluate_mse(model, X_val_normal, get_device(device)))}


def build_iid_training_partitions(train_by_client: Mapping[str, np.ndarray],
                                  seed: int = config.RANDOM_SEED) -> dict[str, np.ndarray]:
    """Create an empirically IID client split by shuffling pooled *train-only* rows.

    Every pooled training row is assigned exactly once (no replacement), while each
    client retains its original training-set size. Validation and test rows are not
    part of this operation.
    """
    if not train_by_client:
        raise ValueError("train_by_client cannot be empty")
    names = list(train_by_client)
    arrays = [np.asarray(train_by_client[n], dtype=np.float32) for n in names]
    if any(a.ndim != 2 for a in arrays):
        raise ValueError("each client training array must be 2-D")
    dims = {a.shape[1] for a in arrays}
    if len(dims) != 1:
        raise ValueError("all clients must have the same feature dimension")
    pooled = np.concatenate(arrays, axis=0)
    order = np.random.default_rng(seed).permutation(len(pooled))
    pooled = pooled[order]
    result, offset = {}, 0
    for name, original in zip(names, arrays):
        end = offset + len(original)
        result[name] = np.ascontiguousarray(pooled[offset:end], dtype=np.float32)
        offset = end
    return result


# Short alias for callers/tests that prefer the shorter name.
build_iid_partitions = build_iid_training_partitions


def compare_iid_non_iid(non_iid_results: Mapping[str, Mapping[str, Any]],
                        iid_results: Mapping[str, Mapping[str, Any]]) -> dict:
    """Macro-compare test metrics from Non-IID and IID training results."""
    def extract(results):
        return {cid: row.get("metrics", row) for cid, row in results.items()}
    non_macro, iid_macro = macro_average(extract(non_iid_results)), macro_average(extract(iid_results))
    return {"non_iid": non_macro, "iid": iid_macro,
            "delta_iid_minus_non_iid": {k: iid_macro[k] - non_macro[k]
                                        if math.isfinite(iid_macro[k]) and math.isfinite(non_macro[k]) else float("nan")
                                        for k in non_macro}}


# --------------------------------------------------------------------------- #
# Lightweight, contract-compatible FL reference engine (used by --reference-fl)
# --------------------------------------------------------------------------- #
def _reference_federated_run(strategy: str, data: Mapping[str, ClientData], *,
                             rounds: int, local_epochs: int, batch_size: int,
                             lr: float, mu: float, device: Optional[str], seed: int,
                             dp_sigma: Optional[float] = None) -> dict:
    """Small in-process FedAvg/FedProx implementation for deterministic smoke runs.

    It preserves the Phase-4 weighted parameter averaging, per-client isolation,
    identical initial weights, and Phase-5 persistent per-client accountant behavior.
    It is an evaluation fallback only; production/network experiments should use
    ``federated.simulation.run_simulation`` (Flower).
    """
    from federated.common import get_parameters, initial_parameters, local_train, parameter_nbytes, set_parameters, validation_metrics
    from models.autoencoder import NetworkAutoencoder

    dev = get_device(device)
    names = list(data)
    n_features = data[names[0]].X_train.shape[1]
    torch.manual_seed(seed)
    global_model = NetworkAutoencoder(n_features).to(dev)
    initial = initial_parameters(n_features, seed)
    set_parameters(global_model, initial)
    managers: dict[str, Any] = {}
    if dp_sigma is not None:
        from privacy.differential_privacy import DPConfig, DifferentialPrivacyManager
        policy = DPConfig(enabled=True, noise_multiplier=float(dp_sigma),
                          max_grad_norm=config.DP_MAX_GRAD_NORM,
                          target_delta=config.DP_TARGET_DELTA).validate()
        managers = {cid: DifferentialPrivacyManager(policy, client_id=cid, seed=seed + i)
                    for i, cid in enumerate(names)}

    model_bytes = parameter_nbytes(get_parameters(global_model))
    history_rounds, t0 = [], time.perf_counter()
    for rnd in range(1, int(rounds) + 1):
        round_start = time.perf_counter()
        local_params, client_rows, weights = [], {}, []
        for index, cid in enumerate(names):
            local_model = copy.deepcopy(global_model).to(dev)
            X_train = data[cid].X_train
            proximal_mu = float(mu) if strategy == "fedprox" else 0.0
            if dp_sigma is None:
                train_loss = local_train(local_model, X_train, epochs=local_epochs, batch_size=batch_size,
                                         lr=lr, proximal_mu=proximal_mu, device=dev,
                                         seed=seed + 1000 * rnd + index)
                dp_metrics = {}
            else:
                dp_metrics = managers[cid].train_round(
                    local_model, X_train, epochs=local_epochs, batch_size=batch_size, lr=lr,
                    proximal_mu=proximal_mu, device=dev, seed=seed + 1000 * rnd + index,
                    server_round=rnd,
                    fit_config={"dp_enabled": True, "noise_multiplier": float(dp_sigma),
                                "max_grad_norm": config.DP_MAX_GRAD_NORM,
                                "delta": config.DP_TARGET_DELTA})
                train_loss = float(dp_metrics["train_loss"])
            params = get_parameters(local_model)
            local_params.append(params)
            n = len(X_train)
            weights.append(n)
            client_rows[cid] = {"num_examples": n, "train_loss": float(train_loss),
                                "proximal_mu": proximal_mu, **dp_metrics}
        total_weight = float(sum(weights))
        averaged = [np.average(np.stack([p[i] for p in local_params]), axis=0,
                              weights=np.asarray(weights, dtype=np.float64)).astype(np.float32)
                    for i in range(len(local_params[0]))]
        set_parameters(global_model, averaged)

        val_rows, val_weights = [], []
        for cid in names:
            X_val, y_val = data[cid].load("val")
            m = validation_metrics(global_model, X_val, y_val, dev)
            n_val_normal = int((y_val == 0).sum())
            val_rows.append((m, n_val_normal))
            val_weights.append(n_val_normal)
        den = max(sum(val_weights), 1)
        val_mse = float(sum(m["val_mse_normal"] * n for m, n in val_rows) / den)
        val_pr = float(sum(m["val_pr_auc"] * n for m, n in val_rows if math.isfinite(m["val_pr_auc"])) /
                       max(sum(n for m, n in val_rows if math.isfinite(m["val_pr_auc"])), 1))
        byte_row = {"down_fit": model_bytes * len(names), "up_fit": model_bytes * len(names),
                    "down_eval": model_bytes * len(names)}
        history_rounds.append({"round": rnd,
                               "fit": {"clients": client_rows, "num_failures": 0,
                                       "train_loss": float(sum(r["train_loss"] * r["num_examples"] for r in client_rows.values()) / total_weight)},
                               "evaluate": {"loss": val_mse, "metrics": {"val_mse_normal": val_mse, "val_pr_auc": val_pr},
                                            "num_failures": 0},
                               "bytes": byte_row, "elapsed_s": float(time.perf_counter() - t0),
                               "round_seconds": float(time.perf_counter() - round_start)})
    byte_totals = {key: int(sum(r["bytes"][key] for r in history_rounds))
                   for key in ("down_fit", "up_fit", "down_eval")}
    byte_totals["total"] = int(sum(byte_totals.values()))
    history = {"strategy": strategy,
               "config": {"strategy": strategy, "rounds": rounds, "local_epochs": local_epochs,
                          "lr": lr, "batch_size": batch_size,
                          "proximal_mu": float(mu) if strategy == "fedprox" else 0.0,
                          "num_clients": len(names), "seed": seed,
                          "dp": {"dp_enabled": True, "noise_multiplier": dp_sigma,
                                 "max_grad_norm": config.DP_MAX_GRAD_NORM,
                                 "delta": config.DP_TARGET_DELTA} if dp_sigma is not None else None,
                          "engine": "reference_inprocess"},
               "rounds": history_rounds, "communication_bytes": byte_totals}
    return {"history": history, "parameters": get_parameters(global_model), "model": global_model,
            "privacy_report": {cid: manager.contract_rows() for cid, manager in managers.items()},
            "training_seconds": float(time.perf_counter() - t0)}


def _run_fl(strategy: str, data: Mapping[str, ClientData], *, rounds: int, local_epochs: int,
            batch_size: int, lr: float, mu: float, device: Optional[str], seed: int,
            reference_engine: bool, history_path: Path, model_path: Path,
            dp_sigma: Optional[float] = None, schema_path: Optional[Path] = None,
            max_train_rows: Optional[int] = None) -> dict:
    if reference_engine:
        result = _reference_federated_run(strategy, data, rounds=rounds, local_epochs=local_epochs,
                                          batch_size=batch_size, lr=lr, mu=mu, device=device,
                                          seed=seed, dp_sigma=dp_sigma)
        save_checkpoint(result["model"], model_path)
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(json_safe(result["history"]), indent=2, allow_nan=False))
        result["model_path"] = model_path
        return result

    from federated.simulation import run_simulation
    dp_cfg = None
    if dp_sigma is not None:
        from privacy.differential_privacy import DPConfig
        dp_cfg = DPConfig(enabled=True, noise_multiplier=float(dp_sigma),
                          max_grad_norm=config.DP_MAX_GRAD_NORM,
                          target_delta=config.DP_TARGET_DELTA).validate()
    result = run_simulation(strategy, rounds=rounds, local_epochs=local_epochs, mu=mu,
                            lr=lr, batch_size=batch_size, engine="inprocess",
                            clients_dir=next(iter(data.values())).dir.parent,
                            schema_path=schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME),
                            device=device, max_train_rows=max_train_rows,
                            history_path=history_path, model_path=model_path,
                            seed=seed, num_clients=len(data), dp=dp_cfg)
    from models.autoencoder import load_checkpoint
    result["model"] = load_checkpoint(model_path, device)
    result["privacy_report"] = {}
    result["training_seconds"] = float(result["history"].get("rounds", [{}])[-1].get("elapsed_s", 0.0))
    return result


def _scorer_for_global_model(model: NetworkAutoencoder, data: ClientData, detector_name: str,
                             device: Optional[str], detector_kwargs: Optional[dict] = None) -> tuple[HybridAnomalyScorer, dict]:
    X_train = data.X_train
    X_val, y_val, _ = _normal_val(data)
    scorer, val_benchmark, _ = fit_hybrid_scorer(model, X_train, X_val, y_val,
                                                 client_id=data.name, detector_name=detector_name,
                                                 device=device, detector_kwargs=detector_kwargs)
    return scorer, val_benchmark


def _evaluate_model_per_client(model: NetworkAutoencoder, data: Mapping[str, ClientData],
                               detector_name: str, clients_dir: Path, schema_path: Path,
                               device: Optional[str], detector_kwargs: Optional[dict] = None) -> dict:
    out = {}
    for cid, client_data in data.items():
        scorer, _ = _scorer_for_global_model(model, client_data, detector_name, device, detector_kwargs)
        out[cid] = _test_metrics_for_scorer(cid, scorer, clients_dir=clients_dir, schema_path=schema_path)
    return out


def _strategy_summary(history: Mapping[str, Any], test_results: Mapping[str, Mapping[str, Any]]) -> dict:
    rounds = history.get("rounds", [])
    trajectory = [float((r.get("evaluate") or {}).get("metrics", {}).get(
        "val_mse_normal", (r.get("evaluate") or {}).get("loss", float("nan")))) for r in rounds]
    trajectory = [v for v in trajectory if math.isfinite(v)]
    diffs = np.diff(trajectory) if len(trajectory) > 1 else np.asarray([], dtype=np.float64)
    return {**macro_average({cid: row["metrics"] for cid, row in test_results.items()}),
            "per_client_test": {cid: row["metrics"] for cid, row in test_results.items()},
            "final_global_val_mse": trajectory[-1] if trajectory else float("nan"),
            "convergence_std": float(np.std(trajectory)) if trajectory else float("nan"),
            "convergence_monotonic_fraction": float(np.mean(diffs <= 0.0)) if len(diffs) else float("nan"),
            "convergence_range": float(np.ptp(trajectory)) if trajectory else float("nan"),
            "status": "available" if trajectory else "missing_validation_history"}


# --------------------------------------------------------------------------- #
# Full Phase-6 execution
# --------------------------------------------------------------------------- #
def run_evaluation(*, clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                   eval_dir: Optional[Path] = None, artifacts_dir: Optional[Path] = None,
                   fed_dir: Optional[Path] = None, epochs: int = config.AE_EPOCHS,
                   rounds: int = config.FL_ROUNDS, local_epochs: int = config.FL_LOCAL_EPOCHS,
                   batch_size: int = config.AE_BATCH_SIZE, lr: float = config.AE_LR,
                   mu: float = config.FL_PROXIMAL_MU, max_train_rows: Optional[int] = None,
                   device: Optional[str] = None, seed: int = config.RANDOM_SEED,
                   reference_fl: bool = False, run_dp: bool = True,
                   detector_kwargs: Optional[dict] = None,
                   data_source: str = "client-isolated CICIDS2017 partitions") -> dict:
    """Run local, centralized, FL, DP-utility and IID-sensitivity evaluations."""
    clients_root = Path(clients_dir or config.CLIENTS_DIR)
    schema_file = Path(schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    out_dir = Path(eval_dir or config.EVALUATION_DIR)
    # Phase-6 checkpoints are isolated from Phase-3/4 artifacts; never overwrite
    # the previously completed phases while evaluating them.
    model_dir = Path(artifacts_dir or (out_dir / "artifacts" / "local_only"))
    federated_dir = Path(fed_dir or (out_dir / "artifacts" / "federated"))
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    federated_dir.mkdir(parents=True, exist_ok=True)
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    if int(schema["n_features"]) != len(schema["features"]):
        raise ValueError("feature_schema.json n_features does not match features list")

    client_data = {cid: ClientData(cid, clients_root, schema_file, max_train_rows=max_train_rows, seed=seed)
                   for cid in _client_ids()}
    for cid, data in client_data.items():
        for split in ("train", "val", "test"):
            path = data.dir / f"{split}.parquet"
            if not path.exists():
                raise FileNotFoundError(f"missing {path}; Phase 1-2 client partitions must exist before Phase 6")

    cfg = TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr, device=device, seed=seed)
    local_models: dict[str, NetworkAutoencoder] = {}
    local_scorers: dict[str, HybridAnomalyScorer] = {}
    local_results: dict[str, dict] = {}
    local_test: dict[str, dict] = {}
    local_latencies = []
    t_local = time.perf_counter()

    # Local-only baseline and all three clustering detectors. No test labels are loaded here.
    for cid, data in client_data.items():
        X_train = data.X_train
        X_val, y_val, X_val_normal = _normal_val(data)
        model, hist = train_autoencoder(X_train, X_val_normal, NetworkAutoencoder(X_train.shape[1]), cfg, verbose=False)
        scorer, val_benchmark, winner = fit_hybrid_scorer(model, X_train, X_val, y_val,
                                                           client_id=cid, device=device,
                                                           detector_kwargs=detector_kwargs)
        local_models[cid], local_scorers[cid] = model, scorer
        local_results[cid] = {"client": cid, "autoencoder": {k: hist.get(k) for k in
                               ("epochs_run", "best_epoch", "best_val_loss", "train_seconds", "device")},
                              "val_benchmark": val_benchmark, "winner": winner,
                              "val_mse_normal": float(evaluate_mse(model, X_val_normal, get_device(device)))}
        client_artifact_dir = model_dir / cid
        client_artifact_dir.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model, client_artifact_dir / "autoencoder.pt")
        # Persist the exact validation-selected detector used by this scorer.
        det = scorer.detector
        joblib.dump(det, client_artifact_dir / f"{winner}.joblib")
        scorer.save_config(client_artifact_dir, extra={"selection_metric": config.SELECTION_METRIC,
                                                        "val_benchmark": val_benchmark})
        local_test[cid] = _test_metrics_for_scorer(cid, scorer, clients_dir=clients_root, schema_path=schema_file)
        X_test_features = _test_feature_matrix(cid, clients_root, schema_file)
        local_latencies.append(measure_detector_latency(model, det, X_test_features, device=device,
                                                        batch_size=min(batch_size, 512), repeats=3, warmup=1))

    local_pipeline_wall_seconds = time.perf_counter() - t_local
    local_training_seconds = float(sum((row.get("autoencoder") or {}).get("train_seconds", 0.0) or 0.0
                                       for row in local_results.values()))
    global_clustering = _aggregate_clustering(local_results)
    if not global_clustering["winner"]:
        raise RuntimeError("no clustering detector could be selected from validation results")
    (model_dir / "global_clustering_choice.json").write_text(
        json.dumps(json_safe({"winner": global_clustering["winner"], "metric": config.SELECTION_METRIC,
                              "mean_val_metrics": global_clustering["detectors"]}), indent=2, allow_nan=False),
        encoding="utf-8")
    (out_dir / "phase6_local_results.json").write_text(
        json.dumps(json_safe({"config": {"epochs": epochs, "batch_size": batch_size, "seed": seed},
                              "clients": local_results, "global": global_clustering}), indent=2, allow_nan=False),
        encoding="utf-8")

    # Centralized reference: pooled Normal-only train rows, val-only calibration/selection.
    train_by_client = {cid: d.X_train for cid, d in client_data.items()}
    val_by_client = {cid: d.load("val") for cid, d in client_data.items()}
    t_central = time.perf_counter()
    central = train_centralized_reference(train_by_client, val_by_client, train_cfg=cfg,
                                          device=device, detector_names=config.CLUSTER_DETECTORS,
                                          detector_kwargs=detector_kwargs)
    central_model_dir = out_dir / "artifacts" / "centralized_reference"
    central_model_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(central["model"], central_model_dir / "autoencoder.pt")
    joblib.dump(central["scorer"].detector, central_model_dir / f"{central['winner']}.joblib")
    central["scorer"].save_config(central_model_dir, extra={"benchmark": "pooled_normal_upper_bound"})
    central_test = {cid: _test_metrics_for_scorer(cid, central["scorer"], clients_dir=clients_root,
                                                  schema_path=schema_file) for cid in client_data}
    central_pipeline_wall_seconds = time.perf_counter() - t_central
    central_training_seconds = float(central["history"].get("train_seconds", central_pipeline_wall_seconds))

    # FedAvg and FedProx on the same five heterogeneous client train splits.
    histories: dict[str, dict] = {}
    fl_models: dict[str, NetworkAutoencoder] = {}
    fl_test: dict[str, dict] = {}
    fl_training_seconds: dict[str, float] = {}
    for strategy in ("fedavg", "fedprox"):
        sim = _run_fl(strategy, client_data, rounds=rounds, local_epochs=local_epochs,
                      batch_size=batch_size, lr=lr, mu=mu, device=device, seed=seed,
                      reference_engine=reference_fl,
                      history_path=out_dir / f"fl_history_{strategy}.json",
                      model_path=federated_dir / f"global_autoencoder_{strategy}.pt",
                      schema_path=schema_file, max_train_rows=max_train_rows)
        histories[strategy] = sim["history"]
        fl_models[strategy] = sim["model"]
        fl_training_seconds[strategy] = float(sim.get("training_seconds", 0.0))
        fl_test[strategy] = _evaluate_model_per_client(fl_models[strategy], client_data,
                                                       global_clustering["winner"], clients_root,
                                                       schema_file, device, detector_kwargs)

    final_val_pr = {}
    for strategy, history in histories.items():
        rounds_data = history.get("rounds", [])
        final_val_pr[strategy] = float(rounds_data[-1].get("evaluate", {}).get("metrics", {}).get("val_pr_auc", float("nan"))) if rounds_data else float("nan")
    selected_fl = max(final_val_pr, key=lambda s: final_val_pr[s] if math.isfinite(final_val_pr[s]) else -1.0)
    save_checkpoint(fl_models[selected_fl], federated_dir / "global_autoencoder.pt")

    # Privacy-utility runs: same FedProx objective, DP-SGD noise multipliers 0.8 and 1.5.
    dp_rows: dict[str, dict] = {}
    dp_histories: dict[str, dict] = {}
    dp_training_seconds: dict[str, float] = {}
    if run_dp:
        for sigma, key in ((0.8, "dp_sigma_0_8"), (1.5, "dp_sigma_1_5")):
            try:
                sim = _run_fl("fedprox", client_data, rounds=rounds, local_epochs=local_epochs,
                              batch_size=batch_size, lr=lr, mu=mu, device=device, seed=seed,
                              reference_engine=reference_fl,
                              history_path=out_dir / f"fl_history_fedprox_dp_sigma_{str(sigma).replace('.', '_')}.json",
                              model_path=federated_dir / f"global_autoencoder_fedprox_dp_sigma_{str(sigma).replace('.', '_')}.pt",
                              dp_sigma=sigma, schema_path=schema_file, max_train_rows=max_train_rows)
                dp_histories[key] = sim["history"]
                dp_training_seconds[key] = float(sim.get("training_seconds", 0.0))
                dp_test = _evaluate_model_per_client(sim["model"], client_data,
                                                     global_clustering["winner"], clients_root,
                                                     schema_file, device, detector_kwargs)
                budget = privacy_budget(sim["history"], sim.get("privacy_report"))
                if not budget["available"]:
                    budget = privacy_budget(sim["history"])
                dp_rows[key] = {**macro_average({cid: r["metrics"] for cid, r in dp_test.items()}),
                                "per_client_test": {cid: r["metrics"] for cid, r in dp_test.items()},
                                "epsilon": budget["max_epsilon"], "delta": budget["max_delta"],
                                "privacy_per_client": budget["per_client"], "status": "available"}
            except (ImportError, ModuleNotFoundError) as exc:
                logger.warning("DP comparison sigma=%s skipped: %s", sigma, exc)
                dp_rows[key] = {"status": "unavailable_missing_opacus", "reason": str(exc),
                                "epsilon": None, "delta": None}
    else:
        for key in ("dp_sigma_0_8", "dp_sigma_1_5"):
            dp_rows[key] = {"status": "skipped_by_request", "epsilon": None, "delta": None}

    # IID sensitivity: only pooled Normal training rows are repartitioned; val/test remain untouched.
    iid_train = build_iid_training_partitions(train_by_client, seed=seed)
    iid_test: dict[str, dict] = {}
    iid_val_mse = []
    iid_training_seconds = 0.0
    for cid, data in client_data.items():
        X_val, y_val, X_val_normal = _normal_val(data)
        t_iid = time.perf_counter()
        iid_model, iid_hist = train_autoencoder(iid_train[cid], X_val_normal,
                                                NetworkAutoencoder(iid_train[cid].shape[1]), cfg, verbose=False)
        iid_scorer, _, _ = fit_hybrid_scorer(iid_model, iid_train[cid], X_val, y_val,
                                             client_id=f"{cid}_iid", detector_name=global_clustering["winner"],
                                             device=device, detector_kwargs=detector_kwargs)
        iid_test[cid] = _test_metrics_for_scorer(cid, iid_scorer, clients_dir=clients_root,
                                                 schema_path=schema_file)
        iid_val_mse.append(float(evaluate_mse(iid_model, X_val_normal, get_device(device))))
        iid_training_seconds += float(iid_hist.get("train_seconds", time.perf_counter() - t_iid))

    local_macro = _macro_test(local_test)
    central_macro = _macro_test(central_test)
    fed_macros = {s: _macro_test(v) for s, v in fl_test.items()}
    # Match the FedProx objective used by both DP runs so the privacy comparison
    # isolates the DP mechanism rather than changing the aggregation objective.
    dp_no_dp_source = "fedprox"
    no_dp_row = {**fed_macros[dp_no_dp_source],
                 "per_client_test": {cid: r["metrics"] for cid, r in fl_test[dp_no_dp_source].items()},
                 "strategy": dp_no_dp_source, "epsilon": None, "delta": None, "status": "available_no_dp"}
    no_dp_f1 = no_dp_row.get("f1", float("nan"))
    no_dp_fpr = no_dp_row.get("fpr", float("nan"))
    for row in dp_rows.values():
        row["f1_degradation"] = (no_dp_f1 - float(row["f1"])) if row.get("f1") is not None and math.isfinite(no_dp_f1) else None
        row["fpr_change"] = (float(row["fpr"]) - no_dp_fpr) if row.get("fpr") is not None and math.isfinite(no_dp_fpr) else None
    dp_rows["no_dp"] = no_dp_row

    aggregation_rows = {s: _strategy_summary(histories[s], fl_test[s]) for s in ("fedavg", "fedprox")}
    trajectories = {s: [float((r.get("evaluate") or {}).get("metrics", {}).get(
        "val_mse_normal", (r.get("evaluate") or {}).get("loss", float("nan"))))
                        for r in histories[s].get("rounds", [])] for s in histories}
    iid_comparison = compare_iid_non_iid(local_test, iid_test)
    distribution_rows = {
        "non_iid": {**local_macro, "val_mse": float(np.mean([r["val_mse_normal"] for r in local_results.values()])), "status": "available"},
        "iid": {**_macro_test(iid_test), "val_mse": float(np.mean(iid_val_mse)), "status": "available"},
    }

    # Aggregate system costs across all executed FL runs.
    all_histories = {**histories, **dp_histories}
    comms = [communication_cost(h) for h in all_histories.values()]
    communication = {k: int(sum(c[k] for c in comms)) for k in
                     ("upload_bytes", "download_bytes", "payload_total_bytes", "protocol_bytes", "total_bytes")}
    communication.update({"upload_mb": communication["upload_bytes"] / 1e6,
                          "download_mb": communication["download_bytes"] / 1e6,
                          "payload_total_mb": communication["payload_total_bytes"] / 1e6,
                          "protocol_mb": communication["protocol_bytes"] / 1e6,
                          "total_mb": communication["total_bytes"] / 1e6,
                          "runs_included": list(all_histories)})
    strict_budget = privacy_budget(dp_histories.get("dp_sigma_1_5"))
    if not strict_budget["available"]:
        strict_budget = {"available": False, "per_client": {}, "max_epsilon": None, "max_delta": None}
    system = {"communication": communication,
              "training_time_seconds": {"local_autoencoder_training_sum": local_training_seconds,
                                        "local_evaluation_pipeline_wall": local_pipeline_wall_seconds,
                                        "centralized_reference_training": central_training_seconds,
                                        "centralized_evaluation_pipeline_wall": central_pipeline_wall_seconds,
                                        **{f"{k}_wall": v for k, v in fl_training_seconds.items()},
                                        **{f"{k}_wall": v for k, v in dp_training_seconds.items()},
                                        "iid_retraining_wall": iid_training_seconds},
              "privacy_budget": strict_budget}

    results = {
        "schema_version": "1.0",
        "data_source": data_source,
        "num_clients": len(client_data),
        "config": {"seed": seed, "epochs": epochs, "rounds": rounds,
                   "local_epochs": local_epochs, "batch_size": batch_size, "lr": lr,
                   "fedprox_mu": mu, "max_train_rows": max_train_rows,
                   "scaled_clip": config.SCALED_CLIP,
                   "reference_fl_engine": bool(reference_fl),
                   "dp_runs_requested": bool(run_dp)},
        "per_client_test": local_test,
        "macro_test": local_macro,
        "pooled_confusion": pooled_confusion_counts({cid: r["metrics"] for cid, r in local_test.items()}),
        "per_attack_family": _family_macro(local_test),
        "latency": _average_latency(local_latencies),
        "system": system,
        "comparisons": {
            "clustering": global_clustering,
            "training_paradigm": {"rows": {
                "local_only": {**local_macro, "status": "available"},
                "centralized_reference": {**central_macro, "status": "available"},
                "federated": {**fed_macros[selected_fl], "selected_strategy": selected_fl, "status": "available"}},
                "note": "All three paradigms use the same client-isolated test splits. The centralized reference pools Normal training rows and is an offline upper-bound reference."},
            "aggregation": {"strategies": aggregation_rows, "trajectories": trajectories},
            "privacy_utility": {"rows": dp_rows,
                                "note": "DP epsilon/delta values are emitted only from the persistent per-client Opacus RDP accountants; unavailable runs are not assigned estimated privacy budgets."},
            "distribution_sensitivity": {"rows": distribution_rows,
                                         "delta_iid_minus_non_iid": iid_comparison["delta_iid_minus_non_iid"],
                                         "note": "IID partitions are shuffled from the pooled Normal train-only population without replacement. Original client validation and test splits are unchanged."},
        },
        "notes": [
            "Test labels and attack_category are read only after each prediction function has returned; test data never calibrates thresholds or selects detectors.",
            "Each local scaler and local clustering detector remains client-side; only Autoencoder weights are federated.",
            "The centralized reference pools the already client-scaled Normal train arrays. This is an offline benchmark over the Phase-2 client-scaled representation, not a production global-scaler deployment.",
            "The --reference-fl engine is a deterministic in-process algorithmic reference for smoke testing; production Flower runs should use the default Flower engine.",
        ],
    }
    paths = write_reports(results, out_dir)
    results["outputs"] = {k: str(v) for k, v in paths.items()}
    return json_safe(results)


# --------------------------------------------------------------------------- #
# Aggregate existing Phase 3-5 artifacts without retraining
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("could not read artifact %s: %s", path, exc)
        return None


def aggregate_saved_artifacts(*, eval_dir: Optional[Path] = None,
                              artifacts_dir: Optional[Path] = None,
                              clients_dir: Optional[Path] = None,
                              schema_path: Optional[Path] = None,
                              fed_dir: Optional[Path] = None) -> dict:
    """Aggregate Phase 3-5 outputs; missing comparisons remain explicitly unavailable."""
    out_dir = Path(eval_dir or config.EVALUATION_DIR)
    model_dir = Path(artifacts_dir or config.ARTIFACTS_DIR)
    clients_root = Path(clients_dir or config.CLIENTS_DIR)
    schema_file = Path(schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    local = (_read_json(out_dir / "local_baseline_results.json") or
             _read_json(out_dir / "phase6_local_results.json") or {})
    fl_comparison = _read_json(out_dir / "fl_comparison_results.json") or {}
    histories = {name: _read_json(out_dir / f"fl_history_{name}.json")
                 for name in ("fedavg", "fedprox")}
    privacy_history = _read_json(out_dir / "fl_history_privacy_fedprox.json")
    privacy_report = _read_json(config.PRIVACY_ARTIFACTS_DIR / config.PRIVACY_REPORT_NAME) or {}

    local_clients = local.get("clients", {})
    clustering = _aggregate_clustering(local_clients) if local_clients else {
        "detectors": {n: {} for n in config.CLUSTER_DETECTORS}, "winner": None,
        "justification": "Phase-3 local_baseline_results.json was not found."}
    per_client_test = {}
    saved_latencies = []
    phase6_local_dir = out_dir / "artifacts" / "local_only"
    scorer_roots = [model_dir, phase6_local_dir]
    if schema_file.exists():
        for cid in _client_ids():
            scorer_dir = next((root / cid for root in scorer_roots if (root / cid / "scorer_config.json").exists()), model_dir / cid)
            test_path = clients_root / cid / "test.parquet"
            if (scorer_dir / "scorer_config.json").exists() and test_path.exists():
                try:
                    scorer = HybridAnomalyScorer.load(scorer_dir, "cpu")
                    per_client_test[cid] = _test_metrics_for_scorer(cid, scorer,
                                                                    clients_dir=clients_root,
                                                                    schema_path=schema_file)
                    X_test_features = _test_feature_matrix(cid, clients_root, schema_file)
                    saved_latencies.append(measure_detector_latency(scorer.model, scorer.detector,
                                                                    X_test_features, device="cpu",
                                                                    batch_size=512, repeats=3, warmup=1))
                except Exception as exc:
                    logger.warning("test evaluation skipped for %s: %s", cid, exc)
            elif cid in local_clients and "hybrid_test" in local_clients[cid]:
                per_client_test[cid] = {"client": cid, "metrics": local_clients[cid]["hybrid_test"].get("hybrid", {}),
                                        "per_attack_family": {}}
    macro = _macro_test(per_client_test) if per_client_test else {}
    family = _family_macro(per_client_test) if per_client_test and all("per_attack_family" in v for v in per_client_test.values()) else {}

    aggregation = {"strategies": {}, "trajectories": {}}
    for strategy, history in histories.items():
        if not history:
            aggregation["strategies"][strategy] = {"status": "missing_history"}
            continue
        trajectory = [float((r.get("evaluate") or {}).get("metrics", {}).get(
            "val_mse_normal", (r.get("evaluate") or {}).get("loss", float("nan"))))
                      for r in history.get("rounds", [])]
        aggregation["trajectories"][strategy] = trajectory
        final = trajectory[-1] if trajectory else float("nan")
        aggregation["strategies"][strategy] = {"final_global_val_mse": final,
                                                "convergence_std": float(np.nanstd(trajectory)) if trajectory else float("nan"),
                                                "status": "history_available_test_metrics_missing"}

    # Enrich aggregation/test metrics from the Phase-4 comparison artifact when present.
    settings = fl_comparison.get("settings", {})
    for strategy in ("fedavg", "fedprox"):
        if strategy in settings:
            rows = {cid: v.get("test", {}).get("hybrid", {}) for cid, v in settings[strategy].items()}
            aggregation["strategies"][strategy].update(macro_average(rows))
            aggregation["strategies"][strategy]["per_client_test"] = rows
            aggregation["strategies"][strategy]["status"] = "available"

    no_dp = {}
    if fl_comparison.get("selected_global") in settings:
        rows = {cid: v.get("test", {}).get("hybrid", {}) for cid, v in settings[fl_comparison["selected_global"]].items()}
        no_dp = {**macro_average(rows), "status": "available_no_dp"}
    dp_budget = privacy_budget(privacy_history, privacy_report)
    sigma = None
    if privacy_history:
        sigma = privacy_history.get("config", {}).get("dp", {}).get("noise_multiplier")
    dp_rows = {
        "no_dp": no_dp or {"status": "missing_non_dp_test_artifact"},
        "dp_sigma_0_8": {"status": "missing_sigma_0_8_artifact", "epsilon": None, "delta": None},
        "dp_sigma_1_5": {"status": "missing_sigma_1_5_artifact", "epsilon": None, "delta": None},
    }
    if sigma is not None:
        key = "dp_sigma_0_8" if abs(float(sigma) - 0.8) < 1e-8 else "dp_sigma_1_5" if abs(float(sigma) - 1.5) < 1e-8 else None
        if key:
            dp_rows[key].update({"epsilon": dp_budget["max_epsilon"], "delta": dp_budget["max_delta"],
                                 "status": "accountant_available_test_metrics_may_be_missing"})

    local_macro = macro if macro else {}
    training_rows = {
        "local_only": {**local_macro, "status": "available" if local_macro else "missing_local_test_artifact"},
        "centralized_reference": {"status": "missing_centralized_reference_artifact"},
        "federated": {"status": "missing_federated_test_artifact"},
    }
    for strategy in ("fedavg", "fedprox"):
        if strategy in settings:
            rows = {cid: v.get("test", {}).get("hybrid", {}) for cid, v in settings[strategy].items()}
            if strategy == fl_comparison.get("selected_global"):
                training_rows["federated"] = {**macro_average(rows), "selected_strategy": strategy, "status": "available"}

    comm_histories = [h for h in list(histories.values()) + [privacy_history] if h]
    comms = [communication_cost(h) for h in comm_histories]
    comm = {k: int(sum(c[k] for c in comms)) for k in
            ("upload_bytes", "download_bytes", "payload_total_bytes", "protocol_bytes", "total_bytes")}
    comm.update({"upload_mb": comm["upload_bytes"] / 1e6, "download_mb": comm["download_bytes"] / 1e6,
                 "payload_total_mb": comm["payload_total_bytes"] / 1e6,
                 "protocol_mb": comm["protocol_bytes"] / 1e6, "total_mb": comm["total_bytes"] / 1e6})
    local_training = training_time_seconds(local_results=local)
    history_times = {f"{name}_wall_seconds": max([float(r.get("elapsed_s") or 0.0) for r in (h or {}).get("rounds", [])], default=0.0)
                     for name, h in histories.items() if h}
    if privacy_history:
        history_times["privacy_fedprox_wall_seconds"] = max(
            [float(r.get("elapsed_s") or 0.0) for r in privacy_history.get("rounds", [])], default=0.0)
    strict_budget = dp_budget if dp_budget["available"] else privacy_budget(privacy_history, privacy_report)

    results = {"schema_version": "1.0", "data_source": "aggregated Phase 3-5 saved artifacts",
               "num_clients": config.NUM_CLIENTS, "config": {"seed": config.RANDOM_SEED},
               "per_client_test": per_client_test, "macro_test": macro,
               "pooled_confusion": pooled_confusion_counts({cid: r["metrics"] for cid, r in per_client_test.items()}) if per_client_test else {},
               "per_attack_family": family, "latency": _average_latency(saved_latencies) if saved_latencies else {},
               "system": {"communication": comm, "training_time_seconds": {**local_training, **history_times},
                          "privacy_budget": strict_budget},
               "comparisons": {
                   "clustering": clustering,
                   "training_paradigm": {"rows": training_rows, "note": "Aggregated from available Phase-3/4 artifacts; absent centralized benchmark is not inferred."},
                   "aggregation": aggregation,
                   "privacy_utility": {"rows": dp_rows,
                                       "note": f"Available Phase-5 history noise multiplier: {sigma}; requested sigma=0.8 and 1.5 rows require matching accountant artifacts."},
                   "distribution_sensitivity": {"rows": {"non_iid": {**local_macro, "status": "available" if local_macro else "missing"},
                                                           "iid": {"status": "missing_iid_resampled_artifact"}},
                                                "note": "Run with --run to measure the train-only IID resampling comparison."},
               },
               "notes": ["No unavailable result was imputed. Missing benchmark artifacts are explicitly marked.",
                         "Final test metrics are recomputed from client scorer artifacts where available; otherwise the Phase-3/4 stored test metrics are reused."]}
    paths = write_reports(results, out_dir)
    results["outputs"] = {k: str(v) for k, v in paths.items()}
    return json_safe(results)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _make_synthetic_dataset(root: Path, n_features: int = 63, n_train: int = 600,
                            n_val_normal: int = 300, n_val_attack: int = 150) -> tuple[Path, Path]:
    from privacy.synthetic import make_synthetic_clients
    return make_synthetic_clients(root, n_features=n_features, n_train=n_train,
                                  n_val_normal=n_val_normal, n_val_attack=n_val_attack)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="train/evaluate all Phase-6 comparisons")
    ap.add_argument("--aggregate-only", action="store_true", help="aggregate existing Phase 3-5 artifacts without retraining")
    ap.add_argument("--synthetic", action="store_true", help="create five synthetic clients in a temporary directory")
    ap.add_argument("--fast", action="store_true", help="small smoke-test budgets (1 epoch, 1 FL round, capped train rows)")
    ap.add_argument("--reference-fl", action="store_true", help="use deterministic local FedAvg/FedProx reference engine instead of Flower")
    ap.add_argument("--skip-dp", action="store_true", help="skip the two Opacus privacy-utility runs")
    ap.add_argument("--clients-dir", default=None)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--fed-dir", default=None)
    ap.add_argument("--epochs", type=int, default=config.AE_EPOCHS)
    ap.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--mu", type=float, default=config.FL_PROXIMAL_MU)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.aggregate_only and a.run:
        ap.error("--aggregate-only and --run are mutually exclusive")
    if a.synthetic and a.aggregate_only:
        ap.error("--synthetic cannot be combined with --aggregate-only")

    tmp = None
    clients_dir = Path(a.clients_dir) if a.clients_dir else None
    schema_path = Path(a.schema) if a.schema else None
    epochs, rounds, local_epochs, batch_size, max_train_rows = a.epochs, a.rounds, a.local_epochs, a.batch_size, a.max_train_rows
    reference_fl = a.reference_fl
    if a.synthetic:
        tmp = tempfile.TemporaryDirectory(prefix="fedguard_phase6_")
        clients_dir, schema_path = _make_synthetic_dataset(Path(tmp.name))
        if a.fast:
            epochs, rounds, local_epochs, batch_size = 1, 1, 1, min(batch_size, 64)
            max_train_rows = max_train_rows or 128
        reference_fl = True if not a.reference_fl else a.reference_fl
    try:
        if a.aggregate_only or (not a.run and not a.synthetic):
            results = aggregate_saved_artifacts(eval_dir=Path(a.eval_dir) if a.eval_dir else None,
                                                artifacts_dir=Path(a.artifacts_dir) if a.artifacts_dir else None,
                                                clients_dir=clients_dir,
                                                schema_path=schema_path,
                                                fed_dir=Path(a.fed_dir) if a.fed_dir else None)
        else:
            if not clients_dir:
                clients_dir = config.CLIENTS_DIR
            if not schema_path:
                schema_path = config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME
            results = run_evaluation(
                clients_dir=clients_dir, schema_path=schema_path,
                eval_dir=Path(a.eval_dir) if a.eval_dir else None,
                artifacts_dir=Path(a.artifacts_dir) if a.artifacts_dir else None,
                fed_dir=Path(a.fed_dir) if a.fed_dir else None,
                epochs=epochs, rounds=rounds, local_epochs=local_epochs,
                batch_size=batch_size, lr=a.lr, mu=a.mu,
                max_train_rows=max_train_rows, device=a.device, seed=a.seed,
                reference_fl=reference_fl, run_dp=not a.skip_dp,
                data_source="five-client synthetic smoke dataset" if a.synthetic else "CICIDS2017 client partitions")
        print("Phase 6 outputs:")
        for key, path in results.get("outputs", {}).items():
            print(f"  {key}: {path}")
        return 0
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
