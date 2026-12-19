"""Phase 5 - cross-client generalisation study (cross-client matrix + leave-one-client-out).

Re-uses the artifacts written by ``python -m evaluation.experiments --run`` (no retraining for the matrix):

    python -m evaluation.cross_client --eval-dir evaluation\\runs\\seed_42              # matrix only (minutes)
    python -m evaluation.cross_client --eval-dir evaluation\\runs\\seed_42 --loco       # + leave-one-client-out (hours)
    python -m evaluation.cross_client --eval-dir evaluation\\runs\\seed_42 --loco --loco-clients client_5 --rounds 10
    python -m evaluation.cross_client --eval-dir evaluation\\runs\\seed_42 --loco --ae-transfer   # + like-for-like baseline

1. **Cross-client matrix.** Every deployed pipeline (local-only AE+detector of client i, FedAvg/FedProx global AE
   with client i's detector, and the pooled centralized scorer) is evaluated on the test split of every client.
   Cells report the FPR *as deployed* (thresholds from the source client's validation data) and the threshold-free
   TPR@1%/5% FPR, ROC-AUC, so false-alarm drift and ranking quality are separated.  Two preprocessing semantics are
   reported: ``source`` (the source client's scaler is applied to the target's RAW flows) and ``target`` (the target
   normalises with its own scaler).
2. **Leave-one-client-out (LOCO).** A global autoencoder is trained on four clients and evaluated on the fifth, whose
   data never entered the autoencoder training (only its Normal-train latents/thresholds are used to fit the detector,
   exactly as every client does in the federated pipeline).

Outputs: ``<eval-dir>/cross_client_results.json`` and ``<eval-dir>/cross_client_report.md``.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

import config
from evaluation.cross_client_report import (METRIC_KEYS, POOLED, SCALING_MODES, finite_mean, loco_comparison,
                                            render_markdown, summarise)
from evaluation.experiments import (_client_ids, _reference_federated_run, _scorer_for_global_model,
                                    _test_metrics_for_scorer)
from evaluation.metrics import detection_metrics, macro_average
from evaluation.reports import json_safe
from models.anomaly_scoring import HybridAnomalyScorer
from models.autoencoder import load_checkpoint, save_checkpoint
from models.data import ClientData

logger = logging.getLogger("fedguard.cross_client")

CELL_KEYS: tuple[str, ...] = tuple(dict.fromkeys(METRIC_KEYS + ("precision", "pr_auc", "prevalence")))


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
class TargetSplit:
    """One client's TEST split: stored (target-scaled) features, labels and row ids."""

    def __init__(self, data: ClientData):
        self.name = data.name
        self.X, self.y = data.load("test")
        self.row_ids = pd.read_parquet(data.dir / "test.parquet", columns=[config.ROW_ID_COL])[config.ROW_ID_COL].to_numpy()
        if len(self.row_ids) != len(self.y):
            raise ValueError(f"{self.name}: row_id / label length mismatch")


def load_raw_features(cleaned_path: Path, features: Sequence[str],
                      row_ids_by_client: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Unscaled feature rows (float64) of every client's test split, looked up by ``row_id`` in the cleaned parquet."""
    wanted = np.unique(np.concatenate(list(row_ids_by_client.values())))
    frame = pd.read_parquet(cleaned_path, columns=[config.ROW_ID_COL] + list(features)).set_index(config.ROW_ID_COL)
    subset = frame.loc[wanted, list(features)]
    del frame
    gc.collect()
    out = {cid: subset.loc[ids].to_numpy(dtype=np.float64) for cid, ids in row_ids_by_client.items()}
    del subset
    gc.collect()
    return out


def _clip(X: np.ndarray) -> np.ndarray:
    return np.clip(X, -config.SCALED_CLIP, config.SCALED_CLIP) if config.SCALED_CLIP is not None else X


def evaluate_cell(scorer: HybridAnomalyScorer, X: np.ndarray, y: np.ndarray) -> dict:
    """Metrics of one (deployed scorer, target test split) cell."""
    out = scorer.score_arrays(np.ascontiguousarray(X, dtype=np.float32))
    m = detection_metrics(y, out["hybrid_score"], out["is_anomaly"])
    return {k: float(m[k]) for k in CELL_KEYS}


def build_matrix(scorers: Mapping[str, HybridAnomalyScorer], targets: Mapping[str, TargetSplit], *,
                 scaling: str, scalers: Optional[Mapping[str, Any]] = None,
                 raw: Optional[Mapping[str, np.ndarray]] = None) -> dict:
    """``matrix[source][target]`` -> cell metrics for one scaling semantics (see module docstring)."""
    if scaling not in SCALING_MODES:
        raise ValueError(f"scaling must be one of {SCALING_MODES}")
    matrix: dict[str, dict] = {}
    for source, scorer in scorers.items():
        matrix[source] = {}
        for target, split in targets.items():
            if scaling == "target" or source == POOLED or source == target:
                X = split.X                                  # own data / site-adaptive: stored features as-is
            else:
                if scalers is None or raw is None:
                    raise ValueError("source scaling needs the per-client scalers and the raw test features")
                X = _clip(scalers[source].transform(raw[target])).astype(np.float32)
            matrix[source][target] = evaluate_cell(scorer, X, split.y)
        logger.info("  %s -> %s", source, {t: round(c["fpr"], 3) for t, c in matrix[source].items()})
    return matrix


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
def _require(path: Path, hint: str) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"missing {path} - {hint}")
    return Path(path)


def resolve_dirs(eval_dir: Path, artifacts_dir: Optional[Path], fed_dir: Optional[Path]) -> tuple[Path, Path, Path]:
    """Same defaults as ``evaluation.experiments.run_evaluation``."""
    eval_dir = Path(eval_dir)
    return (Path(artifacts_dir or eval_dir / "artifacts" / "local_only"),
            Path(fed_dir or eval_dir / "artifacts" / "federated"),
            eval_dir / "artifacts" / "centralized_reference")


def winning_detector(local_dir: Path, override: Optional[str] = None) -> str:
    if override:
        return override
    choice = json.loads(_require(local_dir / "global_clustering_choice.json", "run evaluation.experiments --run first").read_text())
    return str(choice["winner"])


def diagonal_check(cells: Mapping[str, Mapping[str, Mapping]], eval_dir: Path) -> dict:
    """Compare the macro of the diagonal cells with the numbers saved by the main evaluation (sanity check)."""
    path = Path(eval_dir) / "all_experiments.json"
    if not path.exists():
        return {}
    comp = json.loads(path.read_text(encoding="utf-8")).get("comparisons", {})
    ref = {"local_only": ((comp.get("training_paradigm") or {}).get("rows") or {}).get("local_only"),
           "centralized": ((comp.get("training_paradigm") or {}).get("rows") or {}).get("centralized_reference"),
           "fedavg": ((comp.get("aggregation") or {}).get("strategies") or {}).get("fedavg"),
           "fedprox": ((comp.get("aggregation") or {}).get("strategies") or {}).get("fedprox")}
    out = {}
    for paradigm, by_scaling in cells.items():
        matrix = by_scaling.get("source") or by_scaling.get("target")
        saved = ref.get(paradigm)
        if not matrix or not saved:
            continue
        diag = {t: (row.get(t) if source != POOLED else row[t])
                for source, row in matrix.items() for t in row if source == POOLED or source == t}
        mine = macro_average({t: c for t, c in diag.items() if c})
        out[paradigm] = {k: {"cross_client": mine.get(k), "saved": saved.get(k),
                             "abs_diff": abs(mine.get(k, np.nan) - saved.get(k, np.nan))}
                         for k in ("f1", "fpr", "roc_auc")}
    return out


# --------------------------------------------------------------------------- #
# Leave-one-client-out
# --------------------------------------------------------------------------- #
def run_loco(held_out: str, strategy: str, client_data: Mapping[str, ClientData], detector: str, *,
             out_dir: Path, clients_dir: Path, schema_path: Path, rounds: int, local_epochs: int,
             batch_size: int, lr: float, mu: float, device: Optional[str], seed: int, resume: bool = True,
             detector_kwargs: Optional[dict] = None) -> dict:
    """Train ``strategy`` on every client except ``held_out`` and evaluate on the held-out client's test split."""
    ckpt = Path(out_dir) / "loco" / f"{strategy}_holdout_{held_out}" / "autoencoder.pt"
    subset = {cid: d for cid, d in client_data.items() if cid != held_out}
    if len(subset) < 2:
        raise ValueError("leave-one-client-out needs at least 3 clients in total")
    train_seconds: Optional[float] = None
    if resume and ckpt.exists():
        logger.info("LOCO %s/%s: re-using %s", strategy, held_out, ckpt)
        model = load_checkpoint(ckpt, device)
    else:
        logger.info("LOCO %s/%s: training on %s", strategy, held_out, sorted(subset))
        sim = _reference_federated_run(strategy, subset, rounds=rounds, local_epochs=local_epochs,
                                       batch_size=batch_size, lr=lr, mu=mu, device=device, seed=seed)
        model, train_seconds = sim["model"], float(sim["training_seconds"])
        save_checkpoint(model, ckpt)
    scorer, _ = _scorer_for_global_model(model, client_data[held_out], detector, device, detector_kwargs)
    res = _test_metrics_for_scorer(held_out, scorer, clients_dir=clients_dir, schema_path=schema_path)
    return {"metrics": res["metrics"], "per_attack_family": res.get("per_attack_family"),
            "trained_on": sorted(subset), "train_seconds": train_seconds}


def run_ae_transfer(client_data: Mapping[str, ClientData], local_dir: Path, detector: str, *, clients_dir: Path,
                    schema_path: Path, device: Optional[str], detector_kwargs: Optional[dict] = None) -> dict:
    """Like-for-like baseline of LOCO: another client's LOCAL autoencoder + detector/thresholds refit on the target.

    ``out[target]["by_source"][source]`` evaluates ``source``'s local AE on ``target``'s test split with a detector and
    thresholds fitted on ``target``'s own Normal data (exactly the recipe ``fed_loco`` uses), so the only difference to
    ``fed_loco`` is which autoencoder produced the latents.  ``out[target]["mean"]`` averages over the other clients.
    """
    models = {cid: load_checkpoint(_require(Path(local_dir) / cid / "autoencoder.pt", "local-only artifacts"), device)
              for cid in client_data}
    out: dict[str, dict] = {}
    for target, data in client_data.items():
        by_source: dict[str, dict] = {}
        for source, model in models.items():
            if source == target:
                continue
            scorer, _ = _scorer_for_global_model(model, data, detector, device, detector_kwargs)
            res = _test_metrics_for_scorer(target, scorer, clients_dir=clients_dir, schema_path=schema_path)
            by_source[source] = {k: float(res["metrics"].get(k, float("nan"))) for k in CELL_KEYS}
        out[target] = {"by_source": by_source,
                       "mean": {k: finite_mean(c[k] for c in by_source.values()) for k in CELL_KEYS}}
        logger.info("AE transfer -> %s: mean TPR@5%%FPR %.3f", target, out[target]["mean"]["tpr_at_5pct_fpr"])
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_cross_client(*, eval_dir: Path, clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                     cleaned_path: Optional[Path] = None, artifacts_dir: Optional[Path] = None,
                     fed_dir: Optional[Path] = None, strategies: Sequence[str] = ("fedavg", "fedprox"),
                     scaling: str = "both", detector: Optional[str] = None, device: Optional[str] = None,
                     seed: int = config.RANDOM_SEED, do_loco: bool = False,
                     loco_clients: Optional[Sequence[str]] = None, loco_strategy: str = "fedavg",
                     rounds: int = config.FL_ROUNDS, local_epochs: int = config.FL_LOCAL_EPOCHS,
                     batch_size: int = config.AE_BATCH_SIZE, lr: float = config.AE_LR, mu: float = config.FL_PROXIMAL_MU,
                     max_train_rows: Optional[int] = None, resume: bool = True, ae_transfer: bool = False,
                     detector_kwargs: Optional[dict] = None) -> dict:
    eval_dir = Path(eval_dir)
    clients_root = Path(clients_dir or config.CLIENTS_DIR)
    schema_file = Path(schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    cleaned_file = Path(cleaned_path or (config.PROCESSED_DIR / config.CLEANED_PARQUET_NAME))
    local_dir, federated_dir, central_dir = resolve_dirs(eval_dir, artifacts_dir, fed_dir)
    det_name = winning_detector(local_dir, detector)
    t0 = time.perf_counter()

    client_data = {cid: ClientData(cid, clients_root, schema_file, max_train_rows=max_train_rows, seed=seed)
                   for cid in _client_ids()}
    clients = list(client_data)
    targets = {cid: TargetSplit(d) for cid, d in client_data.items()}

    modes = list(SCALING_MODES) if scaling == "both" else [scaling]
    scalers = raw = None
    if "source" in modes:
        scaler_paths = {cid: clients_root / cid / "scaler.joblib" for cid in clients}
        if cleaned_file.exists() and all(p.exists() for p in scaler_paths.values()):
            logger.info("loading raw test features from %s", cleaned_file)
            scalers = {cid: joblib.load(p) for cid, p in scaler_paths.items()}
            raw = load_raw_features(cleaned_file, client_data[clients[0]].features,
                                    {cid: t.row_ids for cid, t in targets.items()})
        else:
            logger.warning("raw features/scalers not found (%s) - 'source' scaling skipped", cleaned_file)
            modes = [m for m in modes if m != "source"]
    if not modes:
        raise ValueError("no usable scaling mode")

    cells: dict[str, dict] = {}

    def add(paradigm: str, scorers: Mapping[str, HybridAnomalyScorer], allowed: Sequence[str]) -> None:
        cells[paradigm] = {}
        for mode in (m for m in modes if m in allowed):
            logger.info("[%s | scaling=%s]", paradigm, mode)
            cells[paradigm][mode] = build_matrix(scorers, targets, scaling=mode, scalers=scalers, raw=raw)

    local_scorers = {cid: HybridAnomalyScorer.load(
        _require(local_dir / cid, "local-only artifacts (run evaluation.experiments --run)"), device) for cid in clients}
    add("local_only", local_scorers, SCALING_MODES)

    for strategy in strategies:
        ckpt = federated_dir / f"global_autoencoder_{strategy}.pt"
        if not ckpt.exists():
            logger.warning("no %s - skipping %s", ckpt, strategy)
            continue
        model = load_checkpoint(ckpt, device)
        scorers = {cid: _scorer_for_global_model(model, d, det_name, device, detector_kwargs)[0]
                   for cid, d in client_data.items()}
        add(strategy, scorers, SCALING_MODES)

    if (central_dir / "scorer_config.json").exists():
        # The pooled scorer consumes client-scaled data, so only the 'target' semantics is defined for it.
        add("centralized", {POOLED: HybridAnomalyScorer.load(central_dir, device)}, ("target",))
    else:
        logger.warning("no centralized_reference artifacts in %s - skipped", central_dir)

    loco: dict[str, dict] = {}
    if do_loco:
        held_outs = list(loco_clients) if loco_clients else clients
        unknown = set(held_outs) - set(clients)
        if unknown:
            raise ValueError(f"unknown LOCO clients: {sorted(unknown)}")
        loco[loco_strategy] = {}
        for held_out in held_outs:
            loco[loco_strategy][held_out] = run_loco(
                held_out, loco_strategy, client_data, det_name, out_dir=eval_dir, clients_dir=clients_root,
                schema_path=schema_file, rounds=rounds, local_epochs=local_epochs, batch_size=batch_size, lr=lr,
                mu=mu, device=device, seed=seed, resume=resume, detector_kwargs=detector_kwargs)

    transfer = (run_ae_transfer(client_data, local_dir, det_name, clients_dir=clients_root, schema_path=schema_file,
                                device=device, detector_kwargs=detector_kwargs) if ae_transfer else {})

    meta = {"seed": seed, "detector": det_name, "scaling": "+".join(modes),
            "target_fpr": config.TARGET_FPR, "scaled_clip": config.SCALED_CLIP}
    if do_loco:
        meta.update({"loco_strategy": loco_strategy, "loco_rounds": rounds, "loco_engine": "reference_inprocess"})
    results = {"meta": meta, "clients": clients, "cells": cells, "summary": summarise(cells), "loco": loco, "ae_transfer": transfer,
               "loco_comparison": (loco_comparison(cells, loco, loco_strategy, ae_transfer=transfer)
                                   if (loco or transfer) else {}),
               "diagonal_check": diagonal_check(cells, eval_dir),
               "wall_seconds": time.perf_counter() - t0}
    (eval_dir / "cross_client_results.json").write_text(
        json.dumps(json_safe(results), indent=2, allow_nan=False), encoding="utf-8")
    (eval_dir / "cross_client_report.md").write_text(
        render_markdown(cells, loco, clients=clients, meta=meta, ae_transfer=transfer), encoding="utf-8")
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-client matrix + leave-one-client-out study (Phase 5).")
    ap.add_argument("--eval-dir", required=True, help="output dir of a finished `evaluation.experiments --run` (e.g. evaluation\\runs\\seed_42)")
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--fed-dir", default=None)
    ap.add_argument("--clients-dir", default=None)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--cleaned", default=None, help="cleaned_cicids2017.parquet (raw features for 'source' scaling)")
    ap.add_argument("--strategies", default="fedavg,fedprox")
    ap.add_argument("--scaling", choices=["both", "source", "target"], default="both")
    ap.add_argument("--detector", default=None, help="override the validation-selected clustering detector")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--loco", action="store_true", help="also run leave-one-client-out (trains FL models: slow)")
    ap.add_argument("--loco-clients", default=None, help="comma-separated held-out clients (default: all)")
    ap.add_argument("--loco-strategy", choices=["fedavg", "fedprox"], default="fedavg")
    ap.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--mu", type=float, default=config.FL_PROXIMAL_MU)
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--ae-transfer", action="store_true",
                    help="add the like-for-like LOCO baseline: another client's local AE + detector refit on the target (no FL training)")
    ap.add_argument("--no-resume", action="store_true", help="retrain LOCO folds even if a checkpoint exists")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = run_cross_client(
        eval_dir=Path(a.eval_dir), clients_dir=Path(a.clients_dir) if a.clients_dir else None,
        schema_path=Path(a.schema) if a.schema else None, cleaned_path=Path(a.cleaned) if a.cleaned else None,
        artifacts_dir=Path(a.artifacts_dir) if a.artifacts_dir else None,
        fed_dir=Path(a.fed_dir) if a.fed_dir else None,
        strategies=[s for s in a.strategies.split(",") if s], scaling=a.scaling, detector=a.detector,
        device=a.device, seed=a.seed, do_loco=a.loco,
        loco_clients=[c for c in a.loco_clients.split(",") if c] if a.loco_clients else None,
        loco_strategy=a.loco_strategy, rounds=a.rounds, local_epochs=a.local_epochs, batch_size=a.batch_size,
        lr=a.lr, mu=a.mu, max_train_rows=a.max_train_rows, resume=not a.no_resume, ae_transfer=a.ae_transfer)
    print(f"wrote {Path(a.eval_dir) / 'cross_client_report.md'}  ({res['wall_seconds']:.0f}s)")
    for paradigm, chk in res["diagonal_check"].items():
        print(f"  diagonal check {paradigm}: " + ", ".join(f"{k} diff={v['abs_diff']:.4f}" for k, v in chk.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
