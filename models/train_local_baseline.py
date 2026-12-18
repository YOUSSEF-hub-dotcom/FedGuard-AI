"""Phase 3 runner: local Autoencoder + 3-way clustering benchmark per client.

    python -m models.train_local_baseline --client-id 1
    python -m models.train_local_baseline --all-clients --epochs 30

Artifacts per client (``models/artifacts/client_i/``): autoencoder.pt, model_config.json, kmeans.joblib,
dbscan.joblib, hdbscan.joblib, scorer_config.json. Aggregates: ``evaluation/local_baseline_results.json``,
``evaluation/clustering_comparison.md``, ``models/artifacts/global_clustering_choice.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np

import config
from models.anomaly_scoring import (HybridAnomalyScorer, benchmark_detectors, comparison_table_md,
                                    select_best_detector)
from models.autoencoder import (NetworkAutoencoder, TrainConfig, extract_latents, get_device, save_checkpoint,
                                train_autoencoder)
from models.data import ClientData, client_name

logger = logging.getLogger("fedguard.phase3")


def run_client(client_id, *, train_cfg: Optional[TrainConfig] = None, clients_dir: Optional[Path] = None,
               schema_path: Optional[Path] = None, artifacts_dir: Optional[Path] = None,
               max_train_rows: Optional[int] = None, select_metric: str = config.SELECTION_METRIC,
               detectors: Sequence[str] = config.CLUSTER_DETECTORS, detector_kwargs: Optional[dict] = None,
               calib_percentile: float = config.CLUSTER_CALIB_PERCENTILE) -> Dict:
    train_cfg = train_cfg or TrainConfig()
    name = client_name(client_id)
    out_dir = Path(artifacts_dir or config.ARTIFACTS_DIR) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    data = ClientData(name, clients_dir, schema_path, max_train_rows=max_train_rows)
    X_tr, (X_val, y_val), (X_te, y_te) = data.X_train, data.load("val"), data.load("test")
    X_val_n = X_val[y_val == 0]

    # 1) Autoencoder on Normal-only train, early stopping on val-Normal
    model, hist = train_autoencoder(X_tr, X_val_n, NetworkAutoencoder(X_tr.shape[1]), train_cfg, verbose=False)
    save_checkpoint(model, out_dir / "autoencoder.pt")
    dev = get_device(train_cfg.device)

    # 2) 3-way clustering benchmark in the 12-D latent space
    Z_tr, Z_val, Z_te = (extract_latents(model, x, dev) for x in (X_tr, X_val, X_te))
    dets, val_res = benchmark_detectors(Z_tr, Z_val, y_val, detectors, calib_percentile, detector_kwargs)
    winner = select_best_detector(val_res, select_metric)
    for n, d in dets.items():
        joblib.dump(d, out_dir / f"{n}.joblib")

    # 3) Hybrid scorer with the winner; tau_rec from val-Normal; val + test reporting
    scorer = HybridAnomalyScorer(model, dets[winner], 0.0, train_cfg.device, name)
    scorer.calibrate_tau(X_val_n)
    scorer.calibrate_target_fpr(X_val_n, config.TARGET_FPR)
    val_h, test_h = scorer.evaluate(X_val, y_val), scorer.evaluate(X_te, y_te)
    scorer.save_config(out_dir, extra={"selection_metric": select_metric, "val_benchmark": val_res})
    logger.info("%s winner=%s val_f1=%.4f hybrid_test_f1=%.4f", name, winner, val_res[winner]["f1"],
                test_h["hybrid"]["f1"])
    return {"client": name, "n_train": int(len(X_tr)), "n_val": int(len(X_val)), "n_test": int(len(X_te)),
            "autoencoder": {k: hist[k] for k in ("epochs_run", "best_epoch", "best_val_loss", "train_seconds", "device")}
            | {"train_loss": hist["train_loss"], "val_loss": hist["val_loss"]},
            "val_benchmark": val_res, "winner": winner, "tau_rec": scorer.tau_rec,
            "hybrid_val": val_h, "hybrid_test": test_h}


def choose_global_winner(clients: Dict[str, Dict], metric: str = config.SELECTION_METRIC) -> Dict:
    """Global pick = detector with the best mean val metric across clients (tie-break: other metric)."""
    names = list(next(iter(clients.values()))["val_benchmark"])
    mean = {n: {m: float(np.nanmean([c["val_benchmark"][n][m] for c in clients.values()]))
                for m in ("f1", "pr_auc", "fpr", "latency_ms_per_1k")} for n in names}
    return {"winner": select_best_detector(mean, metric), "metric": metric, "mean_val_metrics": mean,
            "client_votes": dict(Counter(c["winner"] for c in clients.values()))}


def write_reports(results: Dict, eval_dir: Path, artifacts_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "local_baseline_results.json").write_text(json.dumps(results, indent=2, default=float))
    (artifacts_dir / "global_clustering_choice.json").write_text(json.dumps(results["global"], indent=2))
    cl, g = results["clients"], results["global"]
    md = ["# Clustering comparison - K-Means vs DBSCAN vs HDBSCAN (12-D latent space)", "",
          f"Selection metric: **{g['metric']}** on each client's `val` split (tie-break: the other of F1 / PR-AUC). "
          f"Detector thresholds are calibrated on val-Normal latents only (percentile {config.CLUSTER_CALIB_PERCENTILE}); "
          "latency = ms per 1000 flows (best of 3).", "",
          comparison_table_md({c: r["val_benchmark"] for c, r in cl.items()}, {c: r["winner"] for c, r in cl.items()}),
          "### Mean over clients (val)", "", "| Detector | F1 | PR-AUC | FPR | Latency ms/1k |", "|---|---:|---:|---:|---:|"]
    for n, m in g["mean_val_metrics"].items():
        md.append(f"| {n} | {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['latency_ms_per_1k']:.3f} |")
    md += ["", f"**Global winner: `{g['winner']}`** (per-client votes: {g['client_votes']}).", "",
           "### Hybrid scorer on `test` (client winner + reconstruction error)", "",
           "| Client | Winner | Hybrid F1 | Hybrid PR-AUC | Hybrid FPR | Rec-only F1 | Cluster-only F1 | HIGH precision |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c, r in cl.items():
        t = r["hybrid_test"]
        md.append(f"| {c} | {r['winner']} | {t['hybrid']['f1']:.4f} | {t['hybrid']['pr_auc']:.4f} | {t['hybrid']['fpr']:.4f} | "
                  f"{t['reconstruction_only']['f1']:.4f} | {t['cluster_only']['f1']:.4f} | {t['high_only']['precision']:.4f} |")
    (eval_dir / "clustering_comparison.md").write_text("\n".join(md) + "\n")


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--client-id", type=int, choices=range(1, config.NUM_CLIENTS + 1))
    g.add_argument("--all-clients", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.AE_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--patience", type=int, default=config.AE_PATIENCE)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--max-train-rows", type=int, default=None, help="subsample Normal train rows (fast runs)")
    ap.add_argument("--select-by", choices=("f1", "pr_auc"), default=config.SELECTION_METRIC)
    ap.add_argument("--calib-percentile", type=float, default=config.CLUSTER_CALIB_PERCENTILE)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, patience=a.patience, device=a.device)
    ids = list(range(1, config.NUM_CLIENTS + 1)) if a.all_clients else [a.client_id]
    out_path = config.EVALUATION_DIR / "local_baseline_results.json"
    prev = json.loads(out_path.read_text())["clients"] if (out_path.exists() and not a.all_clients) else {}
    clients = dict(prev)                                 # single-client runs merge into the existing report
    for i in ids:
        clients[client_name(i)] = run_client(i, train_cfg=cfg, max_train_rows=a.max_train_rows,
                                             select_metric=a.select_by, calib_percentile=a.calib_percentile)
    clients = dict(sorted(clients.items()))
    results = {"config": {"train": vars(cfg), "select_by": a.select_by, "calib_percentile": a.calib_percentile,
                          "scaled_clip": config.SCALED_CLIP, "max_train_rows": a.max_train_rows},
               "clients": clients, "global": choose_global_winner(clients, a.select_by)}
    write_reports(results, config.EVALUATION_DIR, config.ARTIFACTS_DIR)
    logger.info("global clustering winner: %s", results["global"]["winner"])
    return results


if __name__ == "__main__":
    main()
