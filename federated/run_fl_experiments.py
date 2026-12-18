"""Phase 4 experiment runner: Local vs FedAvg vs FedProx with the Phase-3 winning clustering detector.

    python -m federated.run_fl_experiments --rounds 30 --local-epochs 2 --mu 0.05

1. Runs FedAvg and FedProx (single-process simulation) -> ``evaluation/fl_history_{strategy}.json`` and
   ``federated/artifacts/global_autoencoder_{strategy}.pt``.
2. For each setting (local AE from Phase 3 / FedAvg global / FedProx global) and each client: extract 12-D latents
   with that encoder, fit the winning detector LOCALLY on the client's Normal-train latents (clustering never
   leaves the client), calibrate detector + tau_rec on val-Normal, report hybrid metrics on ``test``.
3. Writes ``evaluation/fl_comparison_report.md`` and ``evaluation/fl_comparison_results.json``.

``federated/artifacts/global_autoencoder.pt`` (contract name) = the strategy with the better final mean val PR-AUC
(chosen on val, never on test).
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

import config
from federated.common import set_parameters
from federated.simulation import run_simulation
from models.anomaly_scoring import (DETECTOR_FACTORIES, HybridAnomalyScorer, benchmark_detectors, select_best_detector)
from models.autoencoder import NetworkAutoencoder, evaluate_mse, extract_latents, get_device, load_checkpoint
from models.data import ClientData, client_name

logger = logging.getLogger("fedguard.phase4")
SETTINGS = ("local", "fedavg", "fedprox")


def resolve_detector(requested: str, artifacts_dir: Path) -> Optional[str]:
    """``auto`` -> Phase-3 global winner (``global_clustering_choice.json``); ``None`` -> pick per client on val."""
    if requested != "auto":
        return requested
    p = Path(artifacts_dir) / "global_clustering_choice.json"
    if p.exists():
        return json.loads(p.read_text())["winner"]
    logger.warning("%s not found (run Phase 3 first) - selecting the detector on val per client/setting", p)
    return None


def attach_detector(model: NetworkAutoencoder, data: ClientData, detector: Optional[str], device: torch.device,
                    detector_kwargs: Optional[dict] = None) -> Dict:
    """Local clustering on top of ``model``'s latent space + hybrid scoring; val-calibrated, test-reported."""
    X_tr = data.X_train
    X_val, y_val = data.load("val")
    X_te, y_te = data.load("test")
    Xv_n = X_val[y_val == 0]
    Z_tr, Z_val = extract_latents(model, X_tr, device), extract_latents(model, X_val, device)
    names = (detector,) if detector else config.CLUSTER_DETECTORS
    dets, val_res = benchmark_detectors(Z_tr, Z_val, y_val, names, detector_kwargs=detector_kwargs)
    chosen = detector or select_best_detector(val_res)
    scorer = HybridAnomalyScorer(model, dets[chosen], 0.0, str(device), data.name)
    scorer.calibrate_tau(Xv_n)
    scorer.calibrate_target_fpr(Xv_n, config.TARGET_FPR)
    return {"detector": chosen, "tau_rec": scorer.tau_rec, "val_mse_normal": evaluate_mse(model, Xv_n, device),
            "test_mse_normal": evaluate_mse(model, X_te[y_te == 0], device),
            "val": scorer.evaluate(X_val, y_val), "test": scorer.evaluate(X_te, y_te)}


def evaluate_setting(setting: str, models: Dict[str, NetworkAutoencoder], clients: Sequence[str], *, detector: Optional[str],
                     clients_dir, schema_path, device: torch.device, max_train_rows, detector_kwargs=None) -> Dict:
    out = {}
    for c in clients:
        data = ClientData(c, clients_dir, schema_path, max_train_rows=max_train_rows)
        out[c] = attach_detector(models[c], data, detector, device, detector_kwargs)
    return out


def macro(res: Dict[str, Dict], split: str, section: str, key: str) -> float:
    return float(np.nanmean([r[split][section][key] for r in res.values()]))


def render_report(results: Dict) -> str:
    cfg, st = results["config"], results["settings"]
    md = ["# Phase 4 - Federated comparison: Local vs FedAvg vs FedProx", "",
          f"Rounds: **{cfg['rounds']}**, local epochs: **{cfg['local_epochs']}**, FedProx mu: **{cfg['mu']}**, "
          f"clients: {len(results['clients'])}, clustering detector: **{results['detector_used']}** "
          f"({'Phase-3 global winner' if cfg['detector'] == 'auto' else 'user-selected'}). "
          "Detector thresholds and tau_rec are calibrated on `val` (Normal only); metrics below are on the held-out `test` split.",
          "", "## Hybrid detector (MEDIUM+ = anomaly) - macro average over clients, test split", "",
          "| Setting | F1 | Precision | Recall | PR-AUC | FPR | Rec-only PR-AUC | Mean test MSE (Normal) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s, res in st.items():
        md.append(f"| {s} | {macro(res,'test','hybrid','f1'):.4f} | {macro(res,'test','hybrid','precision'):.4f} | "
                  f"{macro(res,'test','hybrid','recall'):.4f} | {macro(res,'test','hybrid','pr_auc'):.4f} | "
                  f"{macro(res,'test','hybrid','fpr'):.4f} | {macro(res,'test','reconstruction_only','pr_auc'):.4f} | "
                  f"{np.mean([r['test_mse_normal'] for r in res.values()]):.5f} |")
    md += ["", "## Per client (test): F1 / PR-AUC / FPR", "", "| Client | Attack | " + " | ".join(st) + " |",
           "|---|---|" + ":---:|" * len(st)]
    for c in results["clients"]:
        cells = [f"{r[c]['test']['hybrid']['f1']:.3f} / {r[c]['test']['hybrid']['pr_auc']:.3f} / {r[c]['test']['hybrid']['fpr']:.3f}"
                 for r in st.values()]
        md.append(f"| {c} | {config.CLIENT_ATTACKS.get(c, '?')} | " + " | ".join(cells) + " |")
    md += ["", "## Global MSE convergence (example-weighted mean val-Normal MSE across clients)", "",
           "| Round | " + " | ".join(results["history"]) + " |", "|---:|" + "---:|" * len(results["history"])]
    nr = max(len(h["rounds"]) for h in results["history"].values())
    marks = sorted({1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50, nr} & set(range(1, nr + 1)))
    for r in marks:
        md.append(f"| {r} | " + " | ".join(f"{h['rounds'][r-1]['evaluate']['loss']:.5f}" if r <= len(h['rounds']) else "-"
                                          for h in results["history"].values()) + " |")
    if "local" in st:
        md.append(f"\nReference - mean val-Normal MSE of the purely local models: "
                  f"**{np.mean([r['val_mse_normal'] for r in st['local'].values()]):.5f}**.")
    md += ["", "## Communication cost", "", "| Strategy | Down (fit) MB | Up (fit) MB | Down (eval) MB | Total MB |", "|---|---:|---:|---:|---:|"]
    for n, h in results["history"].items():
        b = h["communication_bytes"]
        md.append(f"| {n} | {b['down_fit']/1e6:.2f} | {b['up_fit']/1e6:.2f} | {b['down_eval']/1e6:.2f} | {b['total']/1e6:.2f} |")
    md += ["", f"Selected global model (best final mean val PR-AUC during FL): **{results['selected_global']}**.", ""]
    return "\n".join(md)


def run_experiments(*, rounds: int = config.FL_ROUNDS, local_epochs: int = config.FL_LOCAL_EPOCHS, mu: float = config.FL_PROXIMAL_MU,
                    lr: float = config.AE_LR, batch_size: int = config.AE_BATCH_SIZE, detector: str = "auto",
                    engine: str = "inprocess", device: Optional[str] = None, max_train_rows: Optional[int] = None,
                    clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None, artifacts_dir: Optional[Path] = None,
                    eval_dir: Optional[Path] = None, fed_dir: Optional[Path] = None, detector_kwargs: Optional[dict] = None,
                    settings: Sequence[str] = SETTINGS) -> Dict:
    artifacts_dir, eval_dir, fed_dir = (Path(artifacts_dir or config.ARTIFACTS_DIR), Path(eval_dir or config.EVALUATION_DIR),
                                        Path(fed_dir or config.FED_ARTIFACTS_DIR))
    dev = get_device(device)
    clients = [f"client_{i}" for i in range(1, config.NUM_CLIENTS + 1)]
    det_name = resolve_detector(detector, artifacts_dir)

    models: Dict[str, Dict[str, NetworkAutoencoder]] = {}
    histories: Dict[str, dict] = {}
    for strat in [s for s in settings if s in ("fedavg", "fedprox")]:
        sim = run_simulation(strat, rounds=rounds, local_epochs=local_epochs, mu=mu, lr=lr, batch_size=batch_size, engine=engine,
                             clients_dir=clients_dir, schema_path=schema_path, device=device, max_train_rows=max_train_rows,
                             history_path=eval_dir / f"fl_history_{strat}.json", model_path=fed_dir / f"global_autoencoder_{strat}.pt")
        histories[strat] = sim["history"]
        g = load_checkpoint(fed_dir / f"global_autoencoder_{strat}.pt", device)
        models[strat] = {c: g for c in clients}          # same global encoder; clustering is fitted per client below
    if "local" in settings:
        try:
            models["local"] = {c: load_checkpoint(artifacts_dir / c / "autoencoder.pt", device) for c in clients}
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{e}. Run `python -m models.train_local_baseline --all-clients` (Phase 3) first.") from e

    results_settings = {s: evaluate_setting(s, models[s], clients, detector=det_name, clients_dir=clients_dir,
                                            schema_path=schema_path, device=dev, max_train_rows=max_train_rows,
                                            detector_kwargs=detector_kwargs) for s in settings}
    final_pr = {s: histories[s]["rounds"][-1]["evaluate"]["metrics"].get("val_pr_auc", float("nan")) for s in histories}
    selected = max(final_pr, key=lambda k: -1 if np.isnan(final_pr[k]) else final_pr[k]) if final_pr else None
    if selected:
        fed_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(fed_dir / f"global_autoencoder_{selected}.pt", fed_dir / "global_autoencoder.pt")
    used = det_name or "per-client best on val"
    results = {"config": {"rounds": rounds, "local_epochs": local_epochs, "mu": mu, "lr": lr, "batch_size": batch_size,
                          "detector": detector, "engine": engine, "max_train_rows": max_train_rows, "scaled_clip": config.SCALED_CLIP},
               "clients": clients, "detector_used": used, "settings": results_settings, "history": histories,
               "final_val_pr_auc": final_pr, "selected_global": selected}
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "fl_comparison_results.json").write_text(json.dumps(results, indent=2, default=float))
    (eval_dir / "fl_comparison_report.md").write_text(render_report(results))
    return results


def main(argv: Optional[List[str]] = None) -> Dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--mu", type=float, default=config.FL_PROXIMAL_MU)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--detector", choices=("auto",) + config.CLUSTER_DETECTORS, default="auto")
    ap.add_argument("--engine", choices=("inprocess", "ray"), default="inprocess")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--skip-local", action="store_true", help="skip the Phase-3 local baseline column")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    res = run_experiments(rounds=a.rounds, local_epochs=a.local_epochs, mu=a.mu, lr=a.lr, batch_size=a.batch_size,
                          detector=a.detector, engine=a.engine, device=a.device, max_train_rows=a.max_train_rows,
                          settings=("fedavg", "fedprox") if a.skip_local else SETTINGS)
    logger.info("report: %s", config.EVALUATION_DIR / "fl_comparison_report.md")
    return res


if __name__ == "__main__":
    main()
