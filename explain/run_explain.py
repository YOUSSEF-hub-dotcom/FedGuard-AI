"""Explain a client's local hybrid detector with SHAP and exact reconstruction attribution.

    python -m explain.run_explain --eval-dir evaluation\\runs\\seed_42 --client client_1

Uses the artifacts of a finished ``python -m evaluation.experiments --run`` (no training).  For every attack family
(and for Normal, i.e. what drives false alarms) it explains ``--per-family`` random test flows and writes
``<eval-dir>/explain/<client>/explain_results.json`` and ``explain_report.md``.  Roughly 0.25 s per explained flow on CPU.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

import config
from evaluation.cross_client import resolve_dirs
from evaluation.metrics import detection_metrics
from evaluation.reports import json_safe
from explain.scores import (background_summary, hybrid_score_fn, permutation_shap, reconstruction_feature_errors)
from explain.summary import overlap_with_normal, render_markdown, separability, summarise_group
from models.anomaly_scoring import HybridAnomalyScorer
from models.data import ClientData

logger = logging.getLogger("fedguard.explain")


def run_explain(*, eval_dir: Path, client: str = "client_1", artifacts_dir: Optional[Path] = None,
                clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                families: Optional[Sequence[str]] = None, per_family: int = 200, background_k: int = 10,
                permutations: int = 6, top_k: int = 10, seed: int = config.RANDOM_SEED,
                device: Optional[str] = None, max_train_rows: Optional[int] = None,
                max_normal_for_auc: int = 30000, out_dir: Optional[Path] = None) -> dict:
    t0 = time.perf_counter()
    eval_dir = Path(eval_dir)
    local_dir, _, _ = resolve_dirs(eval_dir, artifacts_dir, None)
    clients_root = Path(clients_dir or config.CLIENTS_DIR)
    schema_file = Path(schema_path or (config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    scorer = HybridAnomalyScorer.load(local_dir / client, device)
    data = ClientData(client, clients_root, schema_file, max_train_rows=max_train_rows, seed=seed)
    names = list(data.features)
    X_test, y_test = data.load("test")
    cats = pd.read_parquet(data.dir / "test.parquet", columns=[config.ATTACK_CAT_COL])[config.ATTACK_CAT_COL].to_numpy()
    X_val, y_val = data.load("val")
    rng = np.random.default_rng(seed)

    present = [f for f in config.CLASS_ORDER if f != config.NORMAL and (cats == f).any()]
    families = [f for f in (families or present) if (cats == f).any()]
    normal_idx = np.where(y_test == 0)[0]

    # 1) detection summary on the FULL test split (as deployed) and single-feature separability
    full = scorer.score_arrays(X_test)
    detection: dict[str, dict] = {}
    sep: dict[str, dict] = {}
    normal_sub = X_test[rng.choice(normal_idx, min(max_normal_for_auc, len(normal_idx)), replace=False)]
    for fam in families:
        mask = (cats == fam) | (y_test == 0)
        m = detection_metrics(y_test[mask], full["hybrid_score"][mask], full["is_anomaly"][mask])
        detection[fam] = {"n": int((cats == fam).sum()), **{k: float(m[k]) for k in ("recall", "roc_auc", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")}}
        sep[fam] = separability(X_test[cats == fam], normal_sub, names, k=5)
    sep[config.NORMAL] = {"max_auc": float("nan"), "top": []}

    # 2) explain a random sample of every group
    pool = X_val[y_val == 0]
    background = background_summary(pool[rng.choice(len(pool), min(2000, len(pool)), replace=False)], background_k, seed)
    f = hybrid_score_fn(scorer)
    groups: dict[str, dict] = {}
    worst_additivity = 0.0
    for name in [config.NORMAL] + list(families):
        idx = np.where(cats == name)[0] if name != config.NORMAL else normal_idx
        idx = rng.choice(idx, min(per_family, len(idx)), replace=False)
        X = X_test[idx]
        values, base = permutation_shap(f, X, background, permutations=permutations, seed=seed)
        worst_additivity = max(worst_additivity, float(np.abs(base + values.sum(axis=1) - f(X)).max()))
        groups[name] = summarise_group(values, reconstruction_feature_errors(scorer.model, X, scorer.device), names, top_k)
        logger.info("explained %-12s n=%d (top SHAP feature: %s)", name, len(idx), groups[name]["shap_top"][0]["feature"])

    results = {"meta": {"client": client, "seed": seed, "per_family": per_family, "background_k": background_k,
                        "permutations": permutations, "top_k": top_k, "n_features": len(names),
                        "max_shap_additivity_error": worst_additivity, "wall_seconds": round(time.perf_counter() - t0, 1)},
               "feature_names": names, "detection": detection, "separability": sep, "groups": groups,
               "overlap_with_normal": overlap_with_normal(groups, top_k)}
    out = Path(out_dir or eval_dir / "explain" / client)
    out.mkdir(parents=True, exist_ok=True)
    (out / "explain_results.json").write_text(json.dumps(json_safe(results), indent=2, allow_nan=False), encoding="utf-8")
    (out / "explain_report.md").write_text(render_markdown(results), encoding="utf-8")
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SHAP + reconstruction attribution for a client's local detector.")
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--client", default="client_1")
    ap.add_argument("--artifacts-dir", default=None)
    ap.add_argument("--clients-dir", default=None)
    ap.add_argument("--schema", default=None)
    ap.add_argument("--families", default=None, help="comma-separated subset (default: every family present in the test split)")
    ap.add_argument("--per-family", type=int, default=200, help="flows explained per group (SHAP cost ~0.25 s each)")
    ap.add_argument("--background", type=int, default=10, help="k-means centroids of Normal flows used as SHAP background")
    ap.add_argument("--permutations", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train-rows", type=int, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = run_explain(eval_dir=Path(a.eval_dir), client=a.client, artifacts_dir=Path(a.artifacts_dir) if a.artifacts_dir else None,
                      clients_dir=Path(a.clients_dir) if a.clients_dir else None, schema_path=Path(a.schema) if a.schema else None,
                      families=[x for x in a.families.split(",") if x] if a.families else None, per_family=a.per_family,
                      background_k=a.background, permutations=a.permutations, top_k=a.top_k, seed=a.seed,
                      device=a.device, max_train_rows=a.max_train_rows)
    print(f"wrote {Path(a.eval_dir) / 'explain' / a.client / 'explain_report.md'}  ({res['meta']['wall_seconds']}s, "
          f"max SHAP additivity error {res['meta']['max_shap_additivity_error']:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
