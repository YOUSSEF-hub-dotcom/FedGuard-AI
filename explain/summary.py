"""Torch-free summaries of feature attributions (importance tables, agreement, separability, markdown).

Terminology
-----------
* **SHAP attribution** - Shapley values of the *deployed* ``hybrid_score = max(rec/tau, cluster/threshold)`` with
  respect to the 63 scaled input features (PermutationExplainer, Normal background). Positive = pushes the score up.
* **Reconstruction attribution** - the exact additive decomposition of the autoencoder MSE:
  ``MSE = mean_j (x_j - xhat_j)^2`` so feature j contributes ``(x_j - xhat_j)^2 / d``; reported as a share of the total.
* **Single-feature AUC** - how well ONE scaled feature separates a family from Normal on the full test split
  (direction-free: ``max(auc, 1 - auc)``). Low values everywhere mean no single flow statistic carries the signal.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import rankdata, spearmanr


def mean_abs(values: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(values, dtype=np.float64)).mean(axis=0)


def top_k_features(importance: np.ndarray, names: Sequence[str], k: int = 10) -> list[dict]:
    """The ``k`` most important features with their share of the total importance."""
    imp = np.asarray(importance, dtype=np.float64)
    total = float(imp.sum())
    order = np.argsort(-imp, kind="stable")[:k]
    return [{"feature": names[i], "value": float(imp[i]), "share": float(imp[i] / total) if total > 0 else float("nan")}
            for i in order]


def spearman_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation of two importance vectors (nan if either is constant)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def jaccard_top_k(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    """Jaccard overlap of the top-``k`` feature sets of two importance vectors."""
    ta, tb = set(np.argsort(-np.asarray(a))[:k].tolist()), set(np.argsort(-np.asarray(b))[:k].tolist())
    return len(ta & tb) / len(ta | tb)


def single_feature_auc(X_pos: np.ndarray, X_neg: np.ndarray) -> np.ndarray:
    """Per-column ROC-AUC (Mann-Whitney) of ``X_pos`` versus ``X_neg``; > 0.5 means larger values in ``X_pos``."""
    X_pos, X_neg = np.asarray(X_pos, dtype=np.float64), np.asarray(X_neg, dtype=np.float64)
    n_pos, n_neg = len(X_pos), len(X_neg)
    if n_pos == 0 or n_neg == 0:
        return np.full(X_pos.shape[1] if X_pos.ndim == 2 else 0, np.nan)
    ranks = rankdata(np.vstack([X_pos, X_neg]), axis=0)            # average ranks handle ties
    return (ranks[:n_pos].sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def separability(X_pos: np.ndarray, X_neg: np.ndarray, names: Sequence[str], k: int = 5) -> dict:
    auc = single_feature_auc(X_pos, X_neg)
    directional = np.maximum(auc, 1.0 - auc)
    order = np.argsort(-directional, kind="stable")[:k]
    return {"max_auc": float(directional.max()) if directional.size else float("nan"),
            "top": [{"feature": names[i], "auc": float(directional[i]), "higher_in_family": bool(auc[i] > 0.5)} for i in order]}


def summarise_group(shap_values: np.ndarray, recon_errors: np.ndarray, names: Sequence[str], k: int = 10) -> dict:
    """Importance tables of one group of flows (a family or Normal)."""
    shap_values = np.asarray(shap_values, dtype=np.float64)
    recon = np.asarray(recon_errors, dtype=np.float64)
    shap_imp = mean_abs(shap_values)
    share = recon / np.clip(recon.sum(axis=1, keepdims=True), 1e-12, None)          # per-flow share of the MSE
    recon_imp = share.mean(axis=0)
    signed = shap_values.mean(axis=0)
    top = top_k_features(shap_imp, names, k)
    for row in top:
        row["mean_signed"] = float(signed[names.index(row["feature"])])
    return {"n": int(len(shap_values)), "shap_top": top, "recon_top": top_k_features(recon_imp, names, k),
            "shap_vs_recon_spearman": spearman_agreement(shap_imp, recon_imp),
            "top5_shap_mass": float(np.sort(shap_imp)[::-1][:5].sum() / shap_imp.sum()) if shap_imp.sum() > 0 else float("nan"),
            "shap_importance": shap_imp.tolist(), "recon_importance": recon_imp.tolist()}


def overlap_with_normal(groups: Mapping[str, Mapping[str, Any]], k: int = 10, normal: str = "Normal") -> dict:
    """Jaccard overlap between each family's top-k SHAP features and Normal's (what drives false alarms)."""
    if normal not in groups:
        return {}
    ref = np.asarray(groups[normal]["shap_importance"])
    return {fam: jaccard_top_k(np.asarray(g["shap_importance"]), ref, k) for fam, g in groups.items() if fam != normal}


def _f(v: Optional[float], digits: int = 3) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{digits}f}"


def render_markdown(results: Mapping[str, Any]) -> str:
    meta = results.get("meta", {})
    k = int(meta.get("top_k", 10))
    L = ["# FedGuard AI - Explainability report", "",
         ", ".join(f"{key}: `{value}`" for key, value in meta.items() if key != "feature_names"), "",
         "SHAP attributions explain the **deployed hybrid score** (`max(rec/tau, cluster/threshold)`; > 1 means flagged) "
         "of this client's local model on its test flows, against a background of typical Normal flows "
         "(PermutationExplainer). *Reconstruction share* is the exact decomposition of the autoencoder MSE. "
         "*Single-feature AUC* says how well one scaled feature alone separates the family from Normal.", ""]
    det = results.get("detection", {})
    if det:
        L += ["## Detection summary on the full test split of this client", "",
              "| Family | test flows | flagged as deployed (recall) | ROC-AUC vs Normal | TPR@1%FPR | TPR@5%FPR | best single-feature AUC | top-10 SHAP overlap with Normal |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        sep, ov = results.get("separability", {}), results.get("overlap_with_normal", {})
        for fam, d in det.items():
            L.append(f"| {fam} | {d['n']:,} | {_f(d.get('recall'))} | {_f(d.get('roc_auc'))} | {_f(d.get('tpr_at_1pct_fpr'))} | "
                     f"{_f(d.get('tpr_at_5pct_fpr'))} | {_f((sep.get(fam) or {}).get('max_auc'))} | {_f(ov.get(fam))} |")
        L.append("")
    for name, g in results.get("groups", {}).items():
        title = "Normal flows (what drives false alarms)" if name == "Normal" else name
        L += [f"## {title}", "", f"{g['n']} flows explained. Rank agreement between SHAP and reconstruction attribution "
              f"(Spearman): {_f(g['shap_vs_recon_spearman'])}; share of total |SHAP| in the top-5 features: {_f(g['top5_shap_mass'])}.", "",
              "| # | SHAP top features (mean abs, share, mean sign) | Reconstruction top features (share of MSE) | "
              "Best single features (AUC vs Normal) |", "|---:|---|---|---|"]
        seps = (results.get("separability", {}).get(name) or {}).get("top", [])
        for i in range(k):
            s = g["shap_top"][i] if i < len(g["shap_top"]) else None
            r = g["recon_top"][i] if i < len(g["recon_top"]) else None
            a = seps[i] if i < len(seps) else None
            L.append(f"| {i + 1} | " + (f"`{s['feature']}` {s['value']:.3f}, {100 * s['share']:.1f} %, {'+' if s['mean_signed'] >= 0 else '-'}" if s else "") +
                     " | " + (f"`{r['feature']}` {100 * r['share']:.1f} %" if r else "") +
                     " | " + (f"`{a['feature']}` {a['auc']:.3f}" if a else "") + " |")
        L.append("")
    L += ["## How to read this", "",
          "* A family whose **best single-feature AUC is low** and whose **top SHAP features overlap strongly with Normal's** "
          "does not stand out in the flow statistics the detector sees. The overlap column is only informative when "
          "Normal's own top features are not globally dominant: if the SAME few features top every group (as happens when a "
          "handful of high-variance features dominate the scaled space, see `train_variance` in each client's `stats.json`), "
          "the overlap is high for every family, detected or not, and says nothing.",
          "* A high single-feature AUC does not mean the family is an *outlier*: AUC measures a direction learned from labels, "
          "while a Normal-only detector can only flag flows far from the Normal bulk.",
          "* SHAP and reconstruction rankings that **disagree** point to the cluster (latent-distance) component "
          "driving the score rather than the reconstruction error.",
          "* Attributions describe the model, not causality: correlated flow features share credit.", ""]
    return "\n".join(L)
