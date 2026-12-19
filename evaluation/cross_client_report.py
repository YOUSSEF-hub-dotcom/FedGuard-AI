"""Phase 5 - torch-free aggregation/rendering for the cross-client generalisation study.

Data layout produced by ``evaluation.cross_client``::

    cells[paradigm][scaling][source][target] -> metrics dict
        paradigm : "local_only" | "fedavg" | "fedprox" | "centralized"
        scaling  : "source" -> the source client's own scaler is applied to the target's RAW flows
                               (the whole pipeline of site i is shipped to site j);
                   "target" -> the target's stored features are used (site j normalises with its own scaler)
        source   : the client whose (AE, detector, thresholds) is deployed; "pooled" for the centralized scorer
        target   : the client whose TEST split is scored

    loco[strategy][held_out] -> {"metrics": ..., "per_attack_family": ...}

``own``   = source == target (the usual per-client evaluation),
``other`` = source != target (the model is deployed on a different client's traffic).

Metric notes: ``fpr`` and ``recall`` are *as deployed* (thresholds calibrated on the SOURCE client's
validation Normal data, never re-tuned on the target), so ``fpr`` drifting away from 5 % is exactly the
false-alarm cost of moving the model. ``tpr_at_*pct_fpr`` and ``roc_auc`` are threshold-free (ranking quality).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

POOLED = "pooled"
SCALING_MODES: tuple[str, ...] = ("source", "target")
METRIC_KEYS: tuple[str, ...] = ("fpr", "recall", "f1", "roc_auc", "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")
SUMMARY_KEYS: tuple[str, ...] = ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "roc_auc", "f1")
PARADIGM_ORDER: tuple[str, ...] = ("local_only", "fedavg", "fedprox", "centralized")
LOCO_SYSTEMS: tuple[str, ...] = ("local_own", "local_zero_shot", "fed_all5", "fed_loco")
PERCENT_KEYS = {"fpr", "recall", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr"}


def _finite_mean(values: Iterable[Optional[float]]) -> float:
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def own_vs_other(matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
                 keys: Sequence[str] = METRIC_KEYS) -> dict:
    """Mean of each metric over diagonal ("own") and off-diagonal ("other") cells of ``matrix[source][target]``.

    For the pooled centralized scorer there is no notion of "other": every cell is a client's own-distribution
    test split, so everything is reported under ``own``.
    """
    own: dict[str, list] = {k: [] for k in keys}
    other: dict[str, list] = {k: [] for k in keys}
    n_own = n_other = 0
    for source, row in matrix.items():
        for target, cell in row.items():
            is_own = source == POOLED or source == target
            n_own += is_own
            n_other += not is_own
            for k in keys:
                (own if is_own else other)[k].append(cell.get(k))
    result = {"own": {k: _finite_mean(v) for k, v in own.items()}, "n_own": int(n_own),
              "other": {k: _finite_mean(v) for k, v in other.items()}, "n_other": int(n_other)}
    result["gap"] = {k: (result["other"][k] - result["own"][k])
                     if n_other and math.isfinite(result["other"][k]) and math.isfinite(result["own"][k])
                     else float("nan") for k in keys}
    return result


def summarise(cells: Mapping[str, Mapping[str, Mapping]]) -> dict:
    """``summary[paradigm][scaling]`` -> :func:`own_vs_other` of that matrix."""
    return {paradigm: {scaling: own_vs_other(matrix) for scaling, matrix in by_scaling.items()}
            for paradigm, by_scaling in cells.items()}


def loco_comparison(cells: Mapping[str, Mapping[str, Mapping]], loco: Mapping[str, Mapping[str, Mapping]],
                    strategy: str, keys: Sequence[str] = METRIC_KEYS) -> dict:
    """Per held-out client: local_own, local_zero_shot, fed_all5 and fed_loco metrics.

    * ``local_own``       - local AE trained on the client's own data, evaluated on its own test split;
    * ``local_zero_shot`` - mean over OTHER clients' local scorers deployed on this client (source scaler);
    * ``fed_all5``        - global ``strategy`` AE trained on ALL five clients (incl. this one);
    * ``fed_loco``        - global AE trained WITHOUT this client; only its detector/thresholds see the client's data.
    """
    out: dict[str, dict] = {}
    # 'source' scaling is the faithful "ship the pipeline" semantics; fall back to 'target' (the diagonal is identical
    # in both modes) when the raw features needed for 'source' were not available.
    local = (cells.get("local_only") or {}).get("source") or (cells.get("local_only") or {}).get("target") or {}
    fed = (cells.get(strategy) or {}).get("source") or (cells.get(strategy) or {}).get("target") or {}
    for held_out, res in (loco.get(strategy) or {}).items():
        row: dict[str, dict] = {"fed_loco": {k: (res.get("metrics") or {}).get(k, float("nan")) for k in keys}}
        if held_out in local and held_out in local[held_out]:
            row["local_own"] = {k: local[held_out][held_out].get(k, float("nan")) for k in keys}
            others = [local[s][held_out] for s in local if s != held_out and held_out in local[s]]
            if others:
                row["local_zero_shot"] = {k: _finite_mean(c.get(k) for c in others) for k in keys}
        if held_out in fed and held_out in fed[held_out]:
            row["fed_all5"] = {k: fed[held_out][held_out].get(k, float("nan")) for k in keys}
        out[held_out] = row
    return out


def _fmt(key: str, value: Optional[float]) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{100 * float(value):.1f}%" if key in PERCENT_KEYS else f"{float(value):.3f}"


def _matrix_table(matrix: Mapping[str, Mapping[str, Mapping]], key: str, clients: Sequence[str]) -> list[str]:
    head = "| source \\ target | " + " | ".join(clients) + " |"
    lines = [head, "|---|" + "---:|" * len(clients)]
    for source, row in matrix.items():
        cells = []
        for target in clients:
            v = (row.get(target) or {}).get(key)
            txt = _fmt(key, v)
            cells.append(f"**{txt}**" if source == target else txt)
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    return lines


def render_markdown(cells: Mapping[str, Mapping[str, Mapping]], loco: Optional[Mapping[str, Mapping]] = None,
                    *, clients: Sequence[str], meta: Optional[Mapping[str, Any]] = None) -> str:
    summary = summarise(cells)
    meta = dict(meta or {})
    L = ["# FedGuard AI - Cross-client Generalisation Study (Phase 5)", ""]
    if meta:
        L += [", ".join(f"{k}: `{v}`" for k, v in meta.items()), ""]
    L += [
        "Each model is evaluated on the **test split of every client**. *Own* = the usual evaluation "
        "(source == target); *other* = the model/pipeline of one client deployed on another client's traffic. "
        "`fpr` and `recall` are **as deployed** (thresholds calibrated on the source client's validation Normal "
        "data and never re-tuned), so an FPR above 5 % is the false-alarm cost of moving the model; "
        "`TPR@1%/5% FPR` and `ROC-AUC` are threshold-free ranking quality.", "",
        "Scaling modes: **source** = the source client's scaler is applied to the target's raw flows "
        "(the whole preprocessing+model pipeline is shipped); **target** = the target normalises with its own "
        "scaler (site-adaptive), which is how federated clients actually feed the shared autoencoder.", ""]
    for scaling in SCALING_MODES:
        rows = [(p, summary[p][scaling]) for p in PARADIGM_ORDER if p in summary and scaling in summary[p]]
        if not rows:
            continue
        L += [f"## Summary - scaling = `{scaling}`", "",
              "| Paradigm | FPR own | FPR other | TPR@1%FPR own | other | TPR@5%FPR own | other | ROC-AUC own | other | F1 own | other |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p, s in rows:
            cols = []
            for k in SUMMARY_KEYS:
                cols += [_fmt(k, s["own"][k]), _fmt(k, s["other"][k]) if s["n_other"] else "n/a"]
            L.append(f"| {p} | " + " | ".join(cols) + " |")
        L.append("")
    for scaling in SCALING_MODES:
        for p in PARADIGM_ORDER:
            matrix = (cells.get(p) or {}).get(scaling)
            if not matrix:
                continue
            L += [f"## Matrices - {p} (scaling = `{scaling}`)", "", "**FPR as deployed** (target: 5 %; diagonal in bold)", ""]
            L += _matrix_table(matrix, "fpr", clients) + ["", "**TPR @ 5 % FPR** (threshold-free)", ""]
            L += _matrix_table(matrix, "tpr_at_5pct_fpr", clients) + ["", "**TPR @ 1 % FPR** (threshold-free)", ""]
            L += _matrix_table(matrix, "tpr_at_1pct_fpr", clients) + [""]
    for strategy, per_client in (loco or {}).items():
        table = loco_comparison(cells, {strategy: per_client}, strategy)
        if not table:
            continue
        L += [f"## Leave-one-client-out - {strategy}", "",
              "`fed_loco` = global autoencoder trained WITHOUT the held-out client (only its detector/thresholds use that "
              "client's Normal data); `fed_all5` = same strategy trained on all five clients; `local_own` = autoencoder "
              "trained on the client's own data; `local_zero_shot` = other clients' local pipelines deployed on it "
              "(mean over sources).", ""]
        for key in ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "roc_auc", "f1"):
            L += [f"**{key}**", "", "| held-out client | " + " | ".join(LOCO_SYSTEMS) + " |",
                  "|---|" + "---:|" * len(LOCO_SYSTEMS)]
            for held_out, row in table.items():
                L.append(f"| {held_out} | " + " | ".join(_fmt(key, (row.get(s) or {}).get(key)) for s in LOCO_SYSTEMS) + " |")
            means = [_fmt(key, _finite_mean((row.get(s) or {}).get(key) for row in table.values())) for s in LOCO_SYSTEMS]
            L += ["| **mean** | " + " | ".join(f"**{m}**" for m in means) + " |", ""]
    L += ["## Caveats", "",
          "* A single seed: differences of a few points are within the seed-to-seed noise measured in the multi-seed "
          "report (federated F1 std up to ~0.09). Treat only large, consistent gaps as findings.",
          "* LOCO folds are trained with the in-process reference FL engine; `fed_all5` comes from the main run's engine. "
          "Compare `fed_loco` vs `fed_all5` with that in mind.",
          "* Test Normal flows of every client come from the same capture blocks used to build the clients; "
          "this study measures cross-*client* transfer, not future-time drift.", ""]
    return "\n".join(L)
