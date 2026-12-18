"""Publication-ready Phase 6 Markdown and machine-readable JSON reporting."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

import config

REPORT_NAME = "final_evaluation_report.md"
JSON_NAME = "all_experiments.json"


def json_safe(value: Any) -> Any:
    """Convert NumPy/path values and non-finite floats into strict JSON-compatible data."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _value(row: Mapping[str, Any], key: str, digits: int = 4) -> str:
    v = row.get(key)
    if v is None:
        return "—"
    try:
        n = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{n:.{digits}f}" if math.isfinite(n) else "—"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(headers) - 1)) + "|"]
    lines.extend("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows)
    return lines


def render_markdown(results: Mapping[str, Any]) -> str:
    """Render all five mandatory comparison tables, even when an input artifact is absent."""
    cfg = results.get("config", {})
    comparisons = results.get("comparisons", {})
    lines: list[str] = [
        "# FedGuard-AI — Phase 6 Final Evaluation",
        "",
        f"- Data source: **{results.get('data_source', 'not recorded')}**",
        f"- Evaluation split: **client-isolated `test.parquet` only**",
        f"- Organizations: **{results.get('num_clients', config.NUM_CLIENTS)}**",
        f"- Random seed: **{cfg.get('seed', config.RANDOM_SEED)}**",
        "- Test labels are accessed only after prediction; model selection and calibration use `val` only.",
        "",
        "> PR-AUC is reported as average precision. Macro metrics are unweighted means of the five client-level rates; confusion counts are pooled separately.",
        "",
    ]

    # 1. Clustering detector comparison
    cl = comparisons.get("clustering", {})
    lines += ["## 1. Clustering comparison — K-Means vs DBSCAN vs HDBSCAN", "",
              "Validation metrics are used for detector selection; the held-out test split is not used to select the winner.", ""]
    cl_rows = []
    for name in ("kmeans", "dbscan", "hdbscan"):
        row = (cl.get("detectors") or {}).get(name, {})
        cl_rows.append([name, _value(row, "f1"), _value(row, "pr_auc"), _value(row, "fpr"),
                        _value(row, "latency_ms_per_1k", 3), "YES" if cl.get("winner") == name else ""])
    lines += _table(["Detector", "Macro val F1", "Macro val PR-AUC", "Macro val FPR", "Latency (ms/1k)", "Selected"], cl_rows)
    lines += ["", f"**Selected winner:** `{cl.get('winner', 'not available')}`. {cl.get('justification', 'No clustering artifacts were available.')}", ""]

    # 2. Training paradigm comparison
    tp = comparisons.get("training_paradigm", {})
    lines += ["## 2. Training paradigm — Local-only vs Centralized reference vs Federated", "",
              "The centralized reference is an offline upper-bound benchmark trained on pooled Normal training rows; it is not a deployable privacy-preserving setting.", ""]
    tp_rows = []
    for name in ("local_only", "centralized_reference", "federated"):
        row = (tp.get("rows") or {}).get(name, {})
        tp_rows.append([name.replace("_", " ").title(), _value(row, "f1"), _value(row, "pr_auc"),
                        _value(row, "fpr"), _value(row, "precision"), _value(row, "recall"),
                        str(row.get("status", "available"))])
    lines += _table(["Training paradigm", "Macro test F1", "Macro test PR-AUC", "Macro test FPR", "Precision", "Recall", "Status"], tp_rows)
    selected_strategy = (tp.get("rows") or {}).get("federated", {}).get("selected_strategy")
    if selected_strategy:
        lines.append(f"Federated model selected by final validation PR-AUC: **{selected_strategy}** (test metrics are reported only after selection).")
    lines += ["", tp.get("note", ""), ""]

    # 3. FedAvg vs FedProx
    ag = comparisons.get("aggregation", {})
    lines += ["## 3. FL aggregation under Non-IID — FedAvg vs FedProx", "",
              "Convergence is summarized from global validation MSE; test F1/PR-AUC are reported after local detector fitting and validation-only calibration.", ""]
    ag_rows = []
    for name in ("fedavg", "fedprox"):
        row = (ag.get("strategies") or {}).get(name, {})
        ag_rows.append([name.upper(), _value(row, "final_global_val_mse", 5),
                        _value(row, "convergence_std", 5), _value(row, "convergence_monotonic_fraction"),
                        _value(row, "f1"), _value(row, "pr_auc"), _value(row, "fpr"),
                        str(row.get("status", "available"))])
    lines += _table(["Strategy", "Final global val MSE", "Val MSE std", "Non-increasing round fraction",
                     "Macro test F1", "Macro test PR-AUC", "Macro test FPR", "Status"], ag_rows)
    lines += ["", "### Global validation-MSE trajectory", ""]
    traj_rows = []
    trajectories = ag.get("trajectories", {})
    max_rounds = max((len(v) for v in trajectories.values()), default=0)
    for i in range(max_rounds):
        traj_rows.append([str(i + 1)] + [_value({"v": vals[i]}, "v", 5) if i < len(vals) else "—"
                                           for vals in (trajectories.get("fedavg", []), trajectories.get("fedprox", []))])
    if traj_rows:
        lines += _table(["Round", "FedAvg val MSE", "FedProx val MSE"], traj_rows)
    else:
        lines.append("No FL history artifacts were available.")
    lines += ["", "### Per-client test performance (heterogeneous Non-IID organizations)", ""]
    fedavg_clients = ((ag.get("strategies") or {}).get("fedavg", {}).get("per_client_test") or {})
    fedprox_clients = ((ag.get("strategies") or {}).get("fedprox", {}).get("per_client_test") or {})
    client_rows = []
    for cid in sorted(set(fedavg_clients) | set(fedprox_clients)):
        a, p = fedavg_clients.get(cid, {}), fedprox_clients.get(cid, {})
        client_rows.append([cid, _value(a, "f1"), _value(a, "pr_auc"),
                            _value(p, "f1"), _value(p, "pr_auc")])
    if client_rows:
        lines += _table(["Client", "FedAvg F1", "FedAvg PR-AUC", "FedProx F1", "FedProx PR-AUC"], client_rows)
    else:
        lines.append("Per-client FedAvg/FedProx test artifacts were not available.")
    lines.append("")

    # 4. Privacy / utility
    pr = comparisons.get("privacy_utility", {})
    lines += ["## 4. Privacy–utility trade-off — FL without DP vs DP", "",
              "Epsilon and delta are cumulative per-client Opacus RDP accountant outputs at convergence. No epsilon is inferred when an accountant record is absent.", ""]
    pr_rows = []
    for key in ("no_dp", "dp_sigma_0_8", "dp_sigma_1_5"):
        row = (pr.get("rows") or {}).get(key, {})
        label = {"no_dp": "No DP", "dp_sigma_0_8": "DP (σ=0.8)", "dp_sigma_1_5": "DP (σ=1.5)"}[key]
        pr_rows.append([label, _value(row, "epsilon", 4), _value(row, "delta", 8),
                        _value(row, "f1"), _value(row, "fpr"), _value(row, "f1_degradation"),
                        _value(row, "fpr_change"), str(row.get("status", "available"))])
    lines += _table(["Privacy setting", "Max ε", "Max δ", "Macro test F1", "Macro test FPR", "F1 degradation", "FPR change", "Status"], pr_rows)
    lines += ["", pr.get("note", ""), ""]

    # 5. Distribution sensitivity
    ds = comparisons.get("distribution_sensitivity", {})
    lines += ["## 5. Data distribution sensitivity — IID vs Non-IID", "",
              "IID mode reassigns only Normal training rows from the pooled training population; client validation and test partitions remain held out and unchanged.", ""]
    ds_rows = []
    for key in ("non_iid", "iid"):
        row = (ds.get("rows") or {}).get(key, {})
        ds_rows.append(["Non-IID" if key == "non_iid" else "IID (resampled)", _value(row, "f1"),
                        _value(row, "pr_auc"), _value(row, "fpr"), _value(row, "val_mse", 5),
                        str(row.get("status", "available"))])
    lines += _table(["Training distribution", "Macro test F1", "Macro test PR-AUC", "Macro test FPR", "Mean val MSE", "Status"], ds_rows)
    lines += ["", ds.get("note", ""), ""]

    # Detailed held-out test performance and attack families
    lines += ["## Held-out test metrics by organization", ""]
    per_client = results.get("per_client_test", {})
    rows = []
    for cid, entry in per_client.items():
        m = entry.get("metrics", entry)
        rows.append([cid, _value(m, "precision"), _value(m, "recall"), _value(m, "f1"),
                     _value(m, "fpr"), _value(m, "roc_auc"), _value(m, "pr_auc"),
                     str(m.get("tp", "—")), str(m.get("fp", "—")), str(m.get("tn", "—")), str(m.get("fn", "—"))])
    if rows:
        lines += _table(["Client", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "PR-AUC", "TP", "FP", "TN", "FN"], rows)
    else:
        lines.append("No per-client held-out test metrics were available.")
    macro = results.get("macro_test", {})
    pooled = results.get("pooled_confusion", {})
    lines += ["", "**Macro rates:** " + "; ".join(f"{k}={_value(macro, k)}" for k in ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")),
              "**Pooled confusion counts:** " + "; ".join(f"{k.upper()}={pooled.get(k, '—')}" for k in ("tp", "fp", "tn", "fn")), ""]

    lines += ["## Per-attack-family test breakdown", ""]
    fam_rows = []
    family_summary = results.get("per_attack_family", {})
    for family in ("DoS", "DDoS", "PortScan", "Brute Force", "Web Attacks"):
        row = family_summary.get(family, {})
        fam_rows.append([family, str(row.get("n_attack", 0)), _value(row, "recall"), _value(row, "precision"),
                         _value(row, "f1"), _value(row, "fpr"), _value(row, "pr_auc"), str(row.get("status", "not available"))])
    lines += _table(["Attack family", "Attack flows", "Recall", "Precision", "F1", "FPR", "PR-AUC", "Status"], fam_rows)

    # Latency + system / privacy summary
    lines += ["", "## Detection latency", "", "Latency is measured on feature batches without labels. `ms/flow` is the measured batch latency divided by batch size.", ""]
    latency = results.get("latency", {})
    latency_rows = []
    for stage in ("autoencoder", "winning_clustering_detector", "combined"):
        row = latency.get(stage, {})
        latency_rows.append([stage.replace("_", " "), str(row.get("batch_size", "—")),
                             _value(row, "latency_ms_per_batch", 3), _value(row, "latency_ms_per_flow", 6)])
    lines += _table(["Inference stage", "Batch size", "ms/batch", "ms/flow"], latency_rows)

    system = results.get("system", {})
    comm = system.get("communication", {})
    privacy = system.get("privacy_budget", {})
    lines += ["", "## System and efficiency metrics", ""]
    time_values = system.get("training_time_seconds", {})
    if time_values:
        for label, seconds in time_values.items():
            lines.append(f"- Training time — {label.replace('_', ' ')}: **{_value({'seconds': seconds}, 'seconds', 3)} s**.")
    else:
        lines.append("- Training time: unavailable (no training-time artifact was recorded).")
    lines += [f"- Communication upload: **{comm.get('upload_bytes', '—')} bytes / {_value(comm, 'upload_mb', 4)} MB**.",
              f"- Communication download: **{comm.get('download_bytes', '—')} bytes / {_value(comm, 'download_mb', 4)} MB**.",
              f"- SecAgg+ protocol overhead: **{comm.get('protocol_bytes', 0)} bytes / {_value(comm, 'protocol_mb', 4)} MB**.",
              f"- Communication total (payload + protocol): **{comm.get('total_bytes', '—')} bytes / {_value(comm, 'total_mb', 4)} MB**.",
              f"- Privacy budget at convergence: max ε=`{privacy.get('max_epsilon', '—')}`, max δ=`{privacy.get('max_delta', '—')}`.", ""]

    lines += ["## Methodological notes and artifact provenance", ""]
    for note in results.get("notes", []):
        lines.append(f"- {note}")
    if not results.get("notes"):
        lines.append("- Results were generated from the artifacts listed in the JSON report.")
    lines.append("")
    return "\n".join(lines)


def write_reports(results: Mapping[str, Any], eval_dir: Optional[Path] = None) -> dict[str, Path]:
    """Write ``final_evaluation_report.md`` and strict ``all_experiments.json``."""
    out = Path(eval_dir or config.EVALUATION_DIR)
    out.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out / REPORT_NAME, out / JSON_NAME
    safe = json_safe(results)
    md_path.write_text(render_markdown(safe), encoding="utf-8")
    json_path.write_text(json.dumps(safe, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return {"markdown": md_path, "json": json_path}
