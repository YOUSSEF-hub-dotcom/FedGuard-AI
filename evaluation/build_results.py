"""Generate ``docs/RESULTS.md`` (and ``results.json``) from the seeded run directories - no number is typed by hand.

    python -m evaluation.build_results --current evaluation\\runs_v2 --baseline evaluation\\runs ^
        --label-current "std-fallback scaling" --label-baseline "original scaling" --out docs\\RESULTS.md

``--current`` / ``--baseline`` are directories containing ``seed_*/all_experiments.json`` (and optionally
``seed_*/cross_client_results.json``). Everything is recomputed from those files with the same code as
``evaluation.multi_seed`` / ``evaluation.compare_runs`` (never from a possibly stale summary file).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from evaluation import compare_runs, multi_seed
from evaluation.reports import json_safe

SYSTEM_LABELS = {"local_only": "Local only", "centralized": "Centralized (pooled, offline reference)",
                 "fedavg": "FedAvg", "fedprox": "FedProx", "iid_resampled": "Local, IID-resampled (ablation)"}
HEAD_METRICS = ("f1", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "roc_auc", "pr_auc_lift", "fpr")
HEAD_LABELS = {"f1": "F1", "tpr_at_1pct_fpr": "TPR@1%FPR", "tpr_at_5pct_fpr": "TPR@5%FPR", "roc_auc": "ROC-AUC",
               "pr_auc_lift": "PR-AUC lift", "fpr": "FPR"}
PCT = {"fpr", "recall", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr"}


def _fmt(metric: str, entry: Optional[Mapping]) -> str:
    if not entry or entry.get("mean") is None or (isinstance(entry["mean"], float) and math.isnan(entry["mean"])):
        return "—"
    if metric in PCT:
        return f"{100 * entry['mean']:.1f} ± {100 * entry['std']:.1f} %"
    return f"{entry['mean']:.3f} ± {entry['std']:.3f}"


def _load(runs_dir: Path) -> dict:
    runs = multi_seed.load_runs(Path(runs_dir))
    summary = multi_seed.summarise(runs)
    cc = multi_seed.load_cross_client(Path(runs_dir))
    first = next(iter(runs.values()))
    return {"dir": str(runs_dir), "seeds": sorted(runs), "summary": summary, "config": first.get("config", {}),
            "cross_client": multi_seed.summarise_cross_client(cc) if cc else None,
            "dp": _dp_rows(runs)}


def _dp_rows(runs: Mapping[str, Mapping]) -> dict:
    """Aggregate the Opacus privacy-utility rows of every seed that ran them."""
    acc: dict[str, list] = {}
    for doc in runs.values():
        rows = ((doc.get("comparisons") or {}).get("privacy_utility") or {}).get("rows") or {}
        for name, row in rows.items():
            if name.startswith("dp_") and isinstance(row, Mapping) and row.get("status") == "available":
                acc.setdefault(name, []).append(row)
    out = {}
    for name, rows in acc.items():
        out[name] = {"n": len(rows), "epsilon": multi_seed.mean_std([r.get("epsilon") for r in rows])[0],
                     "delta": multi_seed.mean_std([r.get("delta") for r in rows])[0],
                     **{m: dict(zip(("mean", "std", "n"), multi_seed.mean_std([r.get(m) for r in rows])))
                        for m in ("f1", "fpr", "f1_degradation")}}
    return out


def build(current_dir: Path, baseline_dir: Optional[Path] = None) -> dict:
    current = _load(current_dir)
    baseline = _load(baseline_dir) if baseline_dir else None
    comparison = compare_runs.compare(baseline["summary"], current["summary"]) if baseline else None
    return {"current": current, "baseline": baseline, "comparison": comparison}


def _provenance(block: Mapping, label: str) -> str:
    cfg = block["config"]
    clip = cfg.get("scaled_clip")
    bits = [f"scaled_clip={clip}"] if clip is not None else []
    for key in ("epochs", "rounds", "local_epochs"):
        if key in cfg:
            bits.append(f"{key}={cfg[key]}")
    if cfg.get("reference_fl_engine"):
        bits.append("reference FL engine")
    return f"**{label}**: seeds {', '.join(block['seeds'])} (`{block['dir']}`; {', '.join(bits)})"


def _headline(block: Mapping) -> list[str]:
    L = ["| System | " + " | ".join(HEAD_LABELS[m] for m in HEAD_METRICS) + " |", "|---|" + "---:|" * len(HEAD_METRICS)]
    for system in SYSTEM_LABELS:
        row = block["summary"]["systems"].get(system)
        if row:
            L.append(f"| {SYSTEM_LABELS[system]} | " + " | ".join(_fmt(m, row.get(m)) for m in HEAD_METRICS) + " |")
    return L


def _families(block: Mapping) -> list[str]:
    fams = block["summary"]["per_attack_family"]
    L = ["| Family | Recall | ROC-AUC | TPR@1%FPR | PR-AUC lift |", "|---|---:|---:|---:|---:|"]
    for fam, row in fams.items():
        L.append(f"| {fam} | " + " | ".join(_fmt(m, row.get(m)) for m in ("recall", "roc_auc", "tpr_at_1pct_fpr", "pr_auc_lift")) + " |")
    return L


def _significant(comparison: Mapping) -> tuple[list[dict], int]:
    found, total = [], 0
    for scope, table in (("system", comparison["systems"]), ("family", comparison["per_attack_family"])):
        for name, row in table.items():
            if scope == "system" and name in ("no_dp", "non_iid", "federated"):
                continue                                    # duplicates of fedprox / local_only / the selected strategy
            for metric, c in row.items():
                total += 1
                if c.get("p") is not None and c["p"] < compare_runs.P_THRESHOLD:
                    found.append({"scope": scope, "name": name, "metric": metric, **c})
    return found, total


def _num(metric: str, v: float) -> str:
    return f"{100 * v:.1f} %" if metric in PCT else f"{v:.3f}"


def _ab(result: Mapping, label_a: str, label_b: str) -> list[str]:
    comparison = result["comparison"]
    found, total = _significant(comparison)
    L = [f"Welch t-test on per-seed macro metrics, **{label_b}** versus **{label_a}** (n = {len(result['current']['seeds'])} vs "
         f"{len(result['baseline']['seeds'])} seeds). **{len(found)} of {total}** system/family comparisons have p < 0.05 *uncorrected*; "
         f"with ~{total} tests about {total * compare_runs.P_THRESHOLD:.0f} would pass by chance alone, so read the strongest ones "
         "(smallest p) as findings and the rest as hypotheses. \"Not significant\" means *no detectable difference with this many seeds*, "
         "not *no difference*.", ""]
    if found:
        L += ["| Scope | Name | Metric | " + label_a + " | " + label_b + " | Δ | p |", "|---|---|---|---:|---:|---:|---:|"]
        for c in sorted(found, key=lambda c: c["p"]):
            m = c["metric"]
            unit = " pts" if m in PCT else ""
            d = 100 * c["delta"] if m in PCT else c["delta"]
            L.append(f"| {c['scope']} | {c['name']} | {m} | {_num(m, c['a_mean'])} | {_num(m, c['b_mean'])} | {d:+.{1 if m in PCT else 3}f}{unit} | {c['p']:.3f} |")
    else:
        L.append("No comparison reached p < 0.05.")
    return L


def _cross(block: Mapping, label: str) -> list[str]:
    cc = block.get("cross_client")
    if not cc or not cc.get("paradigms"):
        return []
    n = len(cc["seeds"])
    L = [f"**{label}** ({n} seed{'s' if n != 1 else ''}; as deployed: thresholds of the source client, never re-tuned)", "",
         "| Paradigm | FPR own → other | TPR@5%FPR own → other | ROC-AUC own → other | drop consistent in every seed |", "|---|---|---|---|:---:|"]
    for paradigm, metrics in cc["paradigms"].items():
        if "other" not in metrics.get("fpr", {}):
            continue
        cell = lambda m: f"{_fmt(m, metrics[m]['own'])} → {_fmt(m, metrics[m]['other'])}"
        consistent = all(metrics[m]["gap"]["consistent"] for m in ("fpr", "tpr_at_5pct_fpr", "roc_auc"))
        L.append(f"| {paradigm} | {cell('fpr')} | {cell('tpr_at_5pct_fpr')} | {cell('roc_auc')} | {'yes' if consistent and n >= 3 else ('n/a (<3 seeds)' if n < 3 else 'no')} |")
    return L + [""]


def _onboarding(result: Mapping) -> list[str]:
    for key in ("baseline", "current"):
        block = result.get(key)
        ob = ((block or {}).get("cross_client") or {}).get("onboarding") or {}
        for seed, data in ob.items():
            systems = data["systems"]
            L = [f"{seed} of `{block['dir']}` (one seed; mean over the 5 held-out clients)", "",
                 "| System | FPR | TPR@1%FPR | TPR@5%FPR | ROC-AUC |", "|---|---:|---:|---:|---:|"]
            for system in multi_seed.LOCO_SYSTEMS:
                if system in systems:
                    v = systems[system]
                    L.append(f"| {system} | {100 * v['fpr']:.1f} % | {100 * v['tpr_at_1pct_fpr']:.1f} % | {100 * v['tpr_at_5pct_fpr']:.1f} % | {v['roc_auc']:.3f} |")
            d = data.get("fed_loco_minus_local_ae_transfer", {}).get("tpr_at_5pct_fpr")
            if d:
                L += ["", f"`fed_loco − local_ae_transfer` (same detector/threshold recipe; only the autoencoder differs): "
                      f"{100 * d['mean_diff']:+.1f} pts TPR@5%FPR, higher on {d['clients_higher']}/{d['n_clients']} clients - "
                      "a single seed on 5 clients, inside the seed-to-seed noise of the federated models."]
            return L + [""]
    return []


def _dp(block: Mapping) -> list[str]:
    dp = block.get("dp") or {}
    if not dp:
        return ["Differential privacy was not run for this set of runs (`--skip-dp`)."]
    L = ["| Setting | ε (max over clients) | δ | F1 | FPR | F1 change vs no DP | seeds |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in sorted(dp.items()):
        L.append(f"| {name} | {r['epsilon']:.2f} | {r['delta']:.1e} | {_fmt('f1', r['f1'])} | {_fmt('fpr', r['fpr'])} | "
                 f"{_fmt('f1_degradation', r['f1_degradation'])} | {r['n']} |")
    return L + ["", "ε/δ are cumulative per-client Opacus RDP accountant outputs (record-level DP of the local autoencoder updates). "
                "A negative degradation means DP scored *higher*, which with this few seeds is noise, not a benefit."]


def render_markdown(result: Mapping, label_current: str = "current", label_baseline: str = "baseline") -> str:
    cur, base = result["current"], result["baseline"]
    L = ["# FedGuard AI - Results", "",
         "*Generated by `python -m evaluation.build_results`; every number below is recomputed from the run directories.*", "",
         _provenance(cur, label_current)]
    if base:
        L.append(_provenance(base, label_baseline))
    L += ["", "All metrics are macro averages over the five client test splits, mean ± std over seeds. Thresholds are calibrated on "
          "validation Normal data only (target FPR 5 %). `TPR@x%FPR` and ROC-AUC are threshold-free; `PR-AUC lift` = (PR-AUC − "
          "prevalence) / (1 − prevalence). See the README for the limitations of this study.", "",
          f"## 1. Headline - {label_current}", ""] + _headline(cur)
    L += ["", f"## 2. Per attack family - {label_current} (local-only system)", ""] + _families(cur)
    if base:
        L += ["", f"## 3. Effect of the preprocessing change ({label_baseline} → {label_current})", ""] + _ab(result, label_baseline, label_current)
        L += ["", f"### Headline - {label_baseline}", ""] + _headline(base)
    cross = _cross(base, label_baseline) + _cross(cur, label_current) if base else _cross(cur, label_current)
    if cross:
        L += ["", "## 4. Moving a pipeline to another client (cross-client transfer)", ""] + cross
    onboarding = _onboarding(result)
    if onboarding:
        L += ["", "## 5. Onboarding a new client (leave-one-client-out)", ""] + onboarding
    L += ["", "## 6. Differential privacy", ""] + _dp(cur) + [""]
    if base and base.get("dp"):
        L += [f"Baseline ({label_baseline}):", ""] + _dp(base) + [""]
    L += ["", "## Reproduce", "", "```powershell",
          "python -m evaluation.experiments --run --device auto --seed 42 --skip-dp --clients-dir data\\clients_v2 --eval-dir evaluation\\runs_v2\\seed_42   # also 43, 44",
          "python -m evaluation.cross_client --eval-dir evaluation\\runs_v2\\seed_42 --clients-dir data\\clients_v2",
          "python -m evaluation.build_results --current evaluation\\runs_v2 --baseline evaluation\\runs --out docs\\RESULTS.md",
          "```", ""]
    return "\n".join(L)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--current", required=True, help="dir with seed_*/all_experiments.json of the run set to report")
    ap.add_argument("--baseline", default=None, help="dir of an earlier run set to compare against")
    ap.add_argument("--label-current", default="current")
    ap.add_argument("--label-baseline", default="baseline")
    ap.add_argument("--out", default="docs/RESULTS.md")
    a = ap.parse_args(argv)
    result = build(Path(a.current), Path(a.baseline) if a.baseline else None)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(result, a.label_current, a.label_baseline), encoding="utf-8")
    out.with_name("results.json").write_text(json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out} and {out.with_name('results.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
