"""Phase 4 - aggregate several seeded ``evaluation.experiments --run`` outputs into mean +/- std tables.

A single-seed comparison (e.g. FedAvg F1 0.510 vs Local 0.524) says nothing about whether the gap is
real or seed noise. This module reads ``<runs-dir>/seed_*/all_experiments.json`` and reports, for every
training paradigm / aggregation strategy / DP setting:

* mean +/- std (across seeds) of the headline metrics, and
* PAIRED per-seed differences for the questions that matter (federated vs local, FedProx vs FedAvg,
  DP vs no-DP, IID-resampled vs real Non-IID), with the sign consistency across seeds.

If ``seed_*/cross_client_results.json`` files exist (``python -m evaluation.cross_client``), a cross-client
section is added: own-vs-other metrics per paradigm with the per-seed transfer drop, and the leave-one-client-out /
AE-transfer comparison of every seed that has one.

Torch-free: it only reads JSON, so it can run anywhere.  With few seeds the std is itself noisy; a
"consistent" verdict is an indication, not a significance test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

import config

METRICS: tuple[str, ...] = ("f1", "precision", "recall", "fpr", "roc_auc", "pr_auc",
                            "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")
HEADLINE: tuple[str, ...] = ("f1", "fpr", "roc_auc", "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")
FAMILY_METRICS: tuple[str, ...] = ("recall", "roc_auc", "tpr_at_1pct_fpr", "pr_auc_lift")
CROSS_METRICS: tuple[str, ...] = ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "roc_auc", "f1")
CROSS_PARADIGMS: tuple[str, ...] = ("local_only", "fedavg", "fedprox", "centralized")
LOCO_SYSTEMS: tuple[str, ...] = ("local_own", "local_zero_shot", "local_ae_transfer", "fed_all5", "fed_loco")
MIN_SEEDS_FOR_VERDICT = 3
FIXED_PAIRS: tuple[tuple[str, str], ...] = (
    ("federated", "local_only"), ("federated", "centralized"), ("fedprox", "fedavg"), ("iid_resampled", "non_iid"))


def _get(doc: Mapping, *path: str) -> Optional[Mapping]:
    cur: Any = doc
    for key in path:
        if not isinstance(cur, Mapping) or key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, Mapping) else None


def systems(doc: Mapping) -> dict[str, Mapping]:
    """Label -> macro-metric row for every available system inside one ``all_experiments.json``."""
    comp = _get(doc, "comparisons") or {}
    out: dict[str, Mapping] = {}
    table = {
        "local_only": _get(comp, "training_paradigm", "rows", "local_only"),
        "centralized": _get(comp, "training_paradigm", "rows", "centralized_reference"),
        "federated": _get(comp, "training_paradigm", "rows", "federated"),
        "fedavg": _get(comp, "aggregation", "strategies", "fedavg"),
        "fedprox": _get(comp, "aggregation", "strategies", "fedprox"),
        "non_iid": _get(comp, "distribution_sensitivity", "rows", "non_iid"),
        "iid_resampled": _get(comp, "distribution_sensitivity", "rows", "iid"),
    }
    for name, row in (_get(comp, "privacy_utility", "rows") or {}).items():
        table[name] = row if isinstance(row, Mapping) else None
    for name, row in table.items():
        if row and str(row.get("status", "available")).startswith("available"):
            out[name] = row
    return out


def mean_std(values: Sequence[Optional[float]]) -> tuple[float, float, int]:
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, int(v.size)


def load_runs(runs_dir: Path, pattern: str = "seed_*") -> dict[str, dict]:
    runs = {}
    for d in sorted(Path(runs_dir).glob(pattern)):
        f = d / "all_experiments.json"
        if f.exists():
            runs[d.name] = json.loads(f.read_text(encoding="utf-8"))
    if not runs:
        raise FileNotFoundError(f"no {pattern}/all_experiments.json found under {runs_dir}")
    return runs


def summarise(runs: Mapping[str, Mapping]) -> dict:
    per_run = {name: systems(doc) for name, doc in runs.items()}
    labels = sorted({lab for s in per_run.values() for lab in s})
    table: dict[str, dict] = {}
    for lab in labels:
        table[lab] = {}
        for m in METRICS:
            vals = [s[lab].get(m) for s in per_run.values() if lab in s]
            mu, sd, n = mean_std(vals)
            if n:
                table[lab][m] = {"mean": mu, "std": sd, "n": n}
    pairs = list(FIXED_PAIRS) + [(lab, "no_dp") for lab in labels if lab.startswith("dp_")]
    paired: dict[str, dict] = {}
    for a, b in pairs:
        both = [s for s in per_run.values() if a in s and b in s]
        if not both:
            continue
        entry = {}
        for m in METRICS:
            d = [float(s[a][m]) - float(s[b][m]) for s in both
                 if isinstance(s[a].get(m), (int, float)) and isinstance(s[b].get(m), (int, float))
                 and not math.isnan(s[a][m]) and not math.isnan(s[b][m])]
            if not d:
                continue
            mu, sd, n = mean_std(d)
            pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
            entry[m] = {"mean_diff": mu, "std": sd, "n": n, "positive": pos, "negative": neg,
                        # With <3 seeds a same-sign result happens by chance 50 % of the time, so no verdict.
                        "consistent": n >= MIN_SEEDS_FOR_VERDICT and (pos == n or neg == n),
                        "exceeds_std": n >= MIN_SEEDS_FOR_VERDICT and abs(mu) > sd}
        paired[f"{a} - {b}"] = entry
    family: dict[str, dict] = {}
    fams = sorted({f for doc in runs.values() for f in (_get(doc, "per_attack_family") or {})})
    for fam in fams:
        rows = [(_get(doc, "per_attack_family") or {}).get(fam) for doc in runs.values()]
        rows = [r for r in rows if r and r.get("status") == "ok"]
        family[fam] = {}
        for m in FAMILY_METRICS:
            mu, sd, n = mean_std([r.get(m) for r in rows])
            if n:
                family[fam][m] = {"mean": mu, "std": sd, "n": n}
    return {"seeds": sorted(runs), "n_runs": len(runs),
            "config_seeds": {n: (d.get("config") or {}).get("seed") for n, d in runs.items()},
            "systems": table, "paired_differences": paired, "per_attack_family": family}


def load_cross_client(runs_dir: Path, pattern: str = "seed_*") -> dict[str, dict]:
    """``cross_client_results.json`` of every seed dir that has one (may be empty)."""
    out = {}
    for d in sorted(Path(runs_dir).glob(pattern)):
        f = d / "cross_client_results.json"
        if f.exists():
            out[d.name] = json.loads(f.read_text(encoding="utf-8"))
    return out


def summarise_cross_client(cc_runs: Mapping[str, Mapping], scaling: str = "source") -> dict:
    """Own vs other (and the per-seed gap) across seeds, plus the per-seed onboarding comparisons."""
    table: dict[str, dict] = {}
    for paradigm in CROSS_PARADIGMS:
        rows = [r["summary"][paradigm][scaling] for r in cc_runs.values()
                if paradigm in (r.get("summary") or {}) and scaling in r["summary"][paradigm]]
        if not rows:
            continue
        table[paradigm] = {}
        for m in CROSS_METRICS:
            own = [row["own"].get(m) for row in rows]
            other = [row["other"].get(m) for row in rows] if all(row.get("n_other") for row in rows) else []
            entry = {"own": dict(zip(("mean", "std", "n"), mean_std(own)))}
            if other:
                gaps = [row["gap"].get(m) for row in rows]
                gaps_f = [g for g in gaps if g is not None and not math.isnan(g)]
                mu, sd, n = mean_std(gaps_f)
                entry["other"] = dict(zip(("mean", "std", "n"), mean_std(other)))
                entry["gap"] = {"mean": mu, "std": sd, "n": n, "positive": sum(g > 0 for g in gaps_f),
                                "negative": sum(g < 0 for g in gaps_f),
                                "consistent": n >= MIN_SEEDS_FOR_VERDICT and (all(g > 0 for g in gaps_f) or all(g < 0 for g in gaps_f))}
            table[paradigm][m] = entry
    onboarding: dict[str, dict] = {}
    for name, res in cc_runs.items():
        comp = res.get("loco_comparison") or {}
        if not comp:
            continue
        per_system: dict[str, dict] = {}
        for system in LOCO_SYSTEMS:
            vals = {m: [row[system].get(m) for row in comp.values() if system in row] for m in CROSS_METRICS}
            if any(vals[m] for m in CROSS_METRICS):
                per_system[system] = {m: mean_std(v)[0] for m, v in vals.items()}
                per_system[system]["n_clients"] = max(len(v) for v in vals.values())
        diffs = {}
        for m in ("tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "roc_auc"):
            d = [row["fed_loco"][m] - row["local_ae_transfer"][m] for row in comp.values()
                 if "fed_loco" in row and "local_ae_transfer" in row
                 and not math.isnan(row["fed_loco"][m]) and not math.isnan(row["local_ae_transfer"][m])]
            if d:
                diffs[m] = {"mean_diff": float(np.mean(d)), "clients_higher": int(sum(x > 0 for x in d)), "n_clients": len(d)}
        onboarding[name] = {"systems": per_system, "fed_loco_minus_local_ae_transfer": diffs}
    return {"scaling": scaling, "seeds": sorted(cc_runs), "paradigms": table, "onboarding": onboarding}


def _pm(entry: Optional[Mapping], digits: int = 3) -> str:
    return "—" if not entry else f"{entry['mean']:.{digits}f} ± {entry['std']:.{digits}f}"


def render_markdown(summary: Mapping) -> str:
    n = summary["n_runs"]
    L = ["# FedGuard AI - Multi-seed Evaluation", "",
         f"Runs aggregated: **{n}** ({', '.join(summary['seeds'])}). Values are mean ± std across seeds "
         "(sample std). With few seeds the std is itself noisy: read 'consistent' as an indication, not a proof.", "",
         "## Systems (macro over clients)", "",
         "| System | " + " | ".join(HEADLINE) + " | n |", "|---|" + "---:|" * (len(HEADLINE) + 1)]
    for lab, row in summary["systems"].items():
        n_lab = max((e["n"] for e in row.values()), default=0)
        L.append(f"| {lab} | " + " | ".join(_pm(row.get(m)) for m in HEADLINE) + f" | {n_lab} |")
    L += ["", "## Paired per-seed differences (A − B)", "",
          "Positive = A higher. `+k/-m` counts seeds where A>B / A<B. **Consistent** = same sign in every seed; "
          "**> std** = |mean| exceeds the std of the differences.", "",
          "| Comparison | Metric | mean diff ± std | seeds | consistent | > std |", "|---|---|---:|---:|:---:|:---:|"]
    for name, entry in summary["paired_differences"].items():
        for m in HEADLINE:
            e = entry.get(m)
            if e:
                L.append(f"| {name} | {m} | {e['mean_diff']:+.4f} ± {e['std']:.4f} | +{e['positive']}/-{e['negative']} "
                         f"| {'yes' if e['consistent'] else 'no'} | {'yes' if e['exceeds_std'] else 'no'} |")
    L += ["", "## Per-attack-family results (top-level `per_attack_family` of each run)", "",
          "| Family | " + " | ".join(FAMILY_METRICS) + " |", "|---|" + "---:|" * len(FAMILY_METRICS)]
    for fam, row in summary["per_attack_family"].items():
        L.append(f"| {fam} | " + " | ".join(_pm(row.get(m)) for m in FAMILY_METRICS) + " |")
    cross = summary.get("cross_client")
    if cross and cross.get("paradigms"):
        L += ["", f"## Cross-client transfer (scaling = `{cross['scaling']}`; seeds: {', '.join(cross['seeds'])})", "",
              "*Own* = each client's pipeline on its own test split; *other* = the same pipeline deployed on another client's "
              "traffic (thresholds NOT re-tuned). `drop` = other − own per seed; **consistent** = same sign in every seed "
              "(needs >= 3 seeds).", "",
              "| Paradigm | Metric | own | other | drop (other − own) | seeds + / - | consistent |",
              "|---|---|---:|---:|---:|---:|:---:|"]
        for paradigm, metrics in cross["paradigms"].items():
            for m in CROSS_METRICS:
                e = metrics.get(m)
                if not e or "other" not in e:
                    continue
                g = e["gap"]
                fmt = (lambda v: f"{100 * v:.1f}") if m in ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr") else (lambda v: f"{v:.3f}")
                unit = " %" if m in ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr") else ""
                L.append(f"| {paradigm} | {m} | {fmt(e['own']['mean'])} ± {fmt(e['own']['std'])}{unit} | "
                         f"{fmt(e['other']['mean'])} ± {fmt(e['other']['std'])}{unit} | "
                         f"{'+' if g['mean'] >= 0 else '-'}{fmt(abs(g['mean']))} ± {fmt(g['std'])}{' pts' if unit else ''} | "
                         f"+{g['positive']}/-{g['negative']} | {'yes' if g['consistent'] else 'no'} |")
        for name, ob in cross.get("onboarding", {}).items():
            L += ["", f"### Onboarding a new client - {name} (mean over the held-out clients)", "",
                  "| system | " + " | ".join(CROSS_METRICS) + " | clients |", "|---|" + "---:|" * (len(CROSS_METRICS) + 1)]
            for system, vals in ob["systems"].items():
                L.append(f"| {system} | " + " | ".join(
                    (f"{100 * vals[m]:.1f} %" if m in ("fpr", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr") else f"{vals[m]:.3f}")
                    for m in CROSS_METRICS) + f" | {vals['n_clients']} |")
            for m, d in ob["fed_loco_minus_local_ae_transfer"].items():
                v = f"{100 * d['mean_diff']:+.1f} pts" if m != "roc_auc" else f"{d['mean_diff']:+.4f}"
                L.append(f"\n*fed_loco − local_ae_transfer, {m}: {v}; fed_loco higher on {d['clients_higher']}/{d['n_clients']} clients.*")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default=str(config.EVALUATION_DIR / "runs"))
    ap.add_argument("--out-dir", default=str(config.EVALUATION_DIR))
    ap.add_argument("--pattern", default="seed_*")
    a = ap.parse_args(argv)
    summary = summarise(load_runs(Path(a.runs_dir), a.pattern))
    cc = load_cross_client(Path(a.runs_dir), a.pattern)
    if cc:
        summary["cross_client"] = summarise_cross_client(cc)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "multi_seed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "multi_seed_report.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"wrote {out / 'multi_seed_report.md'} ({summary['n_runs']} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
