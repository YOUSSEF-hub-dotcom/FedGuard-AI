"""Phase 9 - rigorous A/B comparison of two sets of seeded runs (e.g. before / after a preprocessing change).

    python -m evaluation.multi_seed --runs-dir evaluation\\runs_v2 --out-dir evaluation\\runs_v2     # summary of B
    python -m evaluation.compare_runs --a evaluation --b evaluation\\runs_v2

``--a`` / ``--b`` are directories holding a ``multi_seed_summary.json`` (or the json files themselves). For every system
and attack family the report gives mean +/- std of each side, the difference B - A and a verdict:

* both sides >= 3 seeds : Welch's t-test (``p``) - "B higher/lower (p<0.05)" or "within noise";
* otherwise             : the difference is compared with the seed-to-seed std of the side that has >= 3 seeds
                          (``z = (B - A) / std``): "beyond noise (|z| > 3)" is only *indicative* - one run on one side
                          cannot prove anything about the seed variance of that side;
* no side has 3 seeds   : no verdict.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Mapping, Optional, Sequence

from scipy import stats

SYSTEM_METRICS: tuple[str, ...] = ("f1", "fpr", "roc_auc", "pr_auc_lift", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr")
FAMILY_METRICS: tuple[str, ...] = ("recall", "roc_auc", "tpr_at_1pct_fpr", "pr_auc_lift")
Z_THRESHOLD = 3.0
P_THRESHOLD = 0.05
MIN_SEEDS = 3


def load_summary(path: Path) -> dict:
    path = Path(path)
    if path.is_dir():
        path = path / "multi_seed_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python -m evaluation.multi_seed --runs-dir ... --out-dir ...` first")
    return json.loads(path.read_text(encoding="utf-8"))


def compare_entries(a: Optional[Mapping], b: Optional[Mapping]) -> Optional[dict]:
    """Compare two ``{"mean","std","n"}`` entries (B - A) and attach a verdict."""
    if not a or not b or any(e.get(k) is None or (isinstance(e.get(k), float) and math.isnan(e[k])) for e in (a, b) for k in ("mean", "n")):
        return None
    delta = float(b["mean"]) - float(a["mean"])
    out = {"a_mean": a["mean"], "a_std": a["std"], "a_n": a["n"], "b_mean": b["mean"], "b_std": b["std"], "b_n": b["n"],
           "delta": delta, "p": None, "z": None}
    if a["n"] >= MIN_SEEDS and b["n"] >= MIN_SEEDS:
        sa, sb = float(a["std"]), float(b["std"])
        if sa == 0 and sb == 0:
            out["p"] = 0.0 if delta != 0 else 1.0
        else:
            out["p"] = float(stats.ttest_ind_from_stats(a["mean"], sa, a["n"], b["mean"], sb, b["n"], equal_var=False).pvalue)
        out["verdict"] = ("B higher (p<0.05)" if delta > 0 else "B lower (p<0.05)") if out["p"] < P_THRESHOLD else "within noise"
    elif a["n"] >= MIN_SEEDS or b["n"] >= MIN_SEEDS:
        ref = float(a["std"]) if a["n"] >= MIN_SEEDS else float(b["std"])
        if ref > 0:
            out["z"] = delta / ref
            out["verdict"] = (("beyond noise, B higher" if delta > 0 else "beyond noise, B lower") + " (indicative)"
                              if abs(out["z"]) > Z_THRESHOLD else "within noise (indicative)")
        else:
            out["verdict"] = "no verdict (zero seed variance)"
    else:
        out["verdict"] = "no verdict (<3 seeds on both sides)"
    return out


def compare(summary_a: Mapping, summary_b: Mapping) -> dict:
    systems: dict[str, dict] = {}
    for label in sorted(set(summary_a.get("systems", {})) & set(summary_b.get("systems", {}))):
        row = {m: compare_entries(summary_a["systems"][label].get(m), summary_b["systems"][label].get(m)) for m in SYSTEM_METRICS}
        systems[label] = {m: c for m, c in row.items() if c}
    families: dict[str, dict] = {}
    for fam in sorted(set(summary_a.get("per_attack_family", {})) & set(summary_b.get("per_attack_family", {}))):
        row = {m: compare_entries(summary_a["per_attack_family"][fam].get(m), summary_b["per_attack_family"][fam].get(m)) for m in FAMILY_METRICS}
        families[fam] = {m: c for m, c in row.items() if c}
    return {"seeds_a": summary_a.get("seeds"), "seeds_b": summary_b.get("seeds"), "systems": systems, "per_attack_family": families}


def _fmt(c: Mapping, pct: bool) -> list[str]:
    f = (lambda v: f"{100 * v:.1f}") if pct else (lambda v: f"{v:.3f}")
    unit = " %" if pct else ""
    stat = f"p={c['p']:.3f}" if c.get("p") is not None else (f"z={c['z']:+.1f}" if c.get("z") is not None else "—")
    return [f"{f(c['a_mean'])} ± {f(c['a_std'])}{unit} (n={c['a_n']})", f"{f(c['b_mean'])} ± {f(c['b_std'])}{unit} (n={c['b_n']})",
            f"{'+' if c['delta'] >= 0 else '-'}{f(abs(c['delta']))}{' pts' if pct else ''}", stat, c["verdict"]]


def render_markdown(result: Mapping, label_a: str = "A", label_b: str = "B") -> str:
    pct = {"fpr", "recall", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr"}
    L = [f"# FedGuard AI - {label_b} vs {label_a}", "",
         f"A = **{label_a}** (seeds: {', '.join(result.get('seeds_a') or ['?'])}); B = **{label_b}** (seeds: {', '.join(result.get('seeds_b') or ['?'])}). "
         "Difference = B − A. Verdicts need >= 3 seeds on both sides for a Welch t-test; with fewer, the difference is compared "
         f"with the seed-to-seed std of the side that has >= 3 seeds (|z| > {Z_THRESHOLD:g}) and is only **indicative**.", "",
         "## Systems (macro over clients)", "", f"| System | Metric | {label_a} | {label_b} | Δ | stat | verdict |", "|---|---|---:|---:|---:|---:|---|"]
    for system, row in result["systems"].items():
        for m in SYSTEM_METRICS:
            if m in row:
                L.append(f"| {system} | {m} | " + " | ".join(_fmt(row[m], m in pct)) + " |")
    L += ["", "## Per attack family (headline local-only system)", "", f"| Family | Metric | {label_a} | {label_b} | Δ | stat | verdict |", "|---|---|---:|---:|---:|---:|---|"]
    for fam, row in result["per_attack_family"].items():
        for m in FAMILY_METRICS:
            if m in row:
                L.append(f"| {fam} | {m} | " + " | ".join(_fmt(row[m], m in pct)) + " |")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare two multi-seed summaries (B - A).")
    ap.add_argument("--a", required=True, help="dir (or json) with the baseline multi_seed_summary.json")
    ap.add_argument("--b", required=True, help="dir (or json) with the changed multi_seed_summary.json")
    ap.add_argument("--label-a", default="before")
    ap.add_argument("--label-b", default="after")
    ap.add_argument("--out", default=None, help="markdown output (default: <b>/compare_<b>_vs_<a>.md)")
    a = ap.parse_args(argv)
    result = compare(load_summary(Path(a.a)), load_summary(Path(a.b)))
    md = render_markdown(result, a.label_a, a.label_b)
    b = Path(a.b)
    out = Path(a.out) if a.out else (b if b.is_dir() else b.parent) / "compare_runs_report.md"
    out.write_text(md, encoding="utf-8")
    (out.with_suffix(".json")).write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
