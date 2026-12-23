"""RESULTS.md generator: every number must come from the run directories."""
from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation import build_results as br


def _row(f1, t1=0.3, t5=0.8):
    return {"f1": f1, "fpr": 0.05, "roc_auc": 0.95, "pr_auc_lift": 0.8, "tpr_at_1pct_fpr": t1, "tpr_at_5pct_fpr": t5,
            "precision": 0.9, "recall": 0.8, "status": "available"}


def _doc(local_f1, fed_f1, clip, dp=False, web_recall=0.05):
    comp = {"training_paradigm": {"rows": {"local_only": _row(local_f1), "federated": _row(fed_f1), "centralized_reference": _row(local_f1 - 0.1)}},
            "aggregation": {"strategies": {"fedavg": _row(fed_f1), "fedprox": _row(fed_f1 + 0.02)}},
            "distribution_sensitivity": {"rows": {"non_iid": _row(local_f1), "iid": _row(local_f1 - 0.03)}},
            "privacy_utility": {"rows": {"no_dp": _row(fed_f1 + 0.02)}}}
    if dp:
        comp["privacy_utility"]["rows"]["dp_sigma_1_5"] = {**_row(fed_f1), "epsilon": 1.18, "delta": 3.4e-7, "f1_degradation": 0.02}
    return {"config": {"seed": 42, "scaled_clip": clip, "epochs": 30, "rounds": 30, "local_epochs": 2, "reference_fl_engine": False},
            "comparisons": comp,
            "per_attack_family": {"Web Attacks": {"status": "ok", "recall": web_recall, "roc_auc": 0.8, "tpr_at_1pct_fpr": 0.01, "pr_auc_lift": 0.01}}}


def _cross(own_tpr5, other_tpr5, loco=False):
    cell = lambda own, other: {"own": {"fpr": .05, "tpr_at_1pct_fpr": .3, "tpr_at_5pct_fpr": own, "roc_auc": .96, "f1": .88},
                               "other": {"fpr": .10, "tpr_at_1pct_fpr": .2, "tpr_at_5pct_fpr": other, "roc_auc": .93, "f1": .84},
                               "n_own": 5, "n_other": 20,
                               "gap": {"fpr": .05, "tpr_at_1pct_fpr": -.1, "tpr_at_5pct_fpr": other - own, "roc_auc": -.03, "f1": -.04}}
    doc = {"summary": {"local_only": {"source": cell(own_tpr5, other_tpr5)}, "fedavg": {"source": cell(own_tpr5 - .05, other_tpr5 - .05)}},
           "loco_comparison": {}}
    if loco:
        m = lambda t5: {"fpr": .05, "tpr_at_1pct_fpr": .3, "tpr_at_5pct_fpr": t5, "roc_auc": .95, "f1": .8}
        doc["loco_comparison"] = {f"client_{i}": {"local_own": m(.83), "local_zero_shot": m(.62), "local_ae_transfer": m(.72),
                                                  "fed_all5": m(.81), "fed_loco": m(.76)} for i in range(1, 6)}
    return doc


def _write(root, name, docs, cross=None):
    for i, d in enumerate(docs):
        run = root / name / f"seed_{42 + i}"
        run.mkdir(parents=True)
        (run / "all_experiments.json").write_text(json.dumps(d))
        if cross is not None:
            (run / "cross_client_results.json").write_text(json.dumps(cross(i)))
    return root / name


@pytest.fixture()
def dirs(tmp_path):
    base = _write(tmp_path, "old", [_doc(f, f - 0.08, 100.0) for f in (0.87, 0.88, 0.89)], cross=lambda i: _cross(.84, .62, loco=(i == 0)))
    cur = _write(tmp_path, "new", [_doc(f, f - 0.05, 20.0, dp=True) for f in (0.94, 0.95, 0.96)], cross=lambda i: _cross(.86, .60))
    return base, cur


def test_markdown_sections_provenance_and_numbers_come_from_the_runs(dirs):
    base, cur = dirs
    md = br.render_markdown(br.build(cur, base), "std fallback", "original")
    for needle in ("# FedGuard AI - Results", "scaled_clip=20.0", "scaled_clip=100.0", "seeds seed_42, seed_43, seed_44",
                   "## 1. Headline - std fallback", "## 2. Per attack family", "Web Attacks", "## 3. Effect of the preprocessing change",
                   "Welch t-test", "uncorrected", "## 4. Moving a pipeline to another client", "## 5. Onboarding a new client",
                   "fed_loco", "local_ae_transfer", "## 6. Differential privacy", "dp_sigma_1_5", "1.18", "## Reproduce"):
        assert needle in md, needle
    assert "| Local only | 0.950 ± 0.010 |" in md                                    # mean/std of (0.94, 0.95, 0.96), not typed
    assert "Centralized" in md and "IID-resampled" in md


def test_significant_changes_are_listed_with_p_values_and_duplicates_skipped(dirs):
    base, cur = dirs
    result = br.build(cur, base)
    found, total = br._significant(result["comparison"])
    assert total > 10 and any(c["name"] == "local_only" and c["metric"] == "f1" and c["p"] < 0.05 for c in found)
    assert all(c["name"] not in ("no_dp", "non_iid", "federated") for c in found)       # duplicate labels are not double counted
    assert not any(c["name"] == "Web Attacks" and c["metric"] == "recall" for c in found)  # identical in both sets


def test_works_without_baseline_dp_or_cross_client(tmp_path):
    cur = _write(tmp_path, "solo", [_doc(0.9, 0.85, 20.0) for _ in range(3)])
    md = br.render_markdown(br.build(cur))
    assert "Effect of the preprocessing change" not in md and "Moving a pipeline" not in md and "Onboarding" not in md
    assert "Differential privacy was not run" in md and "## 1. Headline" in md


def test_cli_writes_markdown_and_json(dirs, tmp_path):
    base, cur = dirs
    out = tmp_path / "docs" / "RESULTS.md"
    assert br.main(["--current", str(cur), "--baseline", str(base), "--out", str(out), "--label-current", "new", "--label-baseline", "old"]) == 0
    assert "Headline - new" in out.read_text(encoding="utf-8")
    data = json.loads((tmp_path / "docs" / "results.json").read_text())
    assert data["current"]["seeds"] == ["seed_42", "seed_43", "seed_44"] and data["comparison"]["systems"]["local_only"]["f1"]["delta"] == pytest.approx(0.07)
    with pytest.raises(FileNotFoundError):
        br.build(tmp_path / "missing")
