"""Torch-free tests for the multi-seed aggregator."""
from __future__ import annotations

import json

import pytest

from evaluation import multi_seed as ms


def _doc(local_f1, fed_f1, *, fedavg=0.5, fedprox=0.5, dp=None, web_recall=0.1):
    row = lambda f1, **kw: {"f1": f1, "fpr": 0.05, "roc_auc": 0.9, "pr_auc_lift": 0.5,
                            "tpr_at_1pct_fpr": 0.3, "tpr_at_5pct_fpr": 0.6, "status": "available", **kw}
    comp = {"training_paradigm": {"rows": {"local_only": row(local_f1), "federated": row(fed_f1),
                                           "centralized_reference": row(local_f1)}},
            "aggregation": {"strategies": {"fedavg": row(fedavg), "fedprox": row(fedprox)}},
            "distribution_sensitivity": {"rows": {"non_iid": row(local_f1), "iid": row(local_f1 + 0.01)}},
            "privacy_utility": {"rows": {"no_dp": row(fedprox)}}}
    if dp is not None:
        comp["privacy_utility"]["rows"]["dp_sigma_1_5"] = row(dp, epsilon=1.2)
    return {"config": {"seed": 0}, "comparisons": comp,
            "per_attack_family": {"Web Attacks": {"status": "ok", "recall": web_recall, "roc_auc": 0.6,
                                                  "tpr_at_1pct_fpr": 0.05, "pr_auc_lift": 0.1},
                                  "DDoS": {"status": "no_samples"}}}


def _write(tmp_path, docs):
    for i, d in enumerate(docs):
        run = tmp_path / f"seed_{i}"
        run.mkdir()
        (run / "all_experiments.json").write_text(json.dumps(d))
    return tmp_path


def test_mean_std_and_paired_differences(tmp_path):
    runs = ms.load_runs(_write(tmp_path, [_doc(0.50, 0.55), _doc(0.60, 0.62), _doc(0.70, 0.76)]))
    s = ms.summarise(runs)
    assert s["systems"]["local_only"]["f1"]["mean"] == pytest.approx(0.60)
    assert s["systems"]["local_only"]["f1"]["std"] == pytest.approx(0.1)
    d = s["paired_differences"]["federated - local_only"]["f1"]
    assert d["mean_diff"] == pytest.approx((0.05 + 0.02 + 0.06) / 3) and d["positive"] == 3
    assert d["consistent"] is True and d["exceeds_std"] is True


def test_mixed_sign_difference_is_not_consistent(tmp_path):
    runs = ms.load_runs(_write(tmp_path, [_doc(0.50, 0.55), _doc(0.60, 0.58), _doc(0.70, 0.71)]))
    d = ms.summarise(runs)["paired_differences"]["federated - local_only"]["f1"]
    assert d["positive"] == 2 and d["negative"] == 1 and d["consistent"] is False


def test_dp_pairs_and_family_table_and_missing_status_skipped(tmp_path):
    runs = ms.load_runs(_write(tmp_path, [_doc(0.5, 0.5, dp=0.55, web_recall=0.1), _doc(0.5, 0.5, dp=0.45, web_recall=0.3)]))
    s = ms.summarise(runs)
    assert "dp_sigma_1_5 - no_dp" in s["paired_differences"]
    assert s["per_attack_family"]["Web Attacks"]["recall"]["mean"] == pytest.approx(0.2)
    assert "DDoS" not in s["per_attack_family"] or not s["per_attack_family"]["DDoS"]


def test_two_seeds_never_claim_consistency(tmp_path):
    d = ms.summarise(ms.load_runs(_write(tmp_path, [_doc(0.5, 0.6), _doc(0.5, 0.7)])))
    e = d["paired_differences"]["federated - local_only"]["f1"]
    assert e["positive"] == 2 and e["consistent"] is False and e["exceeds_std"] is False


def test_single_seed_has_zero_std_and_no_consistency_claim(tmp_path):
    s = ms.summarise(ms.load_runs(_write(tmp_path, [_doc(0.5, 0.6)])))
    assert s["systems"]["local_only"]["f1"]["std"] == 0.0
    assert s["paired_differences"]["federated - local_only"]["f1"]["consistent"] is False


def test_cli_writes_report_and_missing_runs_error(tmp_path):
    _write(tmp_path / "runs", []) if False else None
    runs = tmp_path / "runs"; runs.mkdir()
    _write(runs, [_doc(0.5, 0.55), _doc(0.6, 0.66)])
    assert ms.main(["--runs-dir", str(runs), "--out-dir", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "multi_seed_report.md").read_text(encoding="utf-8")
    assert "Paired per-seed differences" in md and "federated - local_only" in md
    assert (tmp_path / "out" / "multi_seed_summary.json").exists()
    with pytest.raises(FileNotFoundError):
        ms.load_runs(tmp_path / "empty")
