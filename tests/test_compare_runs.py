"""Torch-free tests for the A/B comparison (fixtures use the real 3-seed 'before' numbers and the new seed-42 run)."""
from __future__ import annotations

import json

import pytest

from evaluation import compare_runs as cr


def _e(mean, std, n):
    return {"mean": mean, "std": std, "n": n}


OLD = {"seeds": ["seed_42", "seed_43", "seed_44"],
       "systems": {"local_only": {"f1": _e(.881, .018, 3), "roc_auc": _e(.966, .003, 3), "tpr_at_1pct_fpr": _e(.263, .019, 3)}},
       "per_attack_family": {"Web Attacks": {"recall": _e(.039, .002, 3), "roc_auc": _e(.796, .014, 3)}}}
NEW1 = {"seeds": ["seed_42"],
        "systems": {"local_only": {"f1": _e(.894, 0.0, 1), "roc_auc": _e(.9745, 0.0, 1), "tpr_at_1pct_fpr": _e(.4581, 0.0, 1)}},
        "per_attack_family": {"Web Attacks": {"recall": _e(.2176, 0.0, 1), "roc_auc": _e(.80, 0.0, 1)}}}


def test_single_new_run_vs_three_old_seeds_uses_old_noise_as_reference():
    r = cr.compare(OLD, NEW1)
    f1 = r["systems"]["local_only"]["f1"]
    assert f1["delta"] == pytest.approx(0.013) and f1["z"] == pytest.approx(0.013 / 0.018) and "within noise" in f1["verdict"]
    t1 = r["systems"]["local_only"]["tpr_at_1pct_fpr"]
    assert t1["z"] > 9 and t1["verdict"].startswith("beyond noise, B higher") and "indicative" in t1["verdict"]
    web = r["per_attack_family"]["Web Attacks"]
    assert web["recall"]["verdict"].startswith("beyond noise, B higher") and web["roc_auc"]["verdict"].startswith("within noise")
    roc = r["systems"]["local_only"]["roc_auc"]                                   # +0.0085 vs std 0.003 -> z ~ 2.8
    assert roc["z"] == pytest.approx(0.0085 / 0.003) and roc["verdict"].startswith("within noise")


def test_two_full_sides_use_welch_test():
    new3 = {"seeds": ["a", "b", "c"], "systems": {"local_only": {"f1": _e(.95, .01, 3), "roc_auc": _e(.966, .003, 3)}}, "per_attack_family": {}}
    r = cr.compare(OLD, new3)["systems"]["local_only"]
    assert r["f1"]["p"] < 0.05 and r["f1"]["verdict"] == "B higher (p<0.05)"
    assert r["roc_auc"]["p"] == pytest.approx(1.0) and r["roc_auc"]["verdict"] == "within noise"


def test_negative_difference_and_no_verdict_cases():
    worse = {"systems": {"local_only": {"f1": _e(.70, .01, 3)}}, "per_attack_family": {}}
    assert cr.compare(OLD, worse)["systems"]["local_only"]["f1"]["verdict"] == "B lower (p<0.05)"
    one_vs_one = cr.compare_entries(_e(.5, 0, 1), _e(.6, 0, 1))
    assert one_vs_one["verdict"].startswith("no verdict") and one_vs_one["p"] is None and one_vs_one["z"] is None
    assert cr.compare_entries(_e(.5, 0.0, 3), _e(.6, 0.0, 1))["verdict"].startswith("no verdict")      # zero seed variance
    assert cr.compare_entries(None, _e(.6, 0, 3)) is None and cr.compare_entries(_e(float("nan"), 0, 3), _e(.6, 0, 3)) is None


def test_only_common_systems_and_families_are_compared():
    other = {"systems": {"fedavg": {"f1": _e(.8, .1, 3)}}, "per_attack_family": {"DoS": {"recall": _e(.9, .01, 3)}}}
    r = cr.compare(OLD, other)
    assert r["systems"] == {} and r["per_attack_family"] == {}


def test_cli_writes_markdown_and_json(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "multi_seed_summary.json").write_text(json.dumps(OLD))
    (b / "multi_seed_summary.json").write_text(json.dumps(NEW1))
    assert cr.main(["--a", str(a), "--b", str(b), "--label-a", "old scaling", "--label-b", "std fallback"]) == 0
    md = (b / "compare_runs_report.md").read_text(encoding="utf-8")
    for needle in ("std fallback vs old scaling", "Web Attacks", "recall", "beyond noise, B higher (indicative)", "+19.5 pts"):
        assert needle in md
    assert json.loads((b / "compare_runs_report.json").read_text())["systems"]["local_only"]["f1"]["delta"] == pytest.approx(0.013)
    with pytest.raises(FileNotFoundError):
        cr.load_summary(tmp_path / "missing")
