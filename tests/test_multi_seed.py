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


# --------------------------------------------------------------------------- #
# Cross-client section (fixtures use the real seed 42/43/44 numbers of the Phase-5 study)
# --------------------------------------------------------------------------- #
def _cc_summary(own, other):
    """own/other: dict metric -> value (fractions)."""
    return {"own": own, "other": other, "n_own": 5, "n_other": 20, "gap": {k: other[k] - own[k] for k in own}}


_SOURCE = {   # (own, other) for (fpr, tpr5, tpr1, auc, f1) read from the three published 'source' summaries
    "local_only": [((.049, .835, .274, .965, .874), (.097, .619, .201, .937, .844)),
                   ((.049, .884, .273, .969, .902), (.102, .621, .179, .940, .868)),
                   ((.050, .826, .241, .964, .868), (.092, .609, .174, .936, .841))],
    "fedavg": [((.049, .813, .444, .961, .858), (.099, .626, .321, .933, .827)),
               ((.050, .783, .416, .958, .843), (.092, .588, .264, .931, .817)),
               ((.050, .566, .148, .936, .686), (.090, .377, .108, .903, .662))],
}
_KEYS = ("fpr", "tpr_at_5pct_fpr", "tpr_at_1pct_fpr", "roc_auc", "f1")


def _write_cc(tmp_path, with_loco_first=True):
    for i, seed in enumerate((42, 43, 44)):
        run = tmp_path / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        summary = {p: {"source": _cc_summary(dict(zip(_KEYS, v[i][0])), dict(zip(_KEYS, v[i][1])))} for p, v in _SOURCE.items()}
        doc = {"summary": summary, "loco_comparison": {}}
        if seed == 42:
            fed = [.690, .802, .623, .892, .788]; ae = [.601, .715, .691, .829, .787]
            doc["loco_comparison"] = {f"client_{c + 1}": {
                "fed_loco": {"tpr_at_5pct_fpr": fed[c], "tpr_at_1pct_fpr": .3, "roc_auc": .95, "fpr": .05, "f1": .8},
                "local_ae_transfer": {"tpr_at_5pct_fpr": ae[c], "tpr_at_1pct_fpr": .29, "roc_auc": .945, "fpr": .05, "f1": .79}}
                for c in range(5)}
        (run / "cross_client_results.json").write_text(json.dumps(doc))


def test_cross_client_mean_std_and_consistent_transfer_drop(tmp_path):
    _write_cc(tmp_path)
    s = ms.summarise_cross_client(ms.load_cross_client(tmp_path))
    lt = s["paradigms"]["local_only"]["tpr_at_5pct_fpr"]
    assert lt["own"]["mean"] == pytest.approx(0.84833, abs=1e-4) and lt["own"]["std"] == pytest.approx(0.03121, abs=1e-4)
    assert lt["other"]["mean"] == pytest.approx(0.61633, abs=1e-4) and lt["other"]["std"] == pytest.approx(0.00643, abs=1e-4)
    assert lt["gap"]["negative"] == 3 and lt["gap"]["consistent"] is True
    fpr = s["paradigms"]["fedavg"]["fpr"]["gap"]
    assert fpr["positive"] == 3 and fpr["consistent"] is True and fpr["mean"] == pytest.approx(0.0457, abs=2e-3)
    assert s["paradigms"]["fedavg"]["tpr_at_5pct_fpr"]["own"]["std"] == pytest.approx(0.13478, abs=1e-3)


def test_onboarding_difference_matches_the_published_table(tmp_path):
    _write_cc(tmp_path)
    ob = ms.summarise_cross_client(ms.load_cross_client(tmp_path))["onboarding"]
    assert list(ob) == ["seed_42"]                                     # only seeds that ran LOCO / AE transfer
    d = ob["seed_42"]["fed_loco_minus_local_ae_transfer"]["tpr_at_5pct_fpr"]
    assert d["mean_diff"] == pytest.approx(0.0344, abs=1e-3) and d["clients_higher"] == 4 and d["n_clients"] == 5


def test_cli_adds_cross_client_section_only_when_present(tmp_path):
    runs = tmp_path / "runs"; runs.mkdir()
    _write(runs, [_doc(0.5, 0.55), _doc(0.6, 0.66), _doc(0.7, 0.72)])           # seed_0..2 (no cross-client files)
    assert ms.main(["--runs-dir", str(runs), "--out-dir", str(tmp_path / "a")]) == 0
    assert "Cross-client transfer" not in (tmp_path / "a" / "multi_seed_report.md").read_text(encoding="utf-8")
    _write_cc(runs)                                                                # seed_42..44 with cross-client files
    for seed in (42, 43, 44):                                                      # they also need all_experiments.json
        (runs / f"seed_{seed}" / "all_experiments.json").write_text(json.dumps(_doc(0.5, 0.6)))
    assert ms.main(["--runs-dir", str(runs), "--out-dir", str(tmp_path / "b"), "--pattern", "seed_4*"]) == 0
    md = (tmp_path / "b" / "multi_seed_report.md").read_text(encoding="utf-8")
    assert "Cross-client transfer" in md and "Onboarding a new client - seed_42" in md and "fed_loco higher on 4/5" in md
    assert (json.loads((tmp_path / "b" / "multi_seed_summary.json").read_text())["cross_client"]["scaling"] == "source")
