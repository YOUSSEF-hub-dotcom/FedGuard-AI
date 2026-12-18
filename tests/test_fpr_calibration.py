"""Torch-free tests: joint FPR calibration maths and the prevalence-aware metrics."""
from __future__ import annotations

import numpy as np
import pytest

import config
from evaluation.metrics import detection_metrics, macro_average, tpr_at_fpr
from models.calibration import fpr_calibration_scale


def _two_detector_scores(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.lognormal(0, 1, n), rng.lognormal(0, 1, n)       # independent rec / cluster scores


def test_or_of_two_95th_percentile_rules_overshoots_target_fpr():
    rec, clu = _two_detector_scores()
    tau, thr = np.percentile(rec, 95), np.percentile(clu, 95)
    fpr = np.mean((rec > tau) | (clu > thr))
    assert fpr > 0.09          # ~1 - 0.95**2 = 9.75 %, the bug this phase fixes


def test_joint_scale_hits_target_fpr_and_matches_scaled_thresholds():
    rec, clu = _two_detector_scores()
    tau, thr = np.percentile(rec, 95), np.percentile(clu, 95)
    hybrid = np.maximum(rec / tau, clu / thr)
    for target in (0.01, 0.05, 0.10):
        s = fpr_calibration_scale(hybrid, target)
        flags_scaled = (rec > tau * s) | (clu > thr * s)          # what the scorer does after rescaling
        assert flags_scaled.mean() == pytest.approx(target, abs=2e-3)
        assert np.array_equal(flags_scaled, hybrid > s)           # OR rule == hybrid_score > scale


def test_calibration_scale_is_label_free_and_validated():
    with pytest.raises(ValueError):
        fpr_calibration_scale(np.ones(10), 0.0)
    with pytest.raises(ValueError):
        fpr_calibration_scale(np.array([]), 0.05)
    with pytest.raises(ValueError):
        fpr_calibration_scale(np.array([1.0, np.nan]), 0.05)


def test_tpr_at_fpr_perfect_random_and_single_class():
    y = np.r_[np.zeros(1000), np.ones(1000)].astype(int)
    assert tpr_at_fpr(y, np.r_[np.zeros(1000), np.ones(1000)] + np.random.default_rng(0).normal(0, 1e-6, 2000), 0.01) == 1.0
    rnd = tpr_at_fpr(y, np.random.default_rng(1).random(2000), 0.05)
    assert 0.0 <= rnd < 0.15                                      # ~ chance level (5 %)
    assert np.isnan(tpr_at_fpr(np.zeros(10, int), np.arange(10.0), 0.05))


def test_detection_metrics_reports_prevalence_lift_and_tpr_at_fpr():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.05).astype(int)                   # 5 % prevalence
    good = y + rng.normal(0, 0.3, y.size)
    rand = rng.random(y.size)
    m_good = detection_metrics(y, good, good > 0.5)
    m_rand = detection_metrics(y, rand, rand > 0.5)
    assert m_good["prevalence"] == pytest.approx(y.mean())
    assert m_good["pr_auc_lift"] > 0.8 and abs(m_rand["pr_auc_lift"]) < 0.1
    assert m_good["tpr_at_1pct_fpr"] > m_rand["tpr_at_1pct_fpr"]
    assert m_good["tpr_at_5pct_fpr"] >= m_good["tpr_at_1pct_fpr"]
    assert 0.0 <= m_rand["pr_auc"] <= 1.0
    # raw PR-AUC of a RANDOM scorer is ~prevalence, which is why PR-AUC alone is misleading across clients
    assert m_rand["pr_auc"] == pytest.approx(y.mean(), abs=0.02)


def test_one_class_slice_gives_nan_for_new_metrics():
    m = detection_metrics(np.zeros(5, int), np.arange(5.0), np.zeros(5, bool))
    assert np.isnan(m["pr_auc_lift"]) and np.isnan(m["tpr_at_1pct_fpr"])


def test_macro_average_includes_new_metrics():
    out = macro_average({"a": {"tpr_at_1pct_fpr": 0.2, "pr_auc_lift": 0.4},
                         "b": {"tpr_at_1pct_fpr": 0.6, "pr_auc_lift": float("nan")}})
    assert out["tpr_at_1pct_fpr"] == pytest.approx(0.4) and out["pr_auc_lift"] == pytest.approx(0.4)


def test_config_defaults():
    assert config.TARGET_FPR == 0.05 and config.REPORT_FPRS == (0.01, 0.05)
