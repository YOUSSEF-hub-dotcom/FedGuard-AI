"""Torch-free tests of the attribution summaries (Phase 7)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from explain import summary as sm

NAMES = [f"f{i}" for i in range(6)]


def test_single_feature_auc_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    pos = np.round(rng.normal(0.5, 1, (300, 4)), 1)               # rounding creates ties
    neg = np.round(rng.normal(0.0, 1, (500, 4)), 1)
    got = sm.single_feature_auc(pos, neg)
    y = np.r_[np.ones(300), np.zeros(500)]
    expected = [roc_auc_score(y, np.r_[pos[:, j], neg[:, j]]) for j in range(4)]
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_separability_reports_direction_free_auc_and_sign():
    rng = np.random.default_rng(1)
    pos = rng.normal(0, 1, (400, 3)); neg = rng.normal(0, 1, (400, 3))
    pos[:, 1] += 3.0                                              # f1 much larger in the family
    neg[:, 2] += 3.0                                              # f2 much smaller in the family
    s = sm.separability(pos, neg, ["a", "b", "c"], k=2)
    assert {t["feature"] for t in s["top"]} == {"b", "c"} and s["max_auc"] > 0.95
    by = {t["feature"]: t for t in s["top"]}
    assert by["b"]["higher_in_family"] is True and by["c"]["higher_in_family"] is False


def test_top_k_features_order_and_share():
    top = sm.top_k_features(np.array([1.0, 5.0, 2.0, 2.0]), ["a", "b", "c", "d"], k=3)
    assert [t["feature"] for t in top] == ["b", "c", "d"]                      # stable order on ties
    assert top[0]["share"] == pytest.approx(0.5) and sum(t["share"] for t in top) == pytest.approx(0.9)


def test_rank_agreement_and_jaccard():
    a = np.arange(6.0)
    assert sm.spearman_agreement(a, a * 2 + 1) == pytest.approx(1.0)
    assert sm.spearman_agreement(a, -a) == pytest.approx(-1.0)
    assert np.isnan(sm.spearman_agreement(a, np.ones(6)))
    assert sm.jaccard_top_k(np.array([5, 4, 3, 0, 0, 0.]), np.array([5, 4, 0, 3, 0, 0.]), k=3) == pytest.approx(0.5)


def test_summarise_group_finds_dominant_features_and_normalises_recon_share():
    n = 50
    shap_values = np.zeros((n, 6)); shap_values[:, 2] = 3.0; shap_values[::2, 2] *= -1; shap_values[:, 0] = 0.5
    recon = np.full((n, 6), 0.01); recon[:, 4] = 1.0
    g = sm.summarise_group(shap_values, recon, NAMES, k=3)
    assert g["n"] == n and g["shap_top"][0]["feature"] == "f2" and g["recon_top"][0]["feature"] == "f4"
    assert abs(g["shap_top"][0]["mean_signed"]) < 1e-12                    # signs cancel, |.| does not
    assert sum(g["recon_importance"]) == pytest.approx(1.0) and len(g["shap_importance"]) == 6
    assert g["top5_shap_mass"] == pytest.approx(1.0)


def test_overlap_with_normal():
    groups = {"Normal": {"shap_importance": [5, 4, 3, 0, 0, 0]}, "A": {"shap_importance": [5, 4, 3, 0, 0, 0]},
              "B": {"shap_importance": [0, 0, 0, 5, 4, 3]}}
    ov = sm.overlap_with_normal(groups, k=3)
    assert ov == {"A": pytest.approx(1.0), "B": pytest.approx(0.0)} and sm.overlap_with_normal({"A": {}}) == {}


def test_render_markdown_has_all_sections():
    g = sm.summarise_group(np.random.default_rng(0).normal(size=(20, 6)), np.abs(np.random.default_rng(1).normal(size=(20, 6))), NAMES, 3)
    res = {"meta": {"client": "client_1", "top_k": 3}, "detection": {"Web Attacks": {"n": 215, "recall": .04, "roc_auc": .8, "tpr_at_1pct_fpr": .0, "tpr_at_5pct_fpr": .1}},
           "separability": {"Web Attacks": {"max_auc": .7, "top": [{"feature": "f1", "auc": .7, "higher_in_family": True}]}, "Normal": {"top": []}},
           "groups": {"Normal": g, "Web Attacks": g}, "overlap_with_normal": {"Web Attacks": .8}}
    md = sm.render_markdown(res)
    for needle in ("Detection summary", "Web Attacks", "Normal flows (what drives false alarms)", "How to read this", "`f1`", "0.800"):
        assert needle in md
