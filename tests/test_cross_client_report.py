"""Torch-free tests for the cross-client aggregation/markdown (Phase 5)."""
from __future__ import annotations

import math

import pytest

from evaluation import cross_client_report as cr

CLIENTS = ["client_1", "client_2", "client_3"]


def _cell(fpr, tpr5=0.8, tpr1=0.3, roc=0.95, f1=0.8):
    return {"fpr": fpr, "recall": 0.8, "f1": f1, "roc_auc": roc, "pr_auc_lift": 0.7,
            "tpr_at_1pct_fpr": tpr1, "tpr_at_5pct_fpr": tpr5}


def _matrix(own_fpr=0.05, other_fpr=0.20, own_tpr5=0.9, other_tpr5=0.6):
    return {s: {t: (_cell(own_fpr, own_tpr5) if s == t else _cell(other_fpr, other_tpr5)) for t in CLIENTS} for s in CLIENTS}


def test_own_vs_other_means_and_gap():
    r = cr.own_vs_other(_matrix())
    assert r["n_own"] == 3 and r["n_other"] == 6
    assert r["own"]["fpr"] == pytest.approx(0.05) and r["other"]["fpr"] == pytest.approx(0.20)
    assert r["gap"]["fpr"] == pytest.approx(0.15) and r["gap"]["tpr_at_5pct_fpr"] == pytest.approx(-0.3)


def test_pooled_scorer_has_only_own_cells():
    r = cr.own_vs_other({cr.POOLED: {t: _cell(0.05) for t in CLIENTS}})
    assert r["n_own"] == 3 and r["n_other"] == 0 and math.isnan(r["other"]["fpr"]) and math.isnan(r["gap"]["fpr"])


def test_nan_cells_are_ignored_in_means():
    m = _matrix()
    m["client_1"]["client_2"]["fpr"] = float("nan")
    assert cr.own_vs_other(m)["other"]["fpr"] == pytest.approx(0.20)


def test_loco_comparison_collects_the_four_systems():
    cells = {"local_only": {"source": _matrix()}, "fedavg": {"source": _matrix(own_fpr=0.06, other_fpr=0.07)}}
    loco = {"fedavg": {"client_2": {"metrics": _cell(0.09, tpr5=0.7)}}}
    row = cr.loco_comparison(cells, loco, "fedavg")["client_2"]
    assert row["local_own"]["fpr"] == pytest.approx(0.05)
    assert row["local_zero_shot"]["fpr"] == pytest.approx(0.20)          # mean over the two OTHER sources
    assert row["fed_all5"]["fpr"] == pytest.approx(0.06)
    assert row["fed_loco"]["fpr"] == pytest.approx(0.09) and row["fed_loco"]["tpr_at_5pct_fpr"] == pytest.approx(0.7)


def test_markdown_contains_tables_matrices_loco_and_caveats():
    cells = {"local_only": {"source": _matrix(), "target": _matrix(other_fpr=0.4)},
             "fedavg": {"source": _matrix(0.05, 0.06), "target": _matrix(0.05, 0.06)},
             "centralized": {"target": {cr.POOLED: {t: _cell(0.05) for t in CLIENTS}}}}
    loco = {"fedavg": {"client_1": {"metrics": _cell(0.08)}}}
    md = cr.render_markdown(cells, loco, clients=CLIENTS, meta={"seed": 42})
    for needle in ("Summary - scaling = `source`", "Summary - scaling = `target`", "Matrices - local_only",
                   "Matrices - centralized", "Onboarding a new client - fedavg", "local_zero_shot", "single seed", "seed: `42`"):
        assert needle in md
    assert "**5.0%**" in md and "20.0%" in md                              # diagonal bold, percent formatting
    assert "n/a" in md                                                      # centralized has no 'other'


def test_summarise_has_every_paradigm_and_scaling():
    s = cr.summarise({"local_only": {"source": _matrix(), "target": _matrix()}})
    assert set(s["local_only"]) == {"source", "target"}


def test_loco_comparison_falls_back_to_target_scaling_when_source_is_missing():
    cells = {"local_only": {"target": _matrix()}, "fedavg": {"target": _matrix(0.06, 0.07)}}
    row = cr.loco_comparison(cells, {"fedavg": {"client_2": {"metrics": _cell(0.09)}}}, "fedavg")["client_2"]
    assert row["local_own"]["fpr"] == pytest.approx(0.05) and row["fed_all5"]["fpr"] == pytest.approx(0.06)
    assert "local_zero_shot" in row


def _ae(tpr5, roc=0.9):
    return {"mean": {**_cell(0.05, tpr5=tpr5), "roc_auc": roc}}


def test_ae_transfer_is_added_as_the_like_for_like_baseline():
    cells = {"local_only": {"source": _matrix()}, "fedavg": {"source": _matrix(0.05, 0.06)}}
    loco = {"fedavg": {"client_1": {"metrics": _cell(0.05, tpr5=0.8, roc=0.95)},
                       "client_2": {"metrics": _cell(0.05, tpr5=0.6, roc=0.90)}}}
    ae = {"client_1": _ae(0.7, 0.92), "client_2": _ae(0.7, 0.93)}
    table = cr.loco_comparison(cells, loco, "fedavg", ae_transfer=ae)
    assert table["client_1"]["local_ae_transfer"]["tpr_at_5pct_fpr"] == pytest.approx(0.7)
    md = cr.render_markdown(cells, loco, clients=CLIENTS, ae_transfer=ae)
    assert "local_ae_transfer" in md and "like-for-like" in md
    assert "fed_loco minus local_ae_transfer" in md
    assert "| tpr_at_5pct_fpr | +0.0 pts | 1/2 |" in md or "| tpr_at_5pct_fpr | +0.0" in md  # (0.1 - 0.1)/2


def test_ae_transfer_only_without_loco_still_renders_a_table():
    cells = {"local_only": {"source": _matrix()}, "fedavg": {"source": _matrix()}}
    md = cr.render_markdown(cells, None, clients=CLIENTS, ae_transfer={"client_1": _ae(0.7)})
    assert "Onboarding a new client" in md and "local_ae_transfer" in md and "fed_loco minus" not in md
