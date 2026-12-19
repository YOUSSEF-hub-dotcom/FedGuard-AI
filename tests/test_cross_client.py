"""Phase 5 cross-client study: cell/matrix mechanics (fake scorers) and an end-to-end synthetic run."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.preprocessing import RobustScaler

import config
from evaluation import cross_client as cc


class _FakeScorer:
    """score = mean of the features; anomaly iff score > 0.5 (no torch needed)."""
    def score_arrays(self, X):
        s = np.asarray(X, dtype=np.float64).mean(1)
        return {"hybrid_score": s, "is_anomaly": s > 0.5}


def _split(name, n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(np.int8)
    raw = rng.normal(0, 1, (n, 4)) + y[:, None] * 3.0
    return raw, y


def test_build_matrix_target_uses_stored_features_and_source_rescales_raw():
    raw_a, y = _split("a", seed=1)
    raw_b, _ = _split("b", seed=2)
    scalers = {"a": RobustScaler().fit(raw_a[y == 0]), "b": RobustScaler().fit(raw_b[y == 0] * 5 + 7)}
    stored = {"a": scalers["a"].transform(raw_a), "b": scalers["b"].transform(raw_b)}
    targets = {k: SimpleNamespace(name=k, X=stored[k].astype(np.float32), y=y) for k in "ab"}
    scorers = {"a": _FakeScorer(), "b": _FakeScorer()}
    raw = {"a": raw_a, "b": raw_b}

    tgt = cc.build_matrix(scorers, targets, scaling="target")
    src = cc.build_matrix(scorers, targets, scaling="source", scalers=scalers, raw=raw)
    for s in "ab":                                                         # the diagonal never depends on the mode
        assert src[s][s]["fpr"] == pytest.approx(tgt[s][s]["fpr"])
    # off-diagonal cell (source=b, target=a): b's scaler applied to a's RAW flows differs from a's stored features
    assert src["b"]["a"]["fpr"] != tgt["b"]["a"]["fpr"]
    expected = cc._clip(scalers["b"].transform(raw_a)).astype(np.float32)
    exp_cell = cc.evaluate_cell(_FakeScorer(), expected, y)
    assert src["b"]["a"] == pytest.approx(exp_cell)


def test_source_scaling_without_raw_is_rejected_and_bad_mode_too():
    targets = {"a": SimpleNamespace(name="a", X=np.zeros((4, 2), np.float32), y=np.array([0, 0, 1, 1], np.int8)),
               "b": SimpleNamespace(name="b", X=np.zeros((4, 2), np.float32), y=np.array([0, 0, 1, 1], np.int8))}
    with pytest.raises(ValueError):
        cc.build_matrix({"a": _FakeScorer()}, targets, scaling="source")
    with pytest.raises(ValueError):
        cc.build_matrix({"a": _FakeScorer()}, targets, scaling="bogus")


def test_evaluate_cell_reports_all_keys():
    X, y = _split("a")
    cell = cc.evaluate_cell(_FakeScorer(), X.astype(np.float32), y)
    assert set(cc.CELL_KEYS) <= set(cell) and 0.0 <= cell["fpr"] <= 1.0 and cell["prevalence"] == pytest.approx(0.5)


def test_load_raw_features_looks_up_by_row_id(tmp_path):
    import pandas as pd
    frame = pd.DataFrame({config.ROW_ID_COL: np.arange(10), "f0": np.arange(10.0), "f1": np.arange(10.0) * 2})
    path = tmp_path / "cleaned.parquet"
    frame.to_parquet(path)
    out = cc.load_raw_features(path, ["f0", "f1"], {"c1": np.array([7, 2]), "c2": np.array([2, 9, 0])})
    np.testing.assert_array_equal(out["c1"], [[7, 14], [2, 4]])
    np.testing.assert_array_equal(out["c2"][:, 0], [2, 9, 0])


def test_missing_artifacts_give_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="evaluation.experiments --run"):
        cc.winning_detector(tmp_path)


def test_end_to_end_on_synthetic_clients(tmp_path):
    from evaluation.experiments import run_evaluation
    from privacy.synthetic import make_synthetic_clients

    clients_dir, schema_path = make_synthetic_clients(tmp_path / "data", n_train=200, n_val_normal=100, n_val_attack=50)
    kw = {"dbscan": {"min_samples": 4, "max_fit_samples": 100},
          "hdbscan": {"min_cluster_size": 10, "min_samples": 4, "max_fit_samples": 100},
          "kmeans": {"n_clusters": 3, "max_fit_samples": 100}}
    eval_dir = tmp_path / "eval"
    base = run_evaluation(clients_dir=clients_dir, schema_path=schema_path, eval_dir=eval_dir, epochs=1, rounds=1,
                          local_epochs=1, batch_size=32, device="cpu", seed=42, reference_fl=True, run_dp=False,
                          detector_kwargs=kw, data_source="synthetic")
    res = cc.run_cross_client(eval_dir=eval_dir, clients_dir=clients_dir, schema_path=schema_path, device="cpu",
                              cleaned_path=tmp_path / "does_not_exist.parquet",       # -> 'source' scaling skipped
                              do_loco=True, loco_clients=["client_1"], rounds=1, local_epochs=1, batch_size=32,
                              ae_transfer=True, detector_kwargs=kw)
    clients = list(config.CLIENT_ATTACKS)
    assert res["meta"]["scaling"] == "target"
    local = res["cells"]["local_only"]["target"]
    assert set(local) == set(clients) and all(set(row) == set(clients) for row in local.values())
    assert set(res["cells"]) == {"local_only", "fedavg", "fedprox", "centralized"}
    assert set(res["cells"]["centralized"]["target"]) == {cc.POOLED}
    # The diagonal must reproduce the standard per-client evaluation of the main run.
    for cid in clients:
        saved = base["per_client_test"][cid]["metrics"]
        assert local[cid][cid]["f1"] == pytest.approx(saved["f1"], abs=1e-6)
        assert local[cid][cid]["fpr"] == pytest.approx(saved["fpr"], abs=1e-6)
    # Moving a local pipeline to another (differently distributed) client must not be free.
    off = [local[s][t]["fpr"] for s in clients for t in clients if s != t]
    assert max(off) > np.mean([local[c][c]["fpr"] for c in clients])
    # LOCO ran for the requested client only and left a resumable checkpoint.
    assert set(res["loco"]["fedavg"]) == {"client_1"}
    assert 0.0 <= res["loco"]["fedavg"]["client_1"]["metrics"]["fpr"] <= 1.0
    assert (eval_dir / "loco" / "fedavg_holdout_client_1" / "autoencoder.pt").exists()
    assert set(res["loco_comparison"]["client_1"]) >= {"fed_loco", "local_own", "fed_all5", "local_ae_transfer"}
    # AE transfer: every target gets one entry per OTHER client and a finite mean.
    assert set(res["ae_transfer"]) == set(clients)
    for target, entry in res["ae_transfer"].items():
        assert set(entry["by_source"]) == set(clients) - {target}
        assert 0.0 <= entry["mean"]["fpr"] <= 1.0
    md = (eval_dir / "cross_client_report.md").read_text(encoding="utf-8")
    assert "Onboarding a new client" in md and "Matrices - local_only" in md
    assert json.loads((eval_dir / "cross_client_results.json").read_text())["meta"]["seed"] == 42
    for paradigm, chk in res["diagonal_check"].items():
        assert chk["f1"]["abs_diff"] < 1e-6, paradigm
