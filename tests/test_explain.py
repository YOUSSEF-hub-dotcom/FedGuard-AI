"""Torch/SHAP tests of the attribution computations and the explain runner (Phase 7)."""
from __future__ import annotations

import json

import numpy as np
import pytest

import config
from explain.scores import (background_summary, permutation_shap, reconstruction_feature_errors,
                            top_reconstruction_contributors)
from models.autoencoder import NetworkAutoencoder, reconstruction_errors


def test_reconstruction_feature_errors_sum_to_the_mse():
    model = NetworkAutoencoder(63)
    X = np.random.default_rng(0).normal(0, 1, (40, 63)).astype(np.float32)
    per_feature = reconstruction_feature_errors(model, X)
    assert per_feature.shape == (40, 63) and (per_feature >= 0).all()
    np.testing.assert_allclose(per_feature.sum(axis=1), reconstruction_errors(model, X), rtol=1e-5, atol=1e-7)


def test_top_reconstruction_contributors_sorted_and_named():
    model = NetworkAutoencoder(63)
    x = np.random.default_rng(1).normal(0, 1, 63).astype(np.float32)
    names = [f"feat_{i}" for i in range(63)]
    top = top_reconstruction_contributors(model, x, names, k=4)
    assert len(top) == 4 and [t["contribution"] for t in top] == sorted((t["contribution"] for t in top), reverse=True)
    assert all(t["feature"] in names for t in top) and sum(t["share"] for t in top) <= 1.0 + 1e-6


def test_background_summary_shape():
    bg = background_summary(np.random.default_rng(0).normal(size=(300, 5)), k=4, seed=0)
    assert bg.shape == (4, 5) and bg.dtype == np.float32
    small = np.random.default_rng(1).normal(size=(3, 5))
    assert background_summary(small, k=10).shape[0] == 3                            # k is capped by the pool size


def test_permutation_shap_is_exact_on_a_linear_function_and_additive():
    pytest.importorskip("shap")
    rng = np.random.default_rng(0)
    w = np.array([2.0, -1.0, 0.0, 0.5])
    f = lambda X: np.asarray(X, dtype=np.float64) @ w
    background = rng.normal(size=(8, 4)).astype(np.float32)
    X = rng.normal(size=(6, 4)).astype(np.float32)
    values, base = permutation_shap(f, X, background, permutations=3, seed=0)
    np.testing.assert_allclose(values, w * (X - background.mean(axis=0)), atol=1e-5)        # phi_j = w_j (x_j - E[bg_j])
    np.testing.assert_allclose(base + values.sum(axis=1), f(X), atol=1e-5)                    # additivity


def test_end_to_end_explain_on_synthetic_client(tmp_path):
    pytest.importorskip("shap")
    from evaluation.experiments import run_evaluation
    from explain.run_explain import run_explain
    from privacy.synthetic import make_synthetic_clients

    clients_dir, schema_path = make_synthetic_clients(tmp_path / "data", n_train=200, n_val_normal=100, n_val_attack=50)
    kw = {"dbscan": {"min_samples": 4, "max_fit_samples": 100},
          "hdbscan": {"min_cluster_size": 10, "min_samples": 4, "max_fit_samples": 100},
          "kmeans": {"n_clusters": 3, "max_fit_samples": 100}}
    eval_dir = tmp_path / "eval"
    run_evaluation(clients_dir=clients_dir, schema_path=schema_path, eval_dir=eval_dir, epochs=1, rounds=1, local_epochs=1,
                   batch_size=32, device="cpu", seed=42, reference_fl=True, run_dp=False, detector_kwargs=kw,
                   data_source="synthetic")
    res = run_explain(eval_dir=eval_dir, client="client_1", clients_dir=clients_dir, schema_path=schema_path, device="cpu",
                      per_family=10, background_k=3, permutations=2, top_k=5)
    family = config.CLIENT_ATTACKS["client_1"]
    assert set(res["groups"]) == {config.NORMAL, family} and family in res["detection"]
    assert res["meta"]["max_shap_additivity_error"] < 1e-6 and res["meta"]["n_features"] == len(res["feature_names"])
    for g in res["groups"].values():
        assert g["n"] == 10 and len(g["shap_top"]) == 5 and abs(sum(g["recon_importance"]) - 1.0) < 1e-6
    out = eval_dir / "explain" / "client_1"
    assert "Explainability report" in (out / "explain_report.md").read_text(encoding="utf-8")
    assert json.loads((out / "explain_results.json").read_text())["meta"]["client"] == "client_1"
