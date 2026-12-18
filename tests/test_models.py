"""Phase 3 tests: Autoencoder, 3 clustering detectors, selector, hybrid scorer, local runner."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from torch import nn

import config
from models.anomaly_scoring import (HybridAnomalyScorer, benchmark_detectors, detection_metrics, select_best_detector)
from models.autoencoder import (NetworkAutoencoder, TrainConfig, extract_latents, has_batchnorm, load_checkpoint,
                                reconstruction_errors, save_checkpoint, train_autoencoder)
from models.clustering_base import ClusterAnomalyDetector
from models.data import ClientData
from models.dbscan_detector import DBSCANAnomalyDetector, estimate_eps
from models.hdbscan_detector import HDBSCANAnomalyDetector
from models.kmeans_detector import KMeansAnomalyDetector
from models.train_local_baseline import choose_global_winner, run_client

DETECTORS = [KMeansAnomalyDetector, DBSCANAnomalyDetector, HDBSCANAnomalyDetector]


# --------------------------------------------------------------------------- #
# Config / data contracts
# --------------------------------------------------------------------------- #
def test_scaled_clip_default_is_20():
    assert config.SCALED_CLIP == 20.0


def test_loader_drops_metadata_and_clips(synth):
    d = ClientData("client_1", synth.clients_dir, synth.schema_path)
    X, y = d.load("val")                                  # fixture planted a 5e8 value
    assert X.shape[1] == synth.n_features == 63 and X.dtype == np.float32
    assert X.max() <= config.SCALED_CLIP and X.min() >= -config.SCALED_CLIP
    assert y.dtype == np.int8 and set(np.unique(y)) == {0, 1}
    assert (d.load("train")[1] == 0).all()


# --------------------------------------------------------------------------- #
# Autoencoder
# --------------------------------------------------------------------------- #
def test_autoencoder_architecture_shapes_dtype():
    m = NetworkAutoencoder(63).eval()          # eval: dropout off so repeated forwards agree
    linear = [(l.in_features, l.out_features) for l in m.modules() if isinstance(l, nn.Linear)]
    assert linear == [(63, 48), (48, 24), (24, 12), (12, 24), (24, 48), (48, 63)]
    x = torch.randn(16, 63)
    z, xh, err = m.encode(x), m(x), m.compute_reconstruction_error(x)
    assert z.shape == (16, 12) and xh.shape == x.shape == (16, 63) and err.shape == (16,)
    assert z.dtype == xh.dtype == err.dtype == torch.float32
    assert m.decode(z).shape == (16, 63)
    np.testing.assert_allclose(err.detach(), ((x - xh) ** 2).mean(1).detach(), rtol=1e-5)


def test_autoencoder_opacus_compatible_no_batchnorm():
    m = NetworkAutoencoder(63)
    assert not has_batchnorm(m)
    assert any(isinstance(l, nn.LayerNorm) for l in m.modules())
    assert any(isinstance(l, nn.LeakyReLU) for l in m.modules())
    assert any(isinstance(l, nn.Dropout) and l.p == 0.1 for l in m.modules())
    assert isinstance(list(m.decoder)[-1], nn.Linear)       # linear output layer
    opacus = pytest.importorskip("opacus")
    from opacus.validators import ModuleValidator
    assert ModuleValidator.validate(m, strict=False) == []


def test_train_autoencoder_learns_and_checkpoint_roundtrip(synth, tmp_path):
    d = ClientData("client_2", synth.clients_dir, synth.schema_path)
    Xv = d.val_normal()
    model, hist = train_autoencoder(d.X_train, Xv, cfg=TrainConfig(epochs=8, device="cpu", patience=3), verbose=False)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["best_val_loss"] <= min(hist["val_loss"]) + 1e-9
    X_val, y_val = d.load("val")
    err = reconstruction_errors(model, X_val)
    assert err[y_val == 1].mean() > 2 * err[y_val == 0].mean()     # attacks reconstruct worse
    save_checkpoint(model, tmp_path / "autoencoder.pt")
    assert (tmp_path / "model_config.json").exists()
    m2 = load_checkpoint(tmp_path / "autoencoder.pt", "cpu")
    np.testing.assert_allclose(reconstruction_errors(m2, X_val[:50]), err[:50], rtol=1e-5)


def test_early_stopping_triggers(synth):
    d = ClientData("client_1", synth.clients_dir, synth.schema_path)
    _, hist = train_autoencoder(d.X_train, d.val_normal(), cfg=TrainConfig(epochs=200, patience=2, lr=1e-2, device="cpu"), verbose=False)
    assert hist["epochs_run"] < 200


# --------------------------------------------------------------------------- #
# Clustering detectors
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    Z = np.concatenate([rng.normal(0, 1, (4000, 12)), rng.normal(8, 0.5, (2000, 12))]).astype(np.float32)
    val = np.concatenate([rng.normal(0, 1, (800, 12)), rng.normal(8, 0.5, (400, 12))]).astype(np.float32)
    out = rng.normal(25, 3, (200, 12)).astype(np.float32)
    return Z, val, out


@pytest.mark.parametrize("Det", DETECTORS)
def test_detector_interface_speed_and_separation(Det, blobs, tmp_path):
    Z, val, out = blobs
    det: ClusterAnomalyDetector = Det().fit(Z)
    thr = det.calibrate(val, 99.0)
    assert np.isfinite(thr)
    batch = np.concatenate([val, out])
    t = time.perf_counter()
    labels, scores, flags = det.predict(batch)
    assert time.perf_counter() - t < 2.0                                   # fast batch inference on unseen data
    assert labels.shape == scores.shape == flags.shape == (len(batch),)
    assert labels.dtype == np.int32 and scores.dtype == np.float32 and flags.dtype == bool
    assert ((labels == -1) == flags).all()                                  # -1 <=> cluster anomaly
    assert flags[: len(val)].mean() < 0.05                                  # dense clusters stay normal
    assert flags[len(val):].mean() > 0.95                                   # synthetic outliers are caught
    assert scores[len(val):].min() > np.median(scores[: len(val)])
    joblib.dump(det, tmp_path / "d.joblib")                                 # persistence incl. rebuilt KD-tree
    np.testing.assert_allclose(joblib.load(tmp_path / "d.joblib").predict(out[:20])[1], scores[len(val): len(val) + 20], rtol=1e-5)


def test_dbscan_noise_rule_and_eps_heuristic(blobs):
    Z, _, out = blobs
    eps = estimate_eps(Z, k=10)
    assert eps > 0
    det = DBSCANAnomalyDetector(min_samples=10).fit(Z)
    assert det.threshold == 1.0                                             # uncalibrated: score > 1 <=> dist > eps
    assert len(det.components_) <= len(Z) and det.components_.dtype == np.float32
    assert det.predict(out)[2].all()
    assert DBSCANAnomalyDetector(max_fit_samples=1000).fit(Z).components_.shape[0] <= 1000


def test_hdbscan_handles_varying_density():
    rng = np.random.default_rng(1)
    Z = np.concatenate([rng.normal(0, 0.2, (3000, 12)), rng.normal(10, 3.0, (3000, 12))]).astype(np.float32)
    det = HDBSCANAnomalyDetector(min_cluster_size=50).fit(Z)
    far_from_dense = np.full((50, 12), 1.5, np.float32)                     # tight cluster is 0.2-wide: 1.5 is far
    inside_sparse = rng.normal(10, 3.0, (500, 12)).astype(np.float32)       # sparse but normal
    det.calibrate(rng.normal(10, 3.0, (500, 12)).astype(np.float32), 99.0)
    assert det.predict(far_from_dense)[2].mean() > 0.9
    assert det.predict(inside_sparse)[2].mean() < 0.1


# --------------------------------------------------------------------------- #
# Selector
# --------------------------------------------------------------------------- #
def _r(f1, pr, fpr=0.01):
    return {"f1": f1, "pr_auc": pr, "fpr": fpr}


def test_selector_picks_highest_score_and_tiebreaks():
    res = {"kmeans": _r(0.60, 0.70), "dbscan": _r(0.80, 0.60), "hdbscan": _r(0.75, 0.90)}
    assert select_best_detector(res, "f1") == "dbscan"
    assert select_best_detector(res, "pr_auc") == "hdbscan"
    assert select_best_detector({"a": _r(0.8, 0.5), "b": _r(0.8, 0.7)}, "f1") == "b"          # tie -> PR-AUC
    assert select_best_detector({"a": _r(float("nan"), 0.5), "b": _r(0.1, 0.1)}, "f1") == "b"  # NaN never wins
    with pytest.raises(ValueError):
        select_best_detector(res, "accuracy")


def test_benchmark_runs_all_three_and_selects(blobs):
    Z, val, out = blobs
    Zv, yv = np.concatenate([val, out]), np.r_[np.zeros(len(val)), np.ones(len(out))].astype(int)
    dets, res = benchmark_detectors(Z, Zv, yv)
    assert set(dets) == set(res) == {"kmeans", "dbscan", "hdbscan"}
    for m in res.values():
        assert {"precision", "recall", "f1", "pr_auc", "fpr", "latency_ms_per_1k"} <= set(m)
    best = select_best_detector(res)
    assert res[best]["f1"] == max(m["f1"] for m in res.values())


def test_detection_metrics_values():
    m = detection_metrics(np.array([0, 0, 1, 1]), np.array([.1, .6, .4, .9]), np.array([0, 1, 0, 1], bool))
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5 and m["fpr"] == 0.5


# --------------------------------------------------------------------------- #
# Hybrid scorer
# --------------------------------------------------------------------------- #
class _ZeroAE(NetworkAutoencoder):
    """Deterministic stub: x_hat = 0 (so E(x) = mean(x^2)); latent = first 12 features."""
    def forward(self, x): return torch.zeros_like(x)
    def encode(self, x): return x[:, :12]


class _FlagDet(ClusterAnomalyDetector):
    name = "stub"
    def fit(self, Z): return self
    def _assign(self, Z): return np.zeros(len(Z), np.int32), Z[:, 0].astype(np.float32)   # score = Z[:,0]


def test_hybrid_severity_logic_and_contract_fields():
    det = _FlagDet(); det.threshold = 1.0
    scorer = HybridAnomalyScorer(_ZeroAE(63), det, tau_rec=1.0, device="cpu")
    def row(f0, rest):                       # first feature drives cluster score; `rest` drives rec error
        r = np.full(63, rest, np.float32); r[0] = f0; return r
    X = np.stack([row(0.5, 0.0),             # cluster normal, rec ~0.004  -> NORMAL
                  row(0.5, 3.0),             # cluster normal, rec high    -> MEDIUM
                  row(5.0, 0.0),             # cluster anomaly, rec low (f0^2/63=0.4) -> MEDIUM
                  row(5.0, 3.0)])            # both                        -> HIGH
    out = scorer.score(X)
    assert [o["severity"] for o in out] == ["NORMAL", "MEDIUM", "MEDIUM", "HIGH"]
    assert [o["is_anomaly"] for o in out] == [False, True, True, True]
    assert {"anomaly_score", "is_anomaly", "threshold", "severity", "cluster_anomaly", "reconstruction_anomaly"} <= set(out[0])
    assert out[3]["threshold"] == 1.0


def test_calibrate_target_fpr_brings_or_rule_to_target_on_val_normal(tmp_path):
    import json
    rng = np.random.default_rng(0)
    det = _FlagDet()
    scorer = HybridAnomalyScorer(_ZeroAE(63), det, tau_rec=1.0, device="cpu")
    X = rng.normal(0, 1, (4000, 63)).astype(np.float32)          # cluster score = X[:,0]; rec = mean(x^2)
    det.threshold = float(np.percentile(X[:, 0], 95))             # each rule alone at the 95th percentile
    scorer.tau_rec = float(np.percentile((X ** 2).mean(1), 95))
    before = scorer.score_arrays(X)["is_anomaly"].mean()
    scale = scorer.calibrate_target_fpr(X, 0.05)
    after = scorer.score_arrays(X)["is_anomaly"].mean()
    assert before > 0.07 and scale > 1.0                          # the OR of two 5 % rules overshoots
    assert after == pytest.approx(0.05, abs=0.005)
    cfg = json.loads(scorer.save_config(tmp_path).read_text())
    assert cfg["target_fpr"] == 0.05 and cfg["fpr_scale"] == pytest.approx(scale)
    assert cfg["tau_rec"] == pytest.approx(scorer.tau_rec)


# --------------------------------------------------------------------------- #
# Phase 3 runner (tiny synthetic run)
# --------------------------------------------------------------------------- #
def test_run_client_writes_artifacts_and_scorer_roundtrip(synth, tmp_path):
    res = run_client(1, train_cfg=TrainConfig(epochs=6, device="cpu", patience=3), clients_dir=synth.clients_dir,
                     schema_path=synth.schema_path, artifacts_dir=tmp_path)
    d = tmp_path / "client_1"
    for f in ("autoencoder.pt", "model_config.json", "kmeans.joblib", "dbscan.joblib", "hdbscan.joblib", "scorer_config.json"):
        assert (d / f).exists(), f
    assert res["winner"] in config.CLUSTER_DETECTORS and set(res["val_benchmark"]) == set(config.CLUSTER_DETECTORS)
    assert res["hybrid_test"]["hybrid"]["pr_auc"] > 0.8
    assert res["hybrid_val"]["hybrid"]["fpr"] == pytest.approx(config.TARGET_FPR, abs=0.02)
    g = choose_global_winner({"client_1": res})
    assert g["winner"] == res["winner"]
    scorer = HybridAnomalyScorer.load(d, "cpu")
    X, y = ClientData("client_1", synth.clients_dir, synth.schema_path).load("test")
    ev = scorer.evaluate(X, y)
    assert ev["hybrid"]["f1"] == pytest.approx(res["hybrid_test"]["hybrid"]["f1"], abs=1e-6)
