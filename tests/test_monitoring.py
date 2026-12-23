"""Drift (PSI), Prometheus runtime monitor and the /metrics endpoint."""
from __future__ import annotations

import json

import numpy as np
import pytest

from monitoring import drift

NAMES = [f"f{i}" for i in range(6)]


def _data(n=4000, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 6))
    X[:, 0] = np.where(rng.random(n) < 0.8, 0.0, rng.lognormal(1, 1, n))        # zero-inflated feature
    X[:, 1] += shift
    return X


def test_psi_is_small_for_the_same_distribution_and_large_for_a_shift():
    ref = drift.build_reference(_data(seed=0), NAMES)
    same = drift.drift_scores(ref, _data(seed=1), NAMES)
    shifted = drift.drift_scores(ref, _data(seed=1, shift=1.5), NAMES)
    assert max(same.values()) < 0.05
    assert shifted["f1"] > drift.PSI_SIGNIFICANT and shifted["f2"] < 0.05
    s = drift.summarise_drift(shifted)
    assert s["top"][0]["feature"] == "f1" and s["n_significant"] == 1 and s["psi_max"] == pytest.approx(shifted["f1"])


def test_zero_inflated_feature_merges_duplicate_quantile_edges():
    ref = drift.build_reference(_data(), NAMES, bins=10)
    assert len(ref["features"]["f0"]["edges"]) < len(ref["features"]["f1"]["edges"]) == 9
    for entry in ref["features"].values():
        assert sum(entry["expected"]) == pytest.approx(1.0) and len(entry["expected"]) == len(entry["edges"]) + 1
    # the same zero-inflated distribution must not look drifted just because edges collapsed
    assert drift.feature_psi(ref["features"]["f0"], _data(seed=3)[:, 0]) < 0.05


def _discrete(n=5000, seed=0):
    """Count-like features whose values sit exactly on quantile edges (like Total Fwd Packets)."""
    rng = np.random.default_rng(seed)
    X = np.log1p(rng.geometric(0.5, size=(n, 6)).astype(np.float64))        # skewed: the lowest atom holds ~50 % of the flows
    X[:, 5] = np.where(rng.random(n) < 0.8, 0.0, X[:, 5])
    return X


def test_psi_is_robust_to_last_bit_float_noise_on_discrete_features():
    ref = drift.build_reference(_discrete(seed=0), NAMES)
    X = _discrete(seed=1)
    jitter = np.random.default_rng(2).choice([-1.0, 0.0, 1.0], size=X.shape) * 1.2e-7        # cross-platform log1p noise
    noisy = X * (1 + jitter)
    assert max(drift.drift_scores(ref, X, NAMES).values()) < 0.05
    assert max(drift.drift_scores(ref, noisy, NAMES).values()) < 0.05                       # the regression this guards
    # what the pre-fix exact comparison did with the very same data: at least one feature blows past the 0.25 threshold
    def exact_psi(j):
        entry = ref["features"][NAMES[j]]
        got = np.bincount(np.searchsorted(entry["edges"], noisy[:, j], side="right"), minlength=len(entry["expected"])) / len(noisy)
        a, b = np.clip(got, 1e-4, None), np.clip(entry["expected"], 1e-4, None)
        return float(np.sum((a - b) * np.log(a / b)))
    assert max(exact_psi(j) for j in range(5)) > 0.25


def test_near_duplicate_edges_are_merged_and_real_drift_is_still_detected():
    X = _discrete(seed=0)
    X[:, 2] = np.where(np.arange(len(X)) % 2 == 0, 1.0, 1.0 + 3e-6)                         # two atoms 3e-6 apart
    ref = drift.build_reference(X, NAMES)
    edges = np.array(ref["features"]["f2"]["edges"])
    assert (np.diff(edges) > 2 * drift.EDGE_TOL).all()
    shifted = _discrete(seed=3) + 0.8                                                       # a genuine shift
    assert max(drift.drift_scores(ref, shifted, NAMES).values()) > drift.PSI_SIGNIFICANT


def test_reference_validation_and_roundtrip(tmp_path):
    with pytest.raises(ValueError):
        drift.build_reference(np.zeros((5, 6)), NAMES)
    with pytest.raises(ValueError):
        drift.build_reference(_data(), NAMES[:3])
    ref = drift.build_reference(_data(), NAMES)
    path = drift.save_reference(ref, tmp_path / "c1" / drift.REFERENCE_NAME)
    assert drift.load_reference(path) == json.loads(path.read_text())
    assert drift.load_reference(tmp_path / "missing.json") is None
    with pytest.raises(ValueError):
        drift.drift_scores(ref, np.zeros((10, 4)), NAMES)


def test_build_reference_cli_from_client_parquet(tmp_path):
    import pandas as pd
    from monitoring.build_reference import main
    clients = tmp_path / "clients" / "client_1"
    clients.mkdir(parents=True)
    names = [f"feature_{i}" for i in range(63)]
    pd.DataFrame(np.random.default_rng(0).normal(size=(2000, 63)), columns=names).to_parquet(clients / "train.parquet")
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"features": names, "n_features": 63}))
    out = tmp_path / "artifacts"
    assert main(["--clients-dir", str(tmp_path / "clients"), "--artifacts-dir", str(out), "--schema", str(schema), "--clients", "client_1"]) == 0
    ref = drift.load_reference(out / "client_1" / drift.REFERENCE_NAME)
    assert set(ref["features"]) == set(names) and ref["n_reference"] == 2000


# --------------------------------------------------------------------------- #
# Runtime monitor (needs prometheus_client)
# --------------------------------------------------------------------------- #
def _output(n, flag_fraction=0.05, seed=0):
    rng = np.random.default_rng(seed)
    flagged = rng.random(n) < flag_fraction
    return {"is_anomaly": flagged, "severity": np.where(flagged, "MEDIUM", "NORMAL").astype(object),
            "hybrid_score": rng.random(n) + flagged}


def _metric(text: str, name: str, **labels) -> float:
    for line in text.splitlines():
        if line.startswith(name + "{") or line.startswith(name + " "):
            if all(f'{k}="{v}"' in line for k, v in labels.items()):
                return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name}{labels} not found")


@pytest.fixture()
def monitor(tmp_path):
    pytest.importorskip("prometheus_client")
    from monitoring.runtime import RuntimeMonitor
    ref_dir = tmp_path / "client_1"
    drift.save_reference(drift.build_reference(_data(seed=0), NAMES), ref_dir / drift.REFERENCE_NAME)
    return RuntimeMonitor(NAMES, tmp_path, window=1000, min_window=400)


def test_counters_gauges_and_window(monitor):
    for seed in range(3):
        monitor.observe("client_1", _data(300, seed=seed), _output(300, 0.10, seed), latency_ms=12.0)
    text = monitor.render().decode()
    assert _metric(text, "fedguard_flows_scored_total", client="client_1") == 900
    assert _metric(text, "fedguard_flows_flagged_total", client="client_1", severity="MEDIUM") > 0
    assert _metric(text, "fedguard_target_flag_rate") == pytest.approx(0.05)
    assert _metric(text, "fedguard_flag_rate", client="client_1") == pytest.approx(0.10, abs=0.04)
    assert _metric(text, "fedguard_window_flows", client="client_1") == 900
    assert _metric(text, "fedguard_predict_latency_seconds_count") == 3
    monitor.record_error("client")
    assert _metric(monitor.render().decode(), "fedguard_predict_errors_total", kind="client") == 1


def test_window_is_bounded(monitor):
    for seed in range(8):
        monitor.observe("client_1", _data(300, seed=seed), _output(300, seed=seed), latency_ms=1.0)
    assert _metric(monitor.render().decode(), "fedguard_window_flows", client="client_1") <= 1000 + 300


def test_drift_gauges_react_to_a_shifted_window(monitor):
    for seed in range(2):                                           # 600 in-distribution flows
        monitor.observe("client_1", _data(300, seed=10 + seed), _output(300, seed=seed), 1.0)
    text = monitor.render().decode()
    assert _metric(text, "fedguard_drift_reference_loaded", client="client_1") == 1
    assert _metric(text, "fedguard_feature_psi_max", client="client_1") < 0.1
    for seed in range(4):                                           # then the environment changes
        monitor.observe("client_1", _data(300, seed=20 + seed, shift=2.0), _output(300, 0.4, seed), 1.0)
    text = monitor.render().decode()
    assert _metric(text, "fedguard_feature_psi_max", client="client_1") > drift.PSI_SIGNIFICANT
    assert _metric(text, "fedguard_features_drifted", client="client_1") >= 1
    assert _metric(text, "fedguard_feature_psi", client="client_1", feature="f1") > drift.PSI_SIGNIFICANT
    assert _metric(text, "fedguard_flag_rate", client="client_1") > 0.2


def test_missing_reference_disables_drift_but_not_counters(tmp_path):
    pytest.importorskip("prometheus_client")
    from monitoring.runtime import RuntimeMonitor
    m = RuntimeMonitor(NAMES, tmp_path, window=1000, min_window=100)
    m.observe("client_2", _data(300), _output(300), 1.0)
    text = m.render().decode()
    assert _metric(text, "fedguard_drift_reference_loaded", client="client_2") == 0
    assert "fedguard_feature_psi_max{" not in text and _metric(text, "fedguard_flows_scored_total", client="client_2") == 300


# --------------------------------------------------------------------------- #
# API integration
# --------------------------------------------------------------------------- #
def test_metrics_endpoint_counts_predictions_and_errors(monkeypatch):
    pytest.importorskip("prometheus_client")
    from fastapi.testclient import TestClient
    from backend.main import create_app
    from backend.services.inference_service import AlertStore, InferenceService
    service = InferenceService(device="cpu", alerts=AlertStore(maxlen=50))
    real_predict = service.predict
    with TestClient(create_app(service)) as client:
        flows = np.zeros((4, 63), np.float32).tolist()
        assert client.post("/api/v1/predict", json={"client_id": 1, "flows": flows}).status_code == 200
        monkeypatch.setattr(service, "predict", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad batch")))
        assert client.post("/api/v1/predict", json={"client_id": 1, "flows": flows}).status_code == 422
        monkeypatch.setattr(service, "predict", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        assert client.post("/api/v1/predict", json={"client_id": 1, "flows": flows}).status_code == 500
        monkeypatch.setattr(service, "predict", real_predict)
        text = client.get("/metrics").text
    assert _metric(text, "fedguard_flows_scored_total", client="client_1") == 4
    assert _metric(text, "fedguard_predict_errors_total", kind="client") == 1
    assert _metric(text, "fedguard_predict_errors_total", kind="server") == 1
    assert _metric(text, "fedguard_predict_latency_seconds_count") == 1
    assert "fedguard_target_flag_rate" in text


def test_monitoring_can_be_disabled_and_never_breaks_inference(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.main import create_app
    from backend.services.inference_service import AlertStore, InferenceService
    monkeypatch.setenv("FEDGUARD_MONITORING", "0")
    with TestClient(create_app(InferenceService(device="cpu", alerts=AlertStore(maxlen=10)))) as client:
        assert client.get("/metrics").status_code == 404
        assert client.post("/api/v1/predict", json={"client_id": 1, "flows": np.zeros((2, 63), np.float32).tolist()}).status_code == 200
    monkeypatch.delenv("FEDGUARD_MONITORING")

    class Boom:
        def observe(self, *a, **k):
            raise RuntimeError("monitor bug")
        def record_error(self, kind):
            pass
        def render(self):
            return b""
        content_type = "text/plain"

    service = InferenceService(device="cpu", alerts=AlertStore(maxlen=10))
    app = create_app(service)
    service.monitor = Boom()
    with TestClient(app) as client:                                   # a broken monitor must not fail the request
        assert client.post("/api/v1/predict", json={"client_id": 1, "flows": np.zeros((2, 63), np.float32).tolist()}).status_code == 200
