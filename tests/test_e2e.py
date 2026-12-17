"""Phase 7-8 API, dashboard and integration tests."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import config
from backend.main import create_app
from backend.services.inference_service import AlertStore, InferenceService


@pytest.fixture()
def api_client(tmp_path):
    alerts = AlertStore(maxlen=50)
    service = InferenceService(device="cpu", alerts=alerts)
    app = create_app(service)
    with TestClient(app) as client:
        yield client


def test_health_and_all_dashboard_read_endpoints(api_client):
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is False

    clients = api_client.get("/api/v1/clients/status")
    assert clients.status_code == 200
    body = clients.json()
    assert body["num_clients"] == 5
    assert [row["client_id"] for row in body["clients"]] == [f"client_{i}" for i in range(1, 6)]
    assert body["clients"][0]["attack_profile"] == "DoS"

    federated = api_client.get("/api/v1/federated/progress")
    assert federated.status_code == 200
    assert set(federated.json()["strategies"]) == {"fedavg", "fedprox"}

    privacy = api_client.get("/api/v1/privacy/status")
    assert privacy.status_code == 200
    assert {"tls", "secure_aggregation", "differential_privacy"} <= set(privacy.json())

    evaluation = api_client.get("/api/v1/evaluation/summary")
    assert evaluation.status_code == 200
    assert evaluation.json()["num_clients"] == 5
    assert "comparisons" in evaluation.json()


def test_predict_valid_63_feature_batch_and_alert_ring_buffer(api_client):
    flows = np.zeros((3, 63), dtype=np.float32).tolist()
    response = api_client.post("/api/v1/predict", json={"client_id": 1, "flows": flows})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["client_id"] == "client_1"
    assert body["total_flows"] == 3
    assert len(body["predictions"]) == 3
    assert body["artifact_mode"] in {"trained", "global_fallback", "seeded_demo", "partial_fallback"}
    assert {"reconstruction_error", "cluster_label", "cluster_anomaly_score", "combined_score",
            "is_anomaly", "severity"} <= set(body["predictions"][0])
    assert body["severity_counts"]["NORMAL"] + body["severity_counts"]["MEDIUM"] + body["severity_counts"]["HIGH"] == 3
    assert body["latency_ms"] >= 0

    alerts = api_client.get("/api/v1/alerts?limit=10")
    assert alerts.status_code == 200
    assert alerts.json()["count"] == 3
    assert len(alerts.json()["alerts"]) == 3

    # Health reports the client model after its first lazy load.
    assert "client_1" in api_client.get("/health").json()["loaded_clients"]


def test_test_sample_replay_uses_backend_fallback_when_parquet_is_absent(api_client):
    response = api_client.post("/api/v1/predict", json={
        "client_id": "client_2", "use_test_sample": True, "sample_size": 12,
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_flows"] == 12
    assert body["traffic_source"] in {"client_test_parquet", "synthetic_demo"}


def test_simulated_live_replay_yields_bounded_feature_batches(tmp_path):
    service = InferenceService(device="cpu", clients_dir=tmp_path / "clients",
                               artifacts_dir=tmp_path / "models", fed_artifacts_dir=tmp_path / "federated",
                               evaluation_dir=tmp_path / "evaluation")
    batches = list(service.iter_test_batches(3, batch_size=10, max_batches=2))
    assert len(batches) == 2
    for matrix, source in batches:
        assert matrix.shape == (10, 63)
        assert matrix.dtype == np.float32
        assert np.isfinite(matrix).all()
        assert source == "synthetic_demo"


def test_backend_test_replay_requests_feature_columns_only(monkeypatch, tmp_path):
    import backend.services.inference_service as inference_module

    features = [f"feature_{index}" for index in range(63)]
    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text(json.dumps({"features": features, "n_features": 63}), encoding="utf-8")
    client_dir = tmp_path / "clients" / "client_1"
    client_dir.mkdir(parents=True)
    parquet = client_dir / "test.parquet"
    parquet.touch()
    observed = {}

    def feature_only_reader(path, columns=None):
        observed["columns"] = list(columns or [])
        return pd.DataFrame(np.zeros((4, 63), dtype=np.float32), columns=features)

    monkeypatch.setattr(inference_module.pd, "read_parquet", feature_only_reader)
    service = InferenceService(device="cpu", clients_dir=tmp_path / "clients",
                               schema_path=schema_path, artifacts_dir=tmp_path / "models",
                               fed_artifacts_dir=tmp_path / "federated", evaluation_dir=tmp_path / "evaluation")
    _client_id, sample, source = service.load_test_sample(1, 3)
    assert source == "client_test_parquet"
    assert sample.shape == (3, 63)
    assert observed["columns"] == features
    assert "y" not in observed["columns"] and "attack_category" not in observed["columns"]


def test_malformed_feature_dimension_returns_422(api_client):
    response = api_client.post("/api/v1/predict", json={
        "client_id": 1, "flows": [[0.0] * 62],
    })
    assert response.status_code == 422


def test_original_score_contract_rejects_missing_or_extra_features(api_client):
    schema = json.loads((config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME).read_text(encoding="utf-8"))
    features = schema["features"]
    valid_flow = {name: 0.0 for name in features}
    response = api_client.post("/score", json={"client_id": "client_1", "flows": [valid_flow]})
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"results", "model_version"}
    assert len(response.json()["results"]) == 1

    missing = dict(valid_flow)
    missing.pop(features[0])
    bad = api_client.post("/score", json={"client_id": "client_1", "flows": [missing]})
    assert bad.status_code == 422

    extra = dict(valid_flow, unexpected_feature=1.0)
    bad = api_client.post("/score", json={"client_id": "client_1", "flows": [extra]})
    assert bad.status_code == 422


def test_dashboard_module_import_and_helpers():
    dashboard = importlib.import_module("dashboard.app")
    frame = dashboard.normalize_predictions({"predictions": [
        {"flow_index": 0, "reconstruction_error": 0.2, "cluster_anomaly_score": 1.2,
         "combined_score": 2.0, "severity": "HIGH", "is_anomaly": True},
    ]})
    assert len(frame) == 1 and frame.iloc[0]["severity"] == "HIGH"
    empty = dashboard.normalize_alerts({"alerts": []})
    assert "client_id" in empty.columns
    assert dashboard.convergence_frame({"strategies": {}}, "loss").empty
    assert dashboard.comparison_frame({"training_paradigm": {"rows": {}}}, "training_paradigm").empty


def _write_fl_client(root: Path, client_id: int, features: list[str]) -> None:
    rng = np.random.default_rng(100 + client_id)
    client_dir = root / f"client_{client_id}"
    client_dir.mkdir(parents=True, exist_ok=True)
    normal_train = rng.normal(0.0, 0.2, size=(32, len(features))).astype(np.float32)
    train = pd.DataFrame(normal_train, columns=features)
    train.insert(0, "row_id", np.arange(len(train), dtype=np.int32))
    train["y"] = np.zeros(len(train), dtype=np.int8)
    train["attack_category"] = "Normal"
    train.to_parquet(client_dir / "train.parquet", index=False)

    for split in ("val", "test"):
        normal = rng.normal(0.0, 0.2, size=(20, len(features))).astype(np.float32)
        attack = rng.normal(3.0 + client_id * 0.1, 0.2, size=(6, len(features))).astype(np.float32)
        X = np.vstack([normal, attack])
        y = np.asarray([0] * len(normal) + [1] * len(attack), dtype=np.int8)
        cat = np.asarray(["Normal"] * len(normal) + [config.CLIENT_ATTACKS[f"client_{client_id}"]] * len(attack))
        frame = pd.DataFrame(X, columns=features)
        frame.insert(0, "row_id", np.arange(len(frame), dtype=np.int32))
        frame["y"] = y
        frame["attack_category"] = cat
        frame.to_parquet(client_dir / f"{split}.parquet", index=False)


def test_flower_completes_round_with_one_of_five_clients_unavailable(tmp_path):
    """Exercise real Flower strategy/server loop with min_fit=min_available=4."""
    pytest.importorskip("flwr")
    pytest.importorskip("pyarrow")
    from federated.simulation import run_simulation

    features = [f"feature_{index}" for index in range(63)]
    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text(json.dumps({"features": features, "n_features": 63, "dtype": "float32"}),
                           encoding="utf-8")
    clients_dir = tmp_path / "clients"
    clients_dir.mkdir()
    for client_id in range(1, 5):  # client_5 is unavailable for this simulated round
        _write_fl_client(clients_dir, client_id, features)

    result = run_simulation(
        "fedavg", rounds=1, local_epochs=1, batch_size=8, max_train_rows=24,
        clients_dir=clients_dir, schema_path=schema_path, device="cpu", num_clients=5,
        available_client_ids=[1, 2, 3, 4], min_fit_clients=4,
        min_evaluate_clients=4, min_available_clients=4,
    )
    assert len(result["history"]["rounds"]) == 1
    round_one = result["history"]["rounds"][0]
    assert len(round_one["fit"]["clients"]) == 4
    assert len(round_one["evaluate"]["clients"]) == 4
    assert round_one["fit"]["num_failures"] == 0
    assert round_one["evaluate"]["num_failures"] == 0
