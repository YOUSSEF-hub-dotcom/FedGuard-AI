"""Phase 6 evaluation tests: metrics, reference baselines, and report generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import config
from evaluation.experiments import (build_iid_training_partitions, compare_iid_non_iid,
                                    run_evaluation, train_centralized_reference)
from evaluation.metrics import (communication_cost, detection_metrics, evaluate_client_test_split,
                                macro_average, measure_detector_latency, measure_latency,
                                per_attack_family_metrics, privacy_budget)
from evaluation.reports import write_reports
from models.autoencoder import NetworkAutoencoder, TrainConfig
from models.clustering_base import ClusterAnomalyDetector


def test_detection_metrics_fpr_pr_auc_roc_auc_and_confusion_counts():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float32)
    flags = np.array([False, True, False, True])
    metrics = detection_metrics(y, scores, flags)

    assert metrics["fpr"] == pytest.approx(0.5)
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["pr_auc"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 1, 1, 1)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == pytest.approx(0.5)


def test_per_attack_family_slicing_uses_normal_plus_one_family():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.7, 0.9], dtype=np.float32)
    flags = np.array([False, False, True, True])
    categories = np.array(["Normal", "Normal", "DoS", "DoS"])
    result = per_attack_family_metrics(y, scores, flags, categories)

    assert result["DoS"]["status"] == "ok"
    assert result["DoS"]["n_attack"] == 2
    assert result["DoS"]["n_normal"] == 2
    assert result["DoS"]["recall"] == pytest.approx(1.0)
    assert result["DoS"]["fpr"] == pytest.approx(0.0)
    assert result["DDoS"]["status"] == "no_samples"


def test_latency_measurement_reports_batch_and_per_flow():
    X = np.arange(60, dtype=np.float32).reshape(20, 3)
    latency = measure_latency(lambda batch: np.sum(batch, axis=1), X,
                              batch_size=10, repeats=3, warmup=0)
    assert latency["batch_size"] == 10
    assert latency["latency_ms_per_batch"] >= 0
    assert latency["latency_ms_per_flow"] == pytest.approx(latency["latency_ms_per_batch"] / 10)



def test_test_labels_are_loaded_only_after_prediction(monkeypatch, tmp_path):
    import pandas as pd
    import evaluation.metrics as evaluation_metrics

    schema_path = tmp_path / "feature_schema.json"
    schema_path.write_text(json.dumps({"features": ["f0", "f1"], "n_features": 2}))
    (tmp_path / "client_1").mkdir()
    test_path = tmp_path / "client_1" / "test.parquet"
    test_path.touch()
    prediction_finished = {"value": False}
    calls = []

    def fake_read_parquet(path, columns=None):
        calls.append(tuple(columns or ()))
        if "y" in (columns or ()):
            assert prediction_finished["value"] is True
            return pd.DataFrame({"y": [0, 1], "attack_category": ["Normal", "DoS"]})
        return pd.DataFrame({"f0": [0.1, 0.9], "f1": [0.2, 0.8]})

    monkeypatch.setattr(evaluation_metrics.pd, "read_parquet", fake_read_parquet)

    def predictor(X):
        assert X.dtype == np.float32
        assert X.shape == (2, 2)
        prediction_finished["value"] = True
        return {"scores": np.array([0.1, 0.9]), "predictions": np.array([False, True])}

    result = evaluate_client_test_split("client_1", predictor, clients_dir=tmp_path, schema_path=schema_path)
    assert result["metrics"]["f1"] == pytest.approx(1.0)
    assert calls == [("f0", "f1"), ("y", "attack_category")]


class _LatencyAutoencoder(NetworkAutoencoder):
    def forward(self, x):
        return torch.zeros_like(x)

    def encode(self, x):
        return x[:, :2]


class _LatencyDetector(ClusterAnomalyDetector):
    name = "latency_test"

    def fit(self, Z):
        return self

    def _assign(self, Z):
        return np.zeros(len(Z), dtype=np.int32), np.linalg.norm(Z, axis=1).astype(np.float32)


def test_autoencoder_and_winning_detector_latency_are_reported_separately():
    model = _LatencyAutoencoder(4, hidden_dims=(4,), latent_dim=2, dropout=0.0)
    detector = _LatencyDetector()
    detector.threshold = 1.0
    X = np.ones((20, 4), dtype=np.float32)
    latency = measure_detector_latency(model, detector, X, device="cpu",
                                       batch_size=8, repeats=2, warmup=0)
    assert set(latency) == {"autoencoder", "winning_clustering_detector", "combined"}
    for stage in latency.values():
        assert stage["batch_size"] == 8
        assert stage["latency_ms_per_batch"] >= 0
        assert stage["latency_ms_per_flow"] == pytest.approx(stage["latency_ms_per_batch"] / 8)

def test_macro_average_is_unweighted_and_ignores_nan():
    result = macro_average({
        "client_1": {"f1": 0.2, "pr_auc": float("nan")},
        "client_2": {"f1": 0.8, "pr_auc": 0.6},
    })
    assert result["f1"] == pytest.approx(0.5)
    assert result["pr_auc"] == pytest.approx(0.6)


def test_system_metrics_normalize_communication_and_privacy_budget():
    history = {"rounds": [{"bytes": {"down_fit": 100, "up_fit": 200, "down_eval": 50},
                           "secagg": {"protocol_bytes": 20}}]}
    cost = communication_cost(history)
    assert cost["upload_bytes"] == 200
    assert cost["download_bytes"] == 150
    assert cost["protocol_bytes"] == 20
    assert cost["total_bytes"] == 370
    budget = privacy_budget({"rounds": [{"fit": {"clients": {
        "client_1": {"epsilon": 2.0, "delta": 1e-6},
        "client_2": {"epsilon": 3.0, "delta": 2e-6},
    }}}]})
    assert budget["max_epsilon"] == 3.0
    assert budget["max_delta"] == 2e-6


def test_iid_partition_helper_preserves_sizes_and_rows_without_replacement():
    a = np.arange(30, dtype=np.float32).reshape(10, 3)
    b = np.arange(30, 60, dtype=np.float32).reshape(10, 3)
    iid = build_iid_training_partitions({"client_1": a, "client_2": b}, seed=7)
    assert iid["client_1"].shape == a.shape
    assert iid["client_2"].shape == b.shape
    pooled_before = sorted(map(tuple, np.concatenate([a, b]).tolist()))
    pooled_after = sorted(map(tuple, np.concatenate(list(iid.values())).tolist()))
    assert pooled_after == pooled_before
    assert not np.array_equal(iid["client_1"], a)


def test_iid_non_iid_comparison_helper_reports_macro_delta():
    non_iid = {"client_1": {"metrics": {"f1": 0.5, "pr_auc": 0.6, "fpr": 0.1}}}
    iid = {"client_1": {"metrics": {"f1": 0.7, "pr_auc": 0.8, "fpr": 0.05}}}
    result = compare_iid_non_iid(non_iid, iid)
    assert result["delta_iid_minus_non_iid"]["f1"] == pytest.approx(0.2)
    assert result["delta_iid_minus_non_iid"]["fpr"] == pytest.approx(-0.05)


def test_centralized_reference_trains_on_pooled_normal_arrays_only():
    rng = np.random.default_rng(12)
    train = {f"client_{i}": rng.normal(size=(80, 6)).astype(np.float32) for i in (1, 2)}
    val = {}
    for i in (1, 2):
        Xn = rng.normal(size=(30, 6)).astype(np.float32)
        Xa = (rng.normal(size=(15, 6)) + 4.0).astype(np.float32)
        X = np.concatenate([Xn, Xa])
        y = np.r_[np.zeros(len(Xn), dtype=np.int8), np.ones(len(Xa), dtype=np.int8)]
        val[f"client_{i}"] = (X, y)
    result = train_centralized_reference(
        train, val,
        train_cfg=TrainConfig(epochs=1, batch_size=32, patience=1, device="cpu"),
        device="cpu", detector_names=("kmeans",),
    )
    assert result["n_train"] == 160
    assert result["winner"] == "kmeans"
    assert result["model"].input_dim == 6
    assert np.isfinite(result["val_mse_normal"])
    assert result["scorer"].tau_rec >= 0


def test_reports_always_render_the_five_mandatory_comparison_tables(tmp_path):
    empty = {
        "data_source": "test", "num_clients": 5, "config": {"seed": 42},
        "comparisons": {
            "clustering": {"detectors": {}, "winner": None},
            "training_paradigm": {"rows": {}},
            "aggregation": {"strategies": {}, "trajectories": {}},
            "privacy_utility": {"rows": {}},
            "distribution_sensitivity": {"rows": {}},
        },
    }
    paths = write_reports(empty, tmp_path)
    md = paths["markdown"].read_text(encoding="utf-8")
    doc = json.loads(paths["json"].read_text(encoding="utf-8"))
    for heading in (
        "1. Clustering comparison", "2. Training paradigm", "3. FL aggregation",
        "4. Privacy–utility trade-off", "5. Data distribution sensitivity",
    ):
        assert heading in md
    assert set(doc["comparisons"]) == {
        "clustering", "training_paradigm", "aggregation", "privacy_utility", "distribution_sensitivity"
    }


def test_end_to_end_phase6_on_five_client_synthetic_dataset(tmp_path, monkeypatch):
    """Exercise the complete Phase-6 runner with deterministic synthetic parquet rows.

    The parquet reader is stubbed so this smoke test does not require an optional
    parquet engine; production runs use pandas/pyarrow against the same schemas.
    """
    import pandas as pd

    clients_dir = tmp_path / "clients"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    features = [f"feat_{i}" for i in range(63)]
    schema_path = processed_dir / "feature_schema.json"
    schema_path.write_text(json.dumps({"features": features, "n_features": 63,
                                      "dtype": "float32", "label_column": "Label",
                                      "row_id_column": "row_id"}))
    parquet_frames = {}
    for index, (client_id, family) in enumerate(config.CLIENT_ATTACKS.items()):
        client_dir = clients_dir / client_id
        client_dir.mkdir(parents=True)
        client_rng = np.random.default_rng(100 + index)
        mu = client_rng.normal(0, 0.2, 63).astype(np.float32)
        shift = (client_rng.choice([-1, 1], 63) * client_rng.uniform(3, 5, 63)).astype(np.float32)
        for split, n_normal, n_attack in (("train", 120, 0), ("val", 60, 30), ("test", 60, 30)):
            X_normal = (client_rng.normal(size=(n_normal, 63)) + mu).astype(np.float32)
            y = np.zeros(n_normal, dtype=np.int8)
            categories = np.array(["Normal"] * n_normal)
            if n_attack:
                X_attack = (client_rng.normal(size=(n_attack, 63)) + mu + shift).astype(np.float32)
                X = np.vstack([X_normal, X_attack])
                y = np.r_[y, np.ones(n_attack, dtype=np.int8)]
                categories = np.r_[categories, np.array([family] * n_attack)]
            else:
                X = X_normal
            frame = pd.DataFrame(X, columns=features)
            frame.insert(0, config.ROW_ID_COL, np.arange(len(frame), dtype=np.int32))
            frame[config.Y_COL] = y
            frame[config.ATTACK_CAT_COL] = categories
            path = client_dir / f"{split}.parquet"
            path.touch()
            parquet_frames[str(path)] = frame

    def fake_read_parquet(path, columns=None, **kwargs):
        frame = parquet_frames[str(path)]
        return frame[list(columns)].copy() if columns is not None else frame.copy()

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    eval_dir, artifacts_dir, fed_dir = tmp_path / "evaluation", tmp_path / "models", tmp_path / "federated"
    detector_kwargs = {
        "dbscan": {"min_samples": 4, "max_fit_samples": 100},
        "hdbscan": {"min_cluster_size": 10, "min_samples": 4, "max_fit_samples": 100},
        "kmeans": {"n_clusters": 3, "max_fit_samples": 100},
    }
    result = run_evaluation(
        clients_dir=clients_dir, schema_path=schema_path,
        eval_dir=eval_dir, artifacts_dir=artifacts_dir, fed_dir=fed_dir,
        epochs=1, rounds=1, local_epochs=1, batch_size=32,
        max_train_rows=64, device="cpu", seed=42,
        reference_fl=True, run_dp=False, detector_kwargs=detector_kwargs,
        data_source="five-client synthetic test fixture",
    )
    md = (eval_dir / "final_evaluation_report.md").read_text(encoding="utf-8")
    all_json = json.loads((eval_dir / "all_experiments.json").read_text(encoding="utf-8"))
    assert set(result["per_client_test"]) == set(config.CLIENT_ATTACKS)
    assert set(result["comparisons"]) == {
        "clustering", "training_paradigm", "aggregation", "privacy_utility", "distribution_sensitivity"
    }
    assert all(result["comparisons"]["clustering"]["detectors"][n] for n in config.CLUSTER_DETECTORS)
    assert result["comparisons"]["training_paradigm"]["rows"]["centralized_reference"]["status"] == "available"
    assert result["comparisons"]["aggregation"]["strategies"]["fedavg"]["status"] == "available"
    assert result["comparisons"]["privacy_utility"]["rows"]["dp_sigma_0_8"]["status"] == "skipped_by_request"
    assert all(heading in md for heading in (
        "1. Clustering comparison", "2. Training paradigm", "3. FL aggregation",
        "4. Privacy–utility trade-off", "5. Data distribution sensitivity",
    ))
    assert len(all_json["per_attack_family"]) == 5
    assert (artifacts_dir / "global_clustering_choice.json").exists()
    assert (fed_dir / "global_autoencoder.pt").exists()

