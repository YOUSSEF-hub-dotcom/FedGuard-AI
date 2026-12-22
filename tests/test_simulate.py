"""Replay demo: scenario building, raw-flow lookup, metric parsing and an end-to-end run against the API."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import config
from monitoring import simulate as sim

NAMES = [f"f{i}" for i in range(4)]


def _pool(n, shift=0.0, attack_share=0.2, seed=0):
    rng = np.random.default_rng(seed)
    attack = rng.random(n) < attack_share
    X = rng.normal(shift, 1, (n, 4)) + attack[:, None] * 5
    return X, attack


def test_build_phases_shapes_attack_share_and_determinism():
    own, other = _pool(1000, 0.0, seed=1), _pool(1000, 3.0, seed=2)
    a = sim.build_phases(own, other, 400, attack_share=0.25, seed=7)
    b = sim.build_phases(own, other, 400, attack_share=0.25, seed=7)
    assert set(a) == set(sim.PHASES) and all(v.shape == (400, 4) for v in a.values())
    np.testing.assert_array_equal(a["attack"], b["attack"])
    assert (a["baseline"].mean() < 1.0) and (a["other_site"].mean() > 2.0)           # other site is shifted
    assert (a["attack"] > 3.0).mean() > (a["baseline"] > 3.0).mean()                  # attack phase has attack flows


def test_pools_smaller_than_requested_are_resampled():
    tiny = (np.zeros((5, 4)), np.array([False, False, False, True, True]))
    phases = sim.build_phases(tiny, tiny, 50)
    assert all(v.shape == (50, 4) for v in phases.values())


def test_load_raw_flows_looks_rows_up_by_row_id(tmp_path):
    cleaned = pd.DataFrame({config.ROW_ID_COL: np.arange(20), **{n: np.arange(20) * (i + 1.0) for i, n in enumerate(NAMES)}})
    cleaned.to_parquet(tmp_path / "cleaned.parquet")
    for client, ids in (("client_1", [3, 7, 11]), ("client_2", [7, 19])):
        d = tmp_path / client
        d.mkdir()
        pd.DataFrame({config.ROW_ID_COL: ids, config.Y_COL: [0, 1, 0][:len(ids)]}).to_parquet(d / "test.parquet")
    out = sim.load_raw_flows(tmp_path, tmp_path / "cleaned.parquet", ["client_1", "client_2"], NAMES)
    raw, attack = out["client_1"]
    np.testing.assert_array_equal(raw[:, 0], [3, 7, 11]); np.testing.assert_array_equal(raw[:, 3], [12, 28, 44])
    assert attack.tolist() == [False, True, False] and out["client_2"][0][:, 0].tolist() == [7, 19]
    (tmp_path / "client_3").mkdir()
    pd.DataFrame({config.ROW_ID_COL: [999], config.Y_COL: [0]}).to_parquet(tmp_path / "client_3" / "test.parquet")
    with pytest.raises(KeyError):
        sim.load_raw_flows(tmp_path, tmp_path / "cleaned.parquet", ["client_3"], NAMES)


def test_parse_metrics_reads_one_clients_gauges():
    pytest.importorskip("prometheus_client")
    from monitoring.runtime import RuntimeMonitor
    m = RuntimeMonitor(NAMES, "/nonexistent", window=1000, min_window=100)
    rng = np.random.default_rng(0)
    for client, rate in (("client_1", 0.1), ("client_2", 0.5)):
        flagged = rng.random(300) < rate
        m.observe(client, rng.normal(size=(300, 4)), {"is_anomaly": flagged, "severity": np.where(flagged, "HIGH", "NORMAL"),
                                                     "hybrid_score": rng.random(300)}, 1.0)
    got = sim.parse_metrics(m.render().decode(), "client_1")
    assert got["flag_rate"] == pytest.approx(0.1, abs=0.05) and got["window_flows"] == 300 and got["target"] == pytest.approx(0.05)
    assert got["psi_max"] is None                                                     # no reference -> no PSI


def test_render_handles_missing_psi():
    rows = [{"phase": "baseline", "flows": 100, "flagged_share_sent": 0.05, "flag_rate": 0.05, "psi_max": None,
             "features_drifted": None, "score_p95": 1.2, "target": 0.05}]
    text = sim.render(rows, "client_1")
    assert "baseline" in text and "n/a" in text and "0.050" in text


def test_run_demo_end_to_end_against_the_api():
    pytest.importorskip("prometheus_client")
    from fastapi.testclient import TestClient
    from backend.main import create_app
    from backend.services.inference_service import AlertStore, InferenceService
    rng = np.random.default_rng(0)
    phases = {"baseline": rng.normal(size=(500, 63)), "attack": rng.normal(5, 1, size=(500, 63))}
    with TestClient(create_app(InferenceService(device="cpu", alerts=AlertStore(maxlen=50)))) as client:
        rows = sim.run_demo(client.post, client.get, "client_1", phases, batch_size=250)
        bad = lambda *a, **k: type("R", (), {"status_code": 500, "text": "x"})()
        with pytest.raises(RuntimeError):
            sim.run_demo(bad, client.get, "client_1", phases)
    assert [r["phase"] for r in rows] == ["baseline", "attack"] and rows[0]["flows"] == 500
    assert rows[0]["window_flows"] == 500 and rows[1]["window_flows"] == 1000
    assert all(0.0 <= r["flag_rate"] <= 1.0 for r in rows) and rows[0]["target"] == pytest.approx(0.05)
