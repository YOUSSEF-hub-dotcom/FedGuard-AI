"""Phase 4 tests: Flower client, FedProx proximal term, strategies, 2-round 5-client simulation, experiment runner."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.common import ndarrays_to_parameters
from flwr.server.client_manager import SimpleClientManager
from flwr.server.strategy import FedAvg, FedProx

import config
from federated.client import FedGuardFlowerClient
from federated.common import get_parameters, initial_parameters, local_train, parameter_nbytes, set_parameters
from federated.run_fl_experiments import run_experiments
from federated.server import build_strategy
from federated.simulation import InProcessClientProxy, run_simulation
from models.autoencoder import NetworkAutoencoder, TrainConfig, proximal_term
from models.train_local_baseline import choose_global_winner, run_client, write_reports


@pytest.fixture()
def client(synth):
    return FedGuardFlowerClient(3, clients_dir=synth.clients_dir, schema_path=synth.schema_path, device="cpu", batch_size=128)


# --------------------------------------------------------------------------- #
# Parameters / client
# --------------------------------------------------------------------------- #
def test_parameter_roundtrip(client):
    p = client.get_parameters({})
    assert all(isinstance(a, np.ndarray) and a.dtype == np.float32 for a in p)
    assert len(p) == len(NetworkAutoencoder(63).state_dict())
    new = [a + 1.0 for a in p]
    client.set_parameters(new)
    for a, b in zip(client.get_parameters({}), new):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        client.set_parameters(p[:-1])
    x = np.random.default_rng(0).normal(size=(8, 63)).astype(np.float32)
    m2 = NetworkAutoencoder(63).eval(); set_parameters(m2, new); client.model.eval()
    torch.testing.assert_close(m2(torch.from_numpy(x)), client.model(torch.from_numpy(x).to(client.device)))


def test_fit_and_evaluate_contract(client):
    p0 = initial_parameters(63)
    params, n, metrics = client.fit(p0, {"local_epochs": 1, "server_round": 1})
    assert n == len(client.data.X_train) == 600
    assert np.isfinite(metrics["train_loss"]) and metrics["proximal_mu"] == 0.0
    assert any(not np.allclose(a, b) for a, b in zip(p0, params))                 # weights actually moved
    loss, n_eval, m = client.evaluate(params, {})
    assert np.isfinite(loss) and n_eval == 300 and loss == pytest.approx(m["val_mse_normal"])
    assert {"val_auc", "val_f1", "val_pr_auc", "val_fpr"} <= set(m)
    assert m["val_auc"] > 0.9                                                      # synthetic attacks are separable


def test_client_reads_only_its_own_partition(synth, monkeypatch):
    seen = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda path, *a, **k: (seen.append(Path(path)), real(path, *a, **k))[1])
    c = FedGuardFlowerClient(4, clients_dir=synth.clients_dir, schema_path=synth.schema_path, device="cpu")
    c.fit(initial_parameters(63), {"local_epochs": 1}); c.evaluate(c.get_parameters({}), {})
    assert seen and all("client_4" in p.parts for p in seen)


# --------------------------------------------------------------------------- #
# FedProx proximal term
# --------------------------------------------------------------------------- #
def test_proximal_loss_calculation():
    m = NetworkAutoencoder(63)
    g = [p.detach().clone() for p in m.parameters()]
    assert float(proximal_term(m, g, 0.1)) == 0.0                                  # w == w_global
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.5)
    expected = 0.5 * 0.1 * sum(p.numel() * 0.25 for p in m.parameters())           # (mu/2) * sum ||0.5||^2
    assert float(proximal_term(m, g, 0.1)) == pytest.approx(expected, rel=1e-5)
    assert float(proximal_term(m, g, 0.2)) == pytest.approx(2 * expected, rel=1e-5)


def test_fedprox_mu_pulls_weights_toward_global(client):
    p0 = initial_parameters(63)
    X = client.data.X_train

    def drift(mu):
        m = NetworkAutoencoder(63); set_parameters(m, p0)
        local_train(m, X, epochs=3, batch_size=128, lr=1e-2, proximal_mu=mu, device=torch.device("cpu"), seed=0)
        return sum(float(np.sum((a - b) ** 2)) for a, b in zip(get_parameters(m), p0))

    assert drift(50.0) < drift(0.0)                                                # strong mu => less client drift


def test_fit_applies_mu_only_when_configured(client):
    p0 = initial_parameters(63)
    _, _, m0 = client.fit(p0, {"local_epochs": 1})
    _, _, m1 = client.fit(p0, {"local_epochs": 1, "proximal_mu": 0.1})
    assert m0["proximal_mu"] == 0.0 and m1["proximal_mu"] == 0.1


# --------------------------------------------------------------------------- #
# Strategies
# --------------------------------------------------------------------------- #
def test_strategy_builders():
    a, p = build_strategy("fedavg", 63), build_strategy("fedprox", 63, mu=0.1)
    assert isinstance(a, FedAvg) and not isinstance(a, FedProx) and isinstance(p, FedProx) and p.proximal_mu == 0.1
    for s in (a, p):
        assert s.min_fit_clients == s.min_evaluate_clients == s.min_available_clients == 5
    with pytest.raises(ValueError):
        build_strategy("fedprox", 63, mu=0.0)
    with pytest.raises(ValueError):
        build_strategy("scaffold", 63)
    # the FedProx server ships mu in the fit config; FedAvg does not
    cm = SimpleClientManager()
    for i in range(1, 6):
        class _P(InProcessClientProxy):                           # lightweight stub: no data needed for config checks
            def __init__(self, cid): self.cid = cid
        cm.register(_P(f"client_{i}"))
    params = ndarrays_to_parameters(initial_parameters(63))
    assert all(ins.config["proximal_mu"] == 0.1 for _, ins in p.configure_fit(1, params, cm))
    assert all("proximal_mu" not in ins.config for _, ins in a.configure_fit(1, params, cm))


def test_identical_initialisation_across_strategies():
    a, b = build_strategy("fedavg", 63), build_strategy("fedprox", 63)
    for x, y in zip(initial_parameters(63), initial_parameters(63)):
        np.testing.assert_array_equal(x, y)
    assert a.initial_parameters.tensors == b.initial_parameters.tensors


# --------------------------------------------------------------------------- #
# 2-round simulated FL smoke test across 5 clients
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["fedavg", "fedprox"])
def test_two_round_simulation_smoke(synth, tmp_path, strategy):
    hist_path, model_path = tmp_path / f"fl_history_{strategy}.json", tmp_path / "g" / "global_autoencoder.pt"
    out = run_simulation(strategy, rounds=2, local_epochs=1, mu=0.05, clients_dir=synth.clients_dir, schema_path=synth.schema_path,
                         device="cpu", history_path=hist_path, model_path=model_path)
    h = json.loads(hist_path.read_text())
    assert h["strategy"] == strategy and len(h["rounds"]) == 2
    r1, r2 = h["rounds"]
    assert len(r1["fit"]["clients"]) == len(r1["evaluate"]["clients"]) == 5 and r1["fit"]["num_failures"] == 0
    assert set(r1["fit"]["clients"]) == set(config.CLIENT_ATTACKS)
    assert all(np.isfinite(r["evaluate"]["loss"]) for r in h["rounds"])
    assert r2["evaluate"]["loss"] < r1["evaluate"]["loss"]                          # global MSE converges
    assert {"val_auc", "val_f1"} <= set(r1["evaluate"]["metrics"])
    per_round = parameter_nbytes(initial_parameters(63))
    assert r1["bytes"]["down_fit"] == r1["bytes"]["up_fit"] == r1["bytes"]["down_eval"] > 5 * per_round * 0.99
    assert h["communication_bytes"]["total"] == sum(sum(r["bytes"].values()) for r in h["rounds"])
    mu = {c["proximal_mu"] for c in r1["fit"]["clients"].values()}
    assert mu == ({0.05} if strategy == "fedprox" else {0.0})
    assert model_path.exists() and (model_path.parent / "model_config.json").exists()
    assert len(out["parameters"]) == len(initial_parameters(63))


# --------------------------------------------------------------------------- #
# Phase 4 experiment runner: Local vs FedAvg vs FedProx
# --------------------------------------------------------------------------- #
def test_experiment_runner_end_to_end(synth, tmp_path):
    art, ev, fed = tmp_path / "art", tmp_path / "eval", tmp_path / "fed"
    clients = {}
    for i in range(1, 6):
        r = run_client(i, train_cfg=TrainConfig(epochs=4, device="cpu"), clients_dir=synth.clients_dir,
                       schema_path=synth.schema_path, artifacts_dir=art)
        clients[r["client"]] = r
    g = choose_global_winner(clients)
    write_reports({"config": {}, "clients": clients, "global": g}, ev, art)
    assert (ev / "local_baseline_results.json").exists() and (ev / "clustering_comparison.md").exists()

    res = run_experiments(rounds=2, local_epochs=1, mu=0.05, device="cpu", clients_dir=synth.clients_dir, schema_path=synth.schema_path,
                          artifacts_dir=art, eval_dir=ev, fed_dir=fed)
    assert res["detector_used"] == g["winner"]                                       # Phase-3 winner is carried forward
    assert set(res["settings"]) == {"local", "fedavg", "fedprox"}
    for s in res["settings"].values():
        assert set(s) == set(config.CLIENT_ATTACKS)
        assert all(0 <= v["test"]["hybrid"]["f1"] <= 1 for v in s.values())
    report = (ev / "fl_comparison_report.md").read_text()
    for token in ("local", "fedavg", "fedprox", "F1", "PR-AUC", "FPR", "MSE convergence"):
        assert token in report
    assert (ev / "fl_history_fedavg.json").exists() and (ev / "fl_history_fedprox.json").exists()
    assert (fed / "global_autoencoder.pt").exists()
