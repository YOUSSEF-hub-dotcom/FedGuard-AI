"""Phase 5 tests: TLS, Opacus DP (+ FedProx), Flower SecAgg+, and the privacy audit."""
from __future__ import annotations

import datetime as dt
import json
import socket
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from flwr.common import ndarrays_to_parameters

import config
from federated.client import FedGuardFlowerClient
from federated.common import get_parameters, initial_parameters, set_parameters
from federated.server import build_strategy
from models.autoencoder import NetworkAutoencoder
from privacy import audit
from privacy import encryption as enc
from privacy.differential_privacy import (DPConfig, DifferentialPrivacyManager, ProximalAdamW, independent_epsilon, max_allowed_delta,
                                          resolve_delta, write_privacy_report)
from privacy.secure_aggregation import SecAggConfig, fallback_audit_record, run_secagg_simulation

CPU = torch.device("cpu")


# =========================================================================== #
# 1. TLS
# =========================================================================== #
@pytest.fixture(scope="module")
def certs(tmp_path_factory):
    d = tmp_path_factory.mktemp("certs")
    enc.generate_tls_materials(d, key_bits=2048)
    return d


def test_tls_generation_and_validation(certs):
    p = enc.tls_paths(certs)
    assert p.ca_cert.name == "ca.crt" and p.server_cert.name == "server.crt" and p.server_key.name == "server.key"
    assert all(f.exists() for f in (p.ca_cert, p.server_cert, p.server_key))
    assert not (certs / "ca.key").exists()                                   # CA private key is discarded by default
    rep = enc.validate_tls_materials(certs)
    assert rep.ok, rep.failed()
    assert {"ca_is_ca", "server_signed_by_ca", "key_matches_certificate", "server_in_validity_window", "san_matches_host",
            "server_auth_eku", "sha2_signature"} <= set(rep.checks)
    assert rep.details["san"]["ip"] == ["127.0.0.1", "::1"] and rep.details["san"]["dns"] == ["localhost"]
    with pytest.raises(FileExistsError):
        enc.generate_tls_materials(certs)
    enc.generate_tls_materials(certs, overwrite=True, key_bits=2048, keep_ca_key=True)   # rotation
    assert (certs / "ca.key").exists()
    enc.generate_tls_materials(certs, overwrite=True, key_bits=2048)


def test_tls_validation_detects_problems(certs, tmp_path):
    assert "san_matches_host" in enc.validate_tls_materials(certs, host="evil.example.com").failed()
    future = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=config.TLS_VALID_DAYS + 30)
    assert {"server_in_validity_window", "ca_in_validity_window"} <= set(enc.validate_tls_materials(certs, now=future).failed())
    soon = dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=config.TLS_VALID_DAYS - 2)
    assert enc.validate_tls_materials(certs, now=soon).failed() == ["not_expiring_soon"]
    other = enc.generate_tls_materials(tmp_path / "other", key_bits=2048)       # mismatched key + foreign CA
    mix = tmp_path / "mix"
    mix.mkdir()
    (mix / "ca.crt").write_bytes(other.ca_cert.read_bytes())
    (mix / "server.crt").write_bytes(enc.tls_paths(certs).server_cert.read_bytes())
    (mix / "server.key").write_bytes(other.server_key.read_bytes())
    assert {"server_signed_by_ca", "key_matches_certificate"} <= set(enc.validate_tls_materials(mix).failed())
    assert enc.validate_tls_materials(tmp_path / "nothing").checks == {"files_exist": False}
    # ensure_* regenerates broken materials
    fixed = enc.ensure_tls_materials(mix, key_bits=2048)
    assert enc.validate_tls_materials(mix).ok and fixed.ca_cert.parent == mix


def test_flower_tls_credentials_and_handshake(certs):
    ca, cert, key = enc.load_server_credentials(certs)                          # tuple accepted by flwr start_server(certificates=)
    assert ca.startswith(b"-----BEGIN CERTIFICATE") and cert.startswith(b"-----BEGIN CERTIFICATE") and b"PRIVATE KEY" in key
    assert enc.load_client_root_certificates(certs) == ca                        # clients get the public CA only
    with pytest.raises(FileNotFoundError):
        enc.load_server_credentials(certs / "missing")
    hs = enc.grpc_tls_handshake_check(certs)
    assert hs == {"tls_roundtrip": True, "plaintext_client_rejected": True, "untrusted_ca_rejected": True}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_flower_round_over_tls(certs, synth):
    """A real Flower server (TLS credentials) + 2 client PROCESSES (root_certificates) complete a round over gRPC."""
    import subprocess
    import sys
    import flwr as fl
    n_clients, port = 2, _free_port()
    strat = build_strategy("fedavg", synth.n_features, rounds=1, local_epochs=1, batch_size=128, num_clients=n_clients)
    errors = []

    def serve():
        try:
            fl.server.start_server(server_address=f"127.0.0.1:{port}", config=fl.server.ServerConfig(num_rounds=1), strategy=strat,
                                   certificates=enc.load_server_credentials(certs))
        except Exception as e:                                                   # pragma: no cover
            errors.append(e)

    client_code = """
import sys, flwr as fl
from pathlib import Path
from federated.client import FedGuardFlowerClient
from privacy.encryption import load_client_root_certificates
cid, port, clients, schema, certs = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
c = FedGuardFlowerClient(cid, clients_dir=Path(clients), schema_path=Path(schema), device="cpu", batch_size=128)
fl.client.start_client(server_address="localhost:" + port, client=c.to_client(), root_certificates=load_client_root_certificates(certs))
"""
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    procs = [subprocess.Popen([sys.executable, "-c", client_code, str(i), str(port), str(synth.clients_dir), str(synth.schema_path), str(certs)],
                              cwd=str(config.BASE_DIR), env={**__import__("os").environ, "PYTHONPATH": str(config.BASE_DIR)},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for i in (1, 2)]
    outs = [p.communicate(timeout=180)[0].decode() for p in procs]
    th.join(timeout=60)
    assert not errors, errors
    assert [p.returncode for p in procs] == [0, 0], outs
    h = strat.recorder.to_dict()
    assert len(h["rounds"]) == 1 and len(h["rounds"][0]["fit"]["clients"]) == n_clients and h["rounds"][0]["fit"]["num_failures"] == 0


# =========================================================================== #
# 2. Differential privacy (Opacus)
# =========================================================================== #
def test_delta_policy():
    d, adj = resolve_delta(290_032, 1e-5)                    # the real partition: 1e-5 > 1/N -> must be tightened
    assert adj and d < max_allowed_delta(290_032) < 1e-5
    d, adj = resolve_delta(600, 1e-5)
    assert not adj and d == 1e-5 < max_allowed_delta(600)
    for bad in (0.0, 1.0, -1e-3):
        with pytest.raises(ValueError):
            resolve_delta(100, bad)
    with pytest.raises(ValueError):
        DPConfig(enabled=True, noise_multiplier=0.0).validate()


def test_opacus_attaches_to_autoencoder_adamw():
    from opacus import GradSampleModule
    from opacus.optimizers import DPOptimizer
    from torch.utils.data import DataLoader, TensorDataset
    model = NetworkAutoencoder(63)
    assert DifferentialPrivacyManager.validate_model(model) == []                # no BatchNorm -> Opacus compatible
    assert DifferentialPrivacyManager.ensure_compatible(model.train()) is model
    bn = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4)).train()
    assert DifferentialPrivacyManager.validate_model(bn)                          # BatchNorm is flagged ...
    fixed = DifferentialPrivacyManager.ensure_compatible(bn)                      # ... and ModuleValidator.fix repairs it
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in fixed.modules())

    mgr = DifferentialPrivacyManager(DPConfig(enabled=True))
    X = torch.randn(256, 63)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gs, dpo, dpl = mgr.make_private(model, opt, DataLoader(TensorDataset(X), batch_size=64))
    assert isinstance(gs, GradSampleModule) and isinstance(dpo, DPOptimizer) and isinstance(dpo.original_optimizer, torch.optim.AdamW)
    assert type(mgr.accountant).__name__ == "RDPAccountant"
    assert dpo.noise_multiplier == 1.0 and dpo.max_grad_norm == 1.0
    with pytest.raises(ValueError):
        mgr.make_private(NetworkAutoencoder(63), opt, DataLoader(TensorDataset(X)), noise_multiplier=0.0)


def test_gradient_clipping_and_calibrated_noise():
    r = audit.check_dp_mechanics(sigma=1.3, max_grad_norm=0.5, seed=7)
    assert r["passed"], r["detail"]
    assert r["max_raw_per_sample_norm"] > 0.5                                    # clipping was actually active
    assert r["clipped_sum_norm"] <= r["clipped_sum_bound"] * (1 + 1e-4)
    assert r["noise_std_measured"] == pytest.approx(1.3 * 0.5, rel=0.05)         # N(0, (sigma*C)^2)
    assert r["loss_finite"]


@pytest.fixture()
def X_small():
    return np.random.default_rng(0).normal(size=(600, 63)).astype(np.float32)


def test_dp_training_accounting_over_simulated_rounds(X_small):
    mgr = DifferentialPrivacyManager(DPConfig(enabled=True), client_id="t", seed=3)
    assert mgr.epsilon() == 0.0
    model = NetworkAutoencoder(63)
    set_parameters(model, initial_parameters(63))
    eps = []
    for rnd in (1, 2, 3):
        model.eval()                                                             # FL clients are in eval mode after evaluate()
        m = mgr.train_round(model, X_small, epochs=2, batch_size=128, lr=1e-3, device=CPU, seed=rnd, server_round=rnd)
        assert np.isfinite(m["train_loss"]) and m["epsilon"] > 0 and m["delta"] < max_allowed_delta(600)
        eps.append(m["epsilon"])
    assert eps[0] < eps[1] < eps[2]                                              # composes across rounds
    assert mgr.history() == [(1.0, 0.2, 30)] and mgr.total_steps() == 30         # 3 rounds x 2 epochs x 5 steps
    assert len(mgr.epoch_records) == 6 and mgr.epoch_records[-1]["epsilon"] == pytest.approx(eps[-1])
    assert eps[-1] == pytest.approx(independent_epsilon(mgr.history(), m["delta"]), rel=1e-9)
    assert not any(hasattr(p, "grad_sample") for p in model.parameters())        # no Opacus residue on the client model
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # more noise => smaller epsilon for the same training
    quiet = DifferentialPrivacyManager(DPConfig(enabled=True, noise_multiplier=2.0), seed=3)
    m2 = NetworkAutoencoder(63)
    e2 = quiet.train_round(m2, X_small, epochs=2, batch_size=128, lr=1e-3, device=CPU, seed=1, server_round=1)["epsilon"]
    assert e2 < eps[0]


def test_fedprox_proximal_term_survives_dp(X_small):
    p0 = initial_parameters(63)

    def drift(mu):
        m = NetworkAutoencoder(63)
        set_parameters(m, p0)
        DifferentialPrivacyManager(DPConfig(enabled=True), seed=1).train_round(m, X_small, epochs=3, batch_size=128, lr=1e-2,
                                                                              proximal_mu=mu, device=CPU, seed=5, server_round=1)
        return sum(float(np.sum((a - b) ** 2)) for a, b in zip(get_parameters(m), p0))

    assert drift(50.0) < 0.1 * drift(0.0)             # strong mu pins the weights to w_global even with clipped+noised gradients
    # ProximalAdamW with mu == 0 is plain AdamW
    a, b = NetworkAutoencoder(63), NetworkAutoencoder(63)
    set_parameters(b, get_parameters(a))
    x = torch.randn(16, 63)
    torch.manual_seed(0)
    for model, opt in ((a, ProximalAdamW(a.parameters(), lr=1e-3, weight_decay=1e-5)),
                       (b, torch.optim.AdamW(b.parameters(), lr=1e-3, weight_decay=1e-5))):
        torch.manual_seed(0)
        model.train()
        opt.zero_grad()
        torch.mean((model(x) - x) ** 2).backward()
        opt.step()
    for pa, pb in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(pa, pb)


def test_client_policy_is_a_floor_the_server_cannot_weaken():
    mgr = DifferentialPrivacyManager(DPConfig(enabled=True, noise_multiplier=1.0, target_delta=1e-5))
    eff, _ = mgr.resolve_config({"dp_enabled": False, "noise_multiplier": 0.01, "delta": 0.5}, n_train=600)
    assert eff.enabled and eff.noise_multiplier == 1.0 and eff.target_delta == 1e-5          # cannot disable or weaken
    eff, _ = mgr.resolve_config({"dp_enabled": True, "noise_multiplier": 3.0, "max_grad_norm": 0.5}, n_train=600)
    assert eff.noise_multiplier == 3.0 and eff.max_grad_norm == 0.5                          # can strengthen
    off = DifferentialPrivacyManager(DPConfig(enabled=False))
    assert not off.resolve_config({}, n_train=600)[0].enabled
    with pytest.raises(RuntimeError):
        off.train_round(NetworkAutoencoder(63), np.zeros((10, 63), np.float32), epochs=1, batch_size=4, lr=1e-3, device=CPU)
    eff, adjusted = mgr.resolve_config({}, n_train=290_032)
    assert adjusted and eff.target_delta < max_allowed_delta(290_032)


def test_flower_client_dp_trigger_and_non_dp_unchanged(synth):
    c = FedGuardFlowerClient(2, clients_dir=synth.clients_dir, schema_path=synth.schema_path, device="cpu", batch_size=128)
    p0 = initial_parameters(63)
    _, n, m_plain = c.fit(p0, {"local_epochs": 1, "server_round": 1})                         # no dp keys -> exactly the Phase-4 contract
    assert set(m_plain) == {"train_loss", "proximal_mu"} and c.dp is None
    dp_cfg = {"local_epochs": 1, "server_round": 1, "proximal_mu": 0.05, **DPConfig(enabled=True).to_fit_config()}
    params, n, m = c.fit(p0, dp_cfg)
    assert n == 600 and np.isfinite(m["train_loss"]) and m["proximal_mu"] == 0.05             # FedProx + DP together
    assert m["epsilon"] > 0 and m["delta"] < 1 / 600 and m["noise_multiplier"] == 1.0         # contract: {"epsilon", "delta"} in fit metrics
    assert all(a.dtype == np.float32 for a in params)
    _, _, m2 = c.fit(params, {**dp_cfg, "server_round": 2})
    assert m2["epsilon"] > m["epsilon"]                                                       # accountant persists across rounds
    c.evaluate(params, {})                                                                    # eval after DP training still works


def test_dp_ledger_persistence_and_contract_report(tmp_path, X_small):
    led = tmp_path / "ledger.json"
    a = DifferentialPrivacyManager(DPConfig(enabled=True), client_id="client_1", ledger_path=led)
    a.train_round(NetworkAutoencoder(63), X_small, epochs=1, batch_size=128, lr=1e-3, device=CPU, server_round=1)
    b = DifferentialPrivacyManager(DPConfig(enabled=True), client_id="client_1", ledger_path=led)   # "restarted" client process
    assert b.epsilon() == pytest.approx(a.epsilon()) and b.total_steps() == a.total_steps()
    b.train_round(NetworkAutoencoder(63), X_small, epochs=1, batch_size=128, lr=1e-3, device=CPU, server_round=2)
    rows = b.contract_rows()
    assert [r["round"] for r in rows] == [1, 2] and rows[1]["epsilon"] > rows[0]["epsilon"]
    out = write_privacy_report({"client_1": rows}, tmp_path / "privacy_report.json")
    assert json.loads(out.read_text()) == {"client_1": [{"round": r["round"], "epsilon": r["epsilon"], "delta": r["delta"]} for r in rows]}


# =========================================================================== #
# 3. Secure aggregation (real Flower SecAgg+ workflow, in-process driver)
# =========================================================================== #
@pytest.fixture(scope="module")
def secagg_run(synth):
    """3 rounds of FedProx + SecAgg+ + Opacus DP over the 5 synthetic clients, with audit capture switched on."""
    return run_secagg_simulation("fedprox", rounds=3, local_epochs=1, mu=0.05, batch_size=128, clients_dir=synth.clients_dir,
                                 schema_path=synth.schema_path, device="cpu", secagg=SecAggConfig(enabled=True, max_weight=1000.0),
                                 dp=DPConfig(enabled=True), record_plaintext=True, capture_masked=True)


def test_secagg_config_validation_and_resolution():
    cfg = SecAggConfig()
    assert cfg.resolved(5)["num_shares"] == 5 and cfg.resolved(5)["reconstruction_threshold"] == 3
    assert cfg.resolved(5)["max_colluders_tolerated"] == 2
    cfg.validate(5, max_examples=290_032)                                          # real partition fits max_weight
    with pytest.raises(ValueError, match="max_weight"):
        SecAggConfig(max_weight=1000.0).validate(5, max_examples=290_032)
    with pytest.raises(ValueError):
        cfg.validate(2)
    with pytest.raises(ValueError):
        SecAggConfig(num_shares=5, reconstruction_threshold=7).validate(5)
    with pytest.raises(ValueError, match="overflow"):
        SecAggConfig(quantization_range=2 ** 31).validate(5)
    with pytest.raises(ValueError):
        SecAggConfig(modulus_range=3 * 2 ** 20 + 5).validate(5)
    assert SecAggConfig(num_shares=1.0, reconstruction_threshold=0.6).resolved(5)["reconstruction_threshold"] == 3
    from privacy.secure_aggregation import build_secagg_workflow
    wf = build_secagg_workflow(SecAggConfig())
    assert (wf.num_shares, wf.reconstruction_threshold, wf.clipping_range) == (5, 3, 8.0)


def test_fallback_audit_record_is_explicit():
    rec = fallback_audit_record(SecAggConfig(), 5, "legacy engine").to_dict()
    assert rec["active"] is False and rec["mode"] == "fallback_plaintext_aggregation" and rec["reason"] == "legacy engine"
    assert rec["parameters"]["num_shares"] == 5 and rec["parameters"]["reconstruction_threshold"] == 3
    assert rec["parameters"]["clipping_range"] == 8.0 and "NO secure aggregation" in rec["limitations"][0]


def test_secagg_aggregate_equals_plain_fedavg_and_server_never_sees_updates(secagg_run):
    out = secagg_run
    rec = out["secagg_audit"]
    assert rec["active"] and rec["mode"] == "flower_secaggplus_workflow" and rec["measured"]["wire"]["errors"] == 0
    assert out["wire"]["plaintext_parameter_records_uploaded_in_fit"] == 0 and out["wire"]["fit_uploads"] == 15
    for rnd in (1, 2, 3):                                           # server's aggregate == example-weighted mean of true updates
        ups = [out["plaintext_updates"][(rnd, n)] for n in out["node_ids"]]
        tot = sum(n for _, n in ups)
        exp = [sum(p[i].astype(np.float64) * n for p, n in ups) / tot for i in range(len(ups[0][0]))]
        assert max(float(np.abs(a - b).max()) for a, b in zip(exp, out["aggregates"][rnd])) < 1e-3
    for (rnd, nid), arrays in out["masked_vectors"].items():        # what the server received is mask-dominated noise
        flat = np.concatenate([a.ravel() for a in arrays[1:]]).astype(np.float64)
        true = np.concatenate([p.ravel() for p in out["plaintext_updates"][(rnd, nid)][0]])
        assert abs(np.corrcoef(flat, true)[0, 1]) < 0.1
        assert abs(flat.mean() / 2 ** 32 - 0.5) < 0.02 and flat.min() >= 0 and flat.max() < 2 ** 32
    h = out["history"]
    assert len(h["rounds"]) == 3 and set(h["rounds"][0]["fit"]["clients"]) == set(config.CLIENT_ATTACKS)   # node ids mapped to client_i
    assert h["rounds"][2]["evaluate"]["loss"] < h["rounds"][0]["evaluate"]["loss"]                         # still converges
    assert all(a.dtype == np.float32 for a in out["parameters"])
    assert h["rounds"][0]["bytes"]["up_fit"] == h["rounds"][0]["secagg"]["masked_upload_bytes"] > 0


def test_secagg_composes_with_dp_and_fedprox(secagg_run):
    h = secagg_run["history"]
    assert h["strategy"] == "fedprox" and h["config"]["dp"]["dp_enabled"] is True
    fit = h["rounds"][0]["fit"]["clients"]["client_3"]
    assert fit["proximal_mu"] == 0.05 and fit["epsilon"] > 0 and fit["num_examples"] == 600
    eps = [r["fit"]["clients"]["client_3"]["epsilon"] for r in h["rounds"]]
    assert eps == sorted(eps) and eps[0] < eps[-1]


def test_run_simulation_routes_secagg_and_guards_dp(synth):
    from federated.simulation import run_simulation
    out = run_simulation("fedavg", rounds=1, local_epochs=1, batch_size=128, clients_dir=synth.clients_dir, schema_path=synth.schema_path,
                         device="cpu", secagg=SecAggConfig(enabled=True, max_weight=1000.0))
    assert out["secagg_audit"]["active"] and len(out["history"]["rounds"]) == 1
    plain = run_simulation("fedavg", rounds=1, local_epochs=1, batch_size=128, clients_dir=synth.clients_dir, schema_path=synth.schema_path,
                           device="cpu")                                                      # default path unchanged
    assert "secagg_audit" not in plain and len(plain["history"]["rounds"]) == 1
    with pytest.raises(ValueError, match="inprocess"):
        run_simulation("fedavg", rounds=1, engine="ray", dp=DPConfig(enabled=True))


def test_legacy_server_refuses_plaintext_when_secagg_requested():
    from federated.server import main
    with pytest.raises(SystemExit, match="Secure aggregation"):
        main(["--secagg"])


def test_secagg_rejects_weight_exceeding_max_weight(synth):
    with pytest.raises(ValueError, match="max_weight"):
        run_secagg_simulation("fedavg", rounds=1, clients_dir=synth.clients_dir, schema_path=synth.schema_path, device="cpu",
                              secagg=SecAggConfig(enabled=True, max_weight=100.0))


# =========================================================================== #
# 4. Privacy leakage audit
# =========================================================================== #
@pytest.fixture(scope="module")
def shapes():
    return [p.shape for p in initial_parameters(63)]


def test_transmitted_payloads_are_weights_only(secagg_run, shapes):
    r = audit.check_payload_leakage(secagg_run, shapes)
    assert r["passed"], r["detail"]
    labels = [p["label"] for p in r["payloads"]]
    assert any("global model" in l for l in labels) and sum("masked" in l for l in labels) == 5 and sum("plaintext" in l for l in labels) == 5
    for p in r["payloads"]:
        assert p["raw_row_matches"] == 0 and p["forbidden_tokens_found"] == [] and p["elements"] <= p["model_elements"] + 1
        assert p["elements"] < 600 * 63                                   # cannot even contain the training set
    assert r["metrics"]["passed"] and set(r["metrics"]["keys"]) <= audit.ALLOWED_FIT_METRICS


def test_leakage_audit_has_teeth(secagg_run, shapes):
    """Negative controls: the audit must FAIL when a payload does carry raw flows / extra data."""
    c = secagg_run["clients"]["client_1"]
    feats, X = c.data.features, c.data.X_train
    good = ndarrays_to_parameters(initial_parameters(63))
    assert audit.audit_parameters_payload(good, model_shapes=shapes, raw_rows=X, feature_names=feats)["passed"]
    smuggled = ndarrays_to_parameters(initial_parameters(63) + [X[:5].copy()])                   # raw rows appended to the update
    r = audit.audit_parameters_payload(smuggled, model_shapes=shapes, raw_rows=X, feature_names=feats)
    assert not r["passed"] and r["raw_row_matches"] == 5 and not r["shapes_match_model"]
    leaky = [a.copy() for a in initial_parameters(63)]
    leaky[0] = np.concatenate([leaky[0], X[:2]], axis=0)                                          # raw rows hidden inside a layer
    assert not audit.audit_parameters_payload(ndarrays_to_parameters(leaky), model_shapes=shapes, raw_rows=X, feature_names=feats)["passed"]
    f64 = ndarrays_to_parameters([a.astype(np.float64) for a in initial_parameters(63)])
    assert not audit.audit_parameters_payload(f64, model_shapes=shapes, raw_rows=X, feature_names=feats)["passed"]
    hist = json.loads(json.dumps(secagg_run["history"]))
    hist["rounds"][0]["fit"]["clients"]["client_1"]["Flow ID"] = 1.0
    assert not audit.audit_fit_metrics(hist)["passed"]


def test_dp_accounting_audit(secagg_run):
    r = audit.check_dp_accounting(secagg_run)
    assert r["passed"], r
    for cid, v in r["per_client"].items():
        assert v["ok"] and v["final_epsilon"] > 0 and v["delta"] < 1 / v["n_train"]
        assert v["final_epsilon"] == pytest.approx(v["independent_epsilon"], rel=1e-6)
        assert v["epsilon_by_round"] == sorted(v["epsilon_by_round"]) and len(v["epsilon_by_round"]) == 3
    assert not audit.check_dp_accounting(secagg_run, epsilon_budget=0.5)["passed"]               # budget exceeded -> flagged
    c = secagg_run["clients"]["client_1"]
    saved = c.dp.round_records[-1]["delta"]
    c.dp.round_records[-1]["delta"] = 0.5                                                          # delta >= 1/N must be caught
    try:
        assert not audit.check_dp_accounting(secagg_run)["passed"]
    finally:
        c.dp.round_records[-1]["delta"] = saved


def test_full_audit_and_report_outputs(secagg_run, shapes, certs, tmp_path):
    doc = audit.run_audit(secagg_run, model_shapes=shapes, certs_dir=certs)
    assert doc["all_passed"], {k: v["detail"] for k, v in doc["checks"].items() if not v["passed"]}
    assert set(doc["checks"]) == {"payload_leakage", "tls", "secure_aggregation", "dp_mechanics", "dp_accounting"}
    paths = audit.write_outputs(doc, tmp_path)
    assert paths["metrics"].name == "privacy_metrics.json" and paths["report"].name == "privacy_evaluation_report.md"
    loaded = json.loads(paths["metrics"].read_text())
    assert loaded["all_passed"] is True and loaded["checks"]["secure_aggregation"]["audit_record"]["parameters"]["num_shares"] == 5
    md = paths["report"].read_text()
    for token in ("ALL CHECKS PASSED", "num_shares", "reconstruction_threshold", "clipping_range", "final epsilon", "Caveats", "client_1"):
        assert token in md


def test_runner_end_to_end_synthetic(tmp_path):
    from privacy.run_privacy_checks import run_checks
    doc = run_checks(rounds=2, synthetic=True, device="cpu", local_epochs=1, certs_dir=tmp_path / "certs", eval_dir=tmp_path / "eval",
                     artifacts_dir=tmp_path / "art")
    assert doc["all_passed"]
    rep = json.loads((tmp_path / "art" / "privacy_report.json").read_text())                      # docs/CONTRACTS.md section 4 format
    assert set(rep) == set(config.CLIENT_ATTACKS)
    assert all(set(r) == {"round", "epsilon", "delta"} and r["epsilon"] > 0 for rows in rep.values() for r in rows)
    assert (tmp_path / "eval" / "privacy_metrics.json").exists() and (tmp_path / "eval" / "privacy_evaluation_report.md").exists()
