"""Single-process FL simulation.

Two engines, same strategies/clients/logging:

* ``inprocess`` (default, no Ray needed): the REAL ``flwr.server.Server`` round loop and REAL strategy objects,
  driven through in-memory ``ClientProxy`` objects that call each ``FedGuardFlowerClient`` directly.
* ``ray``: ``flwr.simulation.start_simulation`` (needs ``pip install "flwr[simulation]==1.13.1"``).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

import config
from federated.client import FedGuardFlowerClient
from federated.server import build_strategy, save_global_model
from flwr.common import (EvaluateIns, EvaluateRes, FitIns, FitRes, GetParametersIns, GetParametersRes,
                         GetPropertiesIns, GetPropertiesRes, ReconnectIns, DisconnectRes)
from flwr.server import Server, ServerConfig
from flwr.server.client_manager import SimpleClientManager
from flwr.server.client_proxy import ClientProxy
from models.data import n_features as schema_n_features

logger = logging.getLogger("fedguard.simulation")


class InProcessClientProxy(ClientProxy):
    """Server-side handle that executes a Flower ``Client`` in the same process."""

    def __init__(self, cid: str, client_factory: Callable[[], FedGuardFlowerClient]):
        super().__init__(cid)
        self._np_client = client_factory()
        self._client = self._np_client.to_client()

    def get_properties(self, ins: GetPropertiesIns, timeout, group_id) -> GetPropertiesRes:
        return self._client.get_properties(ins)

    def get_parameters(self, ins: GetParametersIns, timeout, group_id) -> GetParametersRes:
        return self._client.get_parameters(ins)

    def fit(self, ins: FitIns, timeout, group_id) -> FitRes:
        return self._client.fit(ins)

    def evaluate(self, ins: EvaluateIns, timeout, group_id) -> EvaluateRes:
        return self._client.evaluate(ins)

    def reconnect(self, ins: ReconnectIns, timeout, group_id) -> DisconnectRes:
        return DisconnectRes(reason="")


def run_simulation(strategy_name: str, *, rounds: int = config.FL_ROUNDS, local_epochs: int = config.FL_LOCAL_EPOCHS,
                   mu: float = config.FL_PROXIMAL_MU, lr: float = config.AE_LR, batch_size: int = config.AE_BATCH_SIZE,
                   engine: str = "inprocess", clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                   device: Optional[str] = None, max_train_rows: Optional[int] = None,
                   history_path: Optional[Path] = None, model_path: Optional[Path] = None,
                   seed: int = config.RANDOM_SEED, num_clients: int = config.NUM_CLIENTS,
                   dp=None, secagg=None, available_client_ids: Optional[List[int]] = None,
                   min_fit_clients: Optional[int] = None, min_evaluate_clients: Optional[int] = None,
                   min_available_clients: Optional[int] = None) -> Dict:
    """Run ``rounds`` of FL. Returns ``{"history": <recorder dict>, "parameters": [ndarray], "strategy": ...}``.

    Phase 5 hooks: ``dp`` (``privacy.differential_privacy.DPConfig``) -> Opacus DP-SGD on every client; ``secagg``
    (``privacy.secure_aggregation.SecAggConfig`` with ``enabled=True``) -> the real Flower SecAgg+ workflow (engine
    ``inprocess`` only). On the Ray engine secure aggregation is unavailable: the run continues in plaintext and the
    result carries an explicit ``secagg_audit`` fallback record (``active=False``).
    """
    secagg_audit = None
    if secagg is not None and secagg.enabled:
        if engine == "inprocess":
            from privacy.secure_aggregation import run_secagg_simulation
            return run_secagg_simulation(strategy_name, rounds=rounds, local_epochs=local_epochs, mu=mu, lr=lr, batch_size=batch_size,
                                         clients_dir=clients_dir, schema_path=schema_path, device=device, max_train_rows=max_train_rows,
                                         history_path=history_path, model_path=model_path, seed=seed, num_clients=num_clients,
                                         secagg=secagg, dp=dp)
        from privacy.secure_aggregation import fallback_audit_record
        secagg_audit = fallback_audit_record(secagg, num_clients, f"engine '{engine}' uses Flower's legacy simulation, which has no SecAgg+ support").to_dict()
    if dp is not None and dp.enabled and engine != "inprocess":
        raise ValueError("DP needs persistent clients to compose epsilon across rounds: use engine='inprocess'")
    nf = schema_n_features(schema_path)
    available_ids = list(available_client_ids) if available_client_ids is not None else list(range(1, num_clients + 1))
    if len(set(available_ids)) != len(available_ids) or any(i < 1 or i > num_clients for i in available_ids):
        raise ValueError("available_client_ids must be unique IDs in 1..num_clients")
    min_fit = num_clients if min_fit_clients is None else int(min_fit_clients)
    min_eval = num_clients if min_evaluate_clients is None else int(min_evaluate_clients)
    min_available = num_clients if min_available_clients is None else int(min_available_clients)
    if min(min_fit, min_eval, min_available) < 1 or max(min_fit, min_eval, min_available) > len(available_ids):
        raise ValueError("min_fit/evaluate/available clients must be >=1 and no greater than registered clients")
    strategy = build_strategy(strategy_name, nf, mu=mu, local_epochs=local_epochs, lr=lr, batch_size=batch_size,
                              rounds=rounds, num_clients=num_clients, seed=seed, dp=dp,
                              min_fit_clients=min_fit, min_evaluate_clients=min_eval, min_available_clients=min_available)
    make = lambda i: FedGuardFlowerClient(i, clients_dir=clients_dir, schema_path=schema_path, device=device,
                                          max_train_rows=max_train_rows, batch_size=batch_size, lr=lr, seed=seed, dp_policy=dp)
    if engine == "inprocess":
        cm = SimpleClientManager()
        for i in available_ids:
            cm.register(InProcessClientProxy(f"client_{i}", lambda i=i: make(i)))
        Server(client_manager=cm, strategy=strategy).fit(num_rounds=rounds, timeout=None)
    elif engine == "ray":
        if available_ids != list(range(1, num_clients + 1)):
            raise ValueError("available_client_ids dropout simulation is supported only by the in-process engine")
        import flwr as fl
        fl.simulation.start_simulation(
            client_fn=lambda cid: make(int(cid) + 1).to_client(), num_clients=num_clients,
            config=ServerConfig(num_rounds=rounds), strategy=strategy,
            client_resources={"num_cpus": 1, "num_gpus": 0.0})
    else:
        raise ValueError("engine must be 'inprocess' or 'ray'")
    if history_path:
        strategy.recorder.save(history_path)
    if model_path:
        save_global_model(strategy, nf, model_path)
    out = {"history": strategy.recorder.to_dict(), "parameters": strategy.latest_parameters, "strategy": strategy_name}
    if secagg_audit:
        out["secagg_audit"] = secagg_audit
    return out
