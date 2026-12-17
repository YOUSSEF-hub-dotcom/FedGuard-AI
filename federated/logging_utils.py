"""Round-level logging for Flower strategies: per-client metrics + communication payload bytes."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from flwr.common import Parameters, parameters_to_ndarrays


def _nbytes(p: Parameters) -> int:
    return int(sum(len(t) for t in p.tensors))


class RoundRecorder:
    """Collects everything that goes in ``evaluation/fl_history_{strategy}.json``."""

    def __init__(self, strategy: str, run_config: Optional[dict] = None):
        self.strategy, self.run_config, self.rounds = strategy, run_config or {}, {}
        self.t0 = time.time()

    def _r(self, n: int) -> dict:
        return self.rounds.setdefault(n, {"round": n, "fit": {}, "evaluate": {}, "bytes": {
            "down_fit": 0, "up_fit": 0, "down_eval": 0}, "elapsed_s": None})

    def to_dict(self) -> dict:
        rounds = [self.rounds[k] for k in sorted(self.rounds)]
        tot = {k: int(sum(r["bytes"][k] for r in rounds)) for k in ("down_fit", "up_fit", "down_eval")}
        tot["total"] = int(sum(tot.values()))
        return {"strategy": self.strategy, "config": self.run_config, "rounds": rounds, "communication_bytes": tot}

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=float))
        return path


class LoggingMixin:
    """Put FIRST in the MRO: ``class X(LoggingMixin, FedAvg)``. Records and delegates."""

    def __init__(self, *args, recorder: Optional[RoundRecorder] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = recorder or RoundRecorder(type(self).__name__)
        self.latest_parameters: Optional[List[np.ndarray]] = None

    def configure_fit(self, server_round, parameters, client_manager):
        pairs = super().configure_fit(server_round, parameters, client_manager)
        self.recorder._r(server_round)["bytes"]["down_fit"] += sum(_nbytes(ins.parameters) for _, ins in pairs)
        return pairs

    def configure_evaluate(self, server_round, parameters, client_manager):
        pairs = super().configure_evaluate(server_round, parameters, client_manager)
        self.recorder._r(server_round)["bytes"]["down_eval"] += sum(_nbytes(ins.parameters) for _, ins in pairs)
        return pairs

    def aggregate_fit(self, server_round, results, failures):
        agg, metrics = super().aggregate_fit(server_round, results, failures)
        r = self.recorder._r(server_round)
        r["bytes"]["up_fit"] += sum(_nbytes(res.parameters) for _, res in results)
        clients = {proxy.cid: {"num_examples": res.num_examples, **res.metrics} for proxy, res in results}
        tot = sum(c["num_examples"] for c in clients.values()) or 1
        r["fit"] = {"clients": clients, "num_failures": len(failures),
                    "train_loss": float(sum(c["train_loss"] * c["num_examples"] for c in clients.values()) / tot)}
        if agg is not None:
            self.latest_parameters = parameters_to_ndarrays(agg)
        return agg, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        r = self.recorder._r(server_round)
        r["evaluate"] = {"loss": None if loss is None else float(loss), "metrics": dict(metrics or {}),
                         "clients": {proxy.cid: {"loss": res.loss, "num_examples": res.num_examples, **res.metrics}
                                     for proxy, res in results}, "num_failures": len(failures)}
        r["elapsed_s"] = time.time() - self.recorder.t0
        return loss, metrics


def weighted_average(metrics: List[Tuple[int, Dict]]) -> Dict[str, float]:
    """Example-weighted mean of every numeric metric (NaN-safe)."""
    keys = {k for _, m in metrics for k, v in m.items() if isinstance(v, (int, float))}
    out = {}
    for k in sorted(keys):
        pairs = [(n, m[k]) for n, m in metrics if k in m and not np.isnan(m[k])]
        tot = sum(n for n, _ in pairs)
        out[k] = float(sum(n * v for n, v in pairs) / tot) if tot else float("nan")
    return out
