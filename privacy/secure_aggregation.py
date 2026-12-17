"""Secure aggregation for FedGuard AI on Flower 1.13.1 (Phase 5.2).

What Flower 1.13.1 actually offers
----------------------------------
``flwr.server.workflow.SecAggPlusWorkflow`` / ``SecAggWorkflow`` and ``flwr.client.mod.secaggplus_mod`` implement the real
SecAgg / SecAgg+ protocol (ECDH key agreement, Shamir-shared mask seeds, pairwise + private masks over a 2**32 modulus,
dropout recovery). They run on Flower's *Message/Driver* API (``ServerApp`` + ``ClientApp``), **not** on the legacy
``start_server`` / ``start_client`` gRPC path used by ``federated.server``. They accept the same ``Strategy`` objects, so
our ``LoggedFedAvg`` / ``LoggedFedProx`` are reused unchanged: the workflow replaces every ``FitRes.parameters`` with the
*aggregate* before calling ``Strategy.aggregate_fit`` - the strategy, and therefore the server, never holds an
individual client's weights.

This module provides
--------------------
* :class:`SecAggConfig` - validated protocol parameters (``num_shares``, ``reconstruction_threshold``, ``clipping_range`` ...).
* :func:`build_secagg_workflow`, :func:`build_secagg_server_app`, :func:`build_secagg_client_app` - drop-in builders for
  Flower's deployment engine (``flower-superlink`` / ``flower-supernode`` / ``flwr run``).
* :class:`InProcessDriver` - a Driver that executes the REAL protocol against in-process ``ClientApp`` objects (every
  message goes through Flower's protobuf serialisation) - the lightweight single-process mode, no Ray / SuperLink.
* :func:`run_secagg_simulation` - mirror of ``federated.simulation.run_simulation`` with secure aggregation (+ optional DP).
* :class:`SecAggAuditRecord` / :func:`fallback_audit_record` - the exact parameters and what is (not) protected. When the
  protocol is NOT running (legacy engine, ``--allow-insecure-fallback``) the record says ``active=False`` explicitly.

What secure aggregation does NOT hide: ``num_examples`` and the scalar ``FitRes.metrics`` (train loss, epsilon ...) stay
visible to the server, and the *aggregate* model is public. Hiding the aggregate from membership inference is DP's job.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

import config

logger = logging.getLogger("fedguard.privacy.secagg")

MODE_REAL = "flower_secaggplus_workflow"
MODE_FALLBACK = "fallback_plaintext_aggregation"
MODE_DISABLED = "disabled"


# --------------------------------------------------------------------------- #
# Config + audit record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SecAggConfig:
    """Protocol parameters (defaults from ``config.py``). ``enabled`` only gates whether runners use it."""

    enabled: bool = config.SECAGG_ENABLED
    num_shares: Union[int, float] = config.SECAGG_NUM_SHARES
    reconstruction_threshold: Union[int, float] = config.SECAGG_RECONSTRUCTION_THRESHOLD
    clipping_range: float = config.SECAGG_CLIPPING_RANGE
    quantization_range: int = config.SECAGG_QUANTIZATION_RANGE
    modulus_range: int = config.SECAGG_MODULUS_RANGE
    max_weight: float = config.SECAGG_MAX_WEIGHT
    timeout: Optional[float] = None

    @property
    def protocol(self) -> str:
        """``SecAgg`` when every client is every other client's neighbour (num_shares == #clients), else ``SecAgg+``."""
        return "SecAgg+"

    def resolved(self, num_clients: int) -> Dict[str, Any]:
        """Concrete integer parameters for ``num_clients`` participants (mirrors the workflow's own resolution)."""
        shares = self.num_shares
        if isinstance(shares, float):
            shares = round(shares * num_clients)
            if shares < num_clients and shares % 2 == 0:
                shares += 1
            if shares <= 2:
                shares = num_clients
        shares = int(shares)
        thr = self.reconstruction_threshold
        thr = max(round(thr * shares), 2) if isinstance(thr, float) else int(thr)
        return {"num_clients": int(num_clients), "num_shares": shares, "reconstruction_threshold": thr,
                "neighbours_per_client": min(shares, num_clients),
                "max_colluders_tolerated": thr - 1, "max_dropouts_tolerated": max(shares - thr, 0)}

    def validate(self, num_clients: int, max_examples: Optional[int] = None) -> "SecAggConfig":
        """Raise ``ValueError`` for a configuration the protocol would mishandle (or silently overflow)."""
        r = self.resolved(num_clients)
        if num_clients < 3:
            raise ValueError("secure aggregation needs >= 3 clients (with 2 the server can subtract its own contribution)")
        if r["num_shares"] > num_clients:
            raise ValueError(f"num_shares ({r['num_shares']}) cannot exceed the number of clients ({num_clients})")
        if r["reconstruction_threshold"] > r["num_shares"] or r["reconstruction_threshold"] < 2:
            raise ValueError("need 2 <= reconstruction_threshold <= num_shares")
        if r["reconstruction_threshold"] <= r["num_shares"] // 2:
            logger.warning("reconstruction_threshold=%d <= num_shares/2: a colluding minority could reconstruct a client's mask",
                           r["reconstruction_threshold"])
        if self.clipping_range <= 0 or self.max_weight <= 0:
            raise ValueError("clipping_range and max_weight must be > 0")
        if self.modulus_range <= self.quantization_range or self.modulus_range & (self.modulus_range - 1):
            raise ValueError("modulus_range must be a power of two larger than quantization_range")
        if self.modulus_range > 2 ** 32:
            raise ValueError("modulus_range must not exceed 2**32")
        if num_clients * self.quantization_range >= self.modulus_range:
            raise ValueError("overflow: num_clients * quantization_range must stay below modulus_range")
        if max_examples is not None and max_examples > self.max_weight:
            raise ValueError(f"a client has {max_examples} examples > max_weight={self.max_weight:g}: its aggregation weight "
                             "would overflow the quantiser. Raise config.SECAGG_MAX_WEIGHT.")
        return self

    def workflow_kwargs(self) -> Dict[str, Any]:
        return {"max_weight": self.max_weight, "clipping_range": self.clipping_range,
                "quantization_range": self.quantization_range, "modulus_range": self.modulus_range, "timeout": self.timeout}


@dataclass
class SecAggAuditRecord:
    """Machine-readable statement of what protected the aggregation in one run."""

    protocol: str
    mode: str
    active: bool
    flwr_version: str
    parameters: Dict[str, Any]
    server_observes: List[str]
    server_does_not_observe: List[str]
    limitations: List[str]
    reason: Optional[str] = None
    measured: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


_OBSERVES = ["num_examples per client", "scalar fit/evaluate metrics (train_loss, epsilon, val metrics ...)",
             "the aggregated global model (public output of FL)", "ciphertext / public-key traffic of the protocol"]
_HIDDEN = ["any individual client's weight update (only masked uint32 vectors are uploaded)",
           "partial sums over fewer than all active clients"]
_LIMITS = ["honest-but-curious server model; a malicious server needs the active-set consistency checks of the full SecAgg+ paper",
           "weights outside +/- clipping_range * max_weight/num_examples are clipped before quantisation",
           "aggregate leaks membership signal unless combined with DP (Phase 5.3)",
           "reconstruction needs >= reconstruction_threshold surviving neighbours; fewer aborts the round"]


def _flwr_version() -> str:
    import flwr
    return flwr.__version__


def make_audit_record(cfg: SecAggConfig, num_clients: int, *, mode: str, active: bool, reason: Optional[str] = None,
                      measured: Optional[Dict[str, Any]] = None) -> SecAggAuditRecord:
    params = {**cfg.resolved(num_clients), "num_shares_requested": cfg.num_shares,
              "reconstruction_threshold_requested": cfg.reconstruction_threshold, "clipping_range": cfg.clipping_range,
              "quantization_range": cfg.quantization_range, "modulus_range": cfg.modulus_range, "max_weight": cfg.max_weight,
              "quantisation_step": 2 * cfg.clipping_range / cfg.quantization_range}
    return SecAggAuditRecord(protocol=cfg.protocol, mode=mode, active=active, flwr_version=_flwr_version(), parameters=params,
                             server_observes=list(_OBSERVES), server_does_not_observe=list(_HIDDEN) if active else [],
                             limitations=list(_LIMITS) if active else ["NO secure aggregation: the server sees every client's weights"],
                             reason=reason, measured=measured or {})


def fallback_audit_record(cfg: Optional[SecAggConfig], num_clients: int, reason: str) -> SecAggAuditRecord:
    """Audit record for runs where SecAgg was requested/configured but is NOT executing (``active=False``)."""
    cfg = cfg or SecAggConfig()
    logger.warning("secure aggregation NOT active: %s", reason)
    return make_audit_record(cfg, num_clients, mode=MODE_FALLBACK, active=False, reason=reason)


# --------------------------------------------------------------------------- #
# Flower workflow / app builders (deployment engine compatible)
# --------------------------------------------------------------------------- #
def build_secagg_workflow(cfg: Optional[SecAggConfig] = None):
    """``flwr.server.workflow.SecAggPlusWorkflow`` configured from ``cfg`` (validated parameters)."""
    from flwr.server.workflow import SecAggPlusWorkflow
    cfg = cfg or SecAggConfig()
    return SecAggPlusWorkflow(num_shares=cfg.num_shares, reconstruction_threshold=cfg.reconstruction_threshold,
                              **cfg.workflow_kwargs())


def build_secagg_server_app(strategy, num_rounds: int, cfg: Optional[SecAggConfig] = None):
    """A ``flwr.server.ServerApp`` running the existing FedAvg/FedProx ``strategy`` with SecAgg+ as the fit workflow.

    Deployment: expose it as ``app`` in your Flower project's ``server_app.py`` and use ``flower-superlink`` with TLS
    (``--ssl-ca-certfile/--ssl-certfile/--ssl-keyfile`` = the files from ``privacy.encryption``).
    """
    from flwr.common import Context
    from flwr.server import ServerApp, ServerConfig
    from flwr.server.client_manager import SimpleClientManager
    from flwr.server.compat.legacy_context import LegacyContext
    from flwr.server.driver import Driver
    from flwr.server.workflow import DefaultWorkflow

    app = ServerApp()
    workflow = DefaultWorkflow(fit_workflow=build_secagg_workflow(cfg))

    @app.main()
    def main(driver: Driver, context: Context) -> None:
        ctx = LegacyContext(context=context, config=ServerConfig(num_rounds=num_rounds), strategy=strategy,
                            client_manager=SimpleClientManager())
        workflow(driver, ctx)

    return app


def build_secagg_client_app(client_factory: Callable[[Any], Any]):
    """``flwr.client.ClientApp`` whose ``secaggplus_mod`` masks every ``fit`` upload.

    ``client_factory(context)`` must return a (cached!) ``NumPyClient`` / ``Client`` for ``context.node_id``; caching matters
    because Flower calls it for every message and the DP accountant lives on the client object.
    """
    from flwr.client import ClientApp, NumPyClient
    from flwr.client.mod import secaggplus_mod

    def client_fn(context):
        c = client_factory(context)
        return c.to_client() if isinstance(c, NumPyClient) else c

    return ClientApp(client_fn=client_fn, mods=[secaggplus_mod])


# --------------------------------------------------------------------------- #
# In-process Driver (real protocol, no SuperLink / Ray)
# --------------------------------------------------------------------------- #
def _make_driver_class():
    from flwr.server.driver import Driver

    class InProcessDriver(Driver):
        """Executes Flower messages against in-process ``ClientApp`` objects.

        Every message is serialised to Flower's protobuf wire format and back in both directions, so (a) the client mods
        see isolated copies exactly as on a real SuperNode and (b) ``wire`` records genuine on-the-wire byte counts.
        ``capture_masked=True`` additionally keeps the masked vectors the server received (for the audit).
        """

        def __init__(self, client_app, node_ids: Sequence[int], *, run_id: int = 1, capture_masked: bool = False):
            from flwr.common import Context, RecordSet
            from flwr.common.typing import Run
            self._app = client_app
            self._node_ids = [int(n) for n in node_ids]
            self._run = Run(run_id=run_id, fab_id="fedguard", fab_version="0.0.0", fab_hash="", override_config={},
                            pending_at="", starting_at="", running_at="", finished_at="", status=None)
            self._contexts = {n: Context(run_id=run_id, node_id=n, node_config={}, state=RecordSet(), run_config={})
                              for n in self._node_ids}
            self.capture_masked = capture_masked
            self.wire: List[Dict[str, Any]] = []
            self.masked: Dict[Tuple[int, int], List[np.ndarray]] = {}
            self._pending: Dict[str, Any] = {}
            self._counter = 0

        # --- Driver API -------------------------------------------------- #
        def set_run(self, run_id: int) -> None:
            pass

        @property
        def run(self):
            return self._run

        def get_node_ids(self) -> List[int]:
            return list(self._node_ids)

        def create_message(self, content, message_type: str, dst_node_id: int, group_id: str, ttl: Optional[float] = None):
            from flwr.common import DEFAULT_TTL, Message, Metadata
            md = Metadata(run_id=self._run.run_id, message_id="", src_node_id=0, dst_node_id=dst_node_id, reply_to_message="",
                          group_id=group_id, ttl=DEFAULT_TTL if ttl is None else ttl, message_type=message_type)
            return Message(metadata=md, content=content)

        def push_messages(self, messages: Iterable[Any]) -> Iterable[str]:
            ids = []
            for msg in messages:
                self._counter += 1
                mid = f"inproc-{self._counter}"
                self._pending[mid] = self._deliver(msg, mid)
                ids.append(mid)
            return ids

        def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Any]:
            return [self._pending.pop(m) for m in message_ids if m in self._pending]

        def send_and_receive(self, messages: Iterable[Any], *, timeout: Optional[float] = None) -> Iterable[Any]:
            return list(self.pull_messages(self.push_messages(messages)))

        # --- delivery ----------------------------------------------------- #
        def _deliver(self, msg, mid: str):
            from flwr.common import Error
            from flwr.common.constant import ErrorCode, MessageType
            from flwr.common.secure_aggregation.secaggplus_constants import RECORD_KEY_CONFIGS, Key
            from flwr.common.serde import message_from_taskins, message_from_taskres, message_to_taskins, message_to_taskres
            from flwr.proto.task_pb2 import TaskIns, TaskRes  # pylint: disable=E0611

            nid = msg.metadata.dst_node_id
            stage = "n/a"
            if msg.metadata.message_type == MessageType.TRAIN and RECORD_KEY_CONFIGS in msg.content.configs_records:
                stage = str(msg.content.configs_records[RECORD_KEY_CONFIGS].get(Key.STAGE, "fit"))
            elif msg.metadata.message_type == MessageType.EVALUATE:
                stage = "evaluate"
            rnd = int(msg.metadata.group_id) if str(msg.metadata.group_id).isdigit() else 0

            wire_in = message_to_taskins(msg).SerializeToString()
            incoming = message_from_taskins(TaskIns.FromString(wire_in))
            try:
                reply = self._app(incoming, self._contexts[nid])
            except Exception as e:  # noqa: BLE001 - mirror SuperNode: report an error reply instead of crashing the server
                logger.exception("ClientApp for node %d raised", nid)
                reply = incoming.create_error_reply(Error(code=ErrorCode.CLIENT_APP_RAISED_EXCEPTION, reason=f"{type(e).__name__}: {e}"))
            wire_out = message_to_taskres(reply).SerializeToString()
            out = message_from_taskres(TaskRes.FromString(wire_out))

            rec = {"round": rnd, "node": nid, "stage": stage, "down_bytes": len(wire_in), "up_bytes": len(wire_out),
                   "up_masked_bytes": 0, "up_parameter_records": 0, "error": out.has_error(),
                   "error_reason": out.error.reason if out.has_error() else None}
            if not out.has_error():
                rec["up_parameter_records"] = int(sum(len(r) for r in out.content.parameters_records.values()))
                if RECORD_KEY_CONFIGS in out.content.configs_records:
                    cfg_rec = out.content.configs_records[RECORD_KEY_CONFIGS]
                    if Key.MASKED_PARAMETERS in cfg_rec:
                        blobs = cfg_rec[Key.MASKED_PARAMETERS]
                        rec["up_masked_bytes"] = int(sum(len(b) for b in blobs))
                        if self.capture_masked:
                            from flwr.common import bytes_to_ndarray
                            self.masked[(rnd, nid)] = [bytes_to_ndarray(b) for b in blobs]
            self.wire.append(rec)
            return out

        # --- reporting ---------------------------------------------------- #
        def wire_summary(self) -> Dict[str, Any]:
            rounds: Dict[int, Dict[str, int]] = {}
            for w in self.wire:
                r = rounds.setdefault(w["round"], {"masked_upload_bytes": 0, "protocol_bytes": 0, "download_bytes": 0, "messages": 0})
                r["messages"] += 1
                r["masked_upload_bytes"] += w["up_masked_bytes"]
                r["download_bytes"] += w["down_bytes"]
                r["protocol_bytes"] += w["up_bytes"] + w["down_bytes"] if w["stage"] in ("setup", "share_keys", "unmask") else 0
            return {"rounds": rounds,
                    "total_masked_upload_bytes": int(sum(w["up_masked_bytes"] for w in self.wire)),
                    "plaintext_parameter_records_uploaded_in_fit": int(sum(w["up_parameter_records"] for w in self.wire
                                                                         if w["stage"] == "collect_masked_vectors")),
                    "fit_uploads": int(sum(1 for w in self.wire if w["stage"] == "collect_masked_vectors")),
                    "errors": int(sum(1 for w in self.wire if w["error"]))}

    return InProcessDriver


def InProcessDriver(*args, **kwargs):  # noqa: N802 - class-like factory (flwr is imported lazily)
    """Construct the in-process Driver (see :func:`_make_driver_class`)."""
    return _make_driver_class()(*args, **kwargs)


# --------------------------------------------------------------------------- #
# Simulation runner
# --------------------------------------------------------------------------- #
def _rename_clients(recorder, mapping: Dict[str, str]) -> None:
    for r in recorder.rounds.values():
        for sect in ("fit", "evaluate"):
            cl = r.get(sect, {}).get("clients")
            if cl:
                r[sect]["clients"] = {mapping.get(k, k): v for k, v in cl.items()}


def run_secagg_simulation(strategy_name: str, *, rounds: int = config.FL_ROUNDS, local_epochs: int = config.FL_LOCAL_EPOCHS,
                          mu: float = config.FL_PROXIMAL_MU, lr: float = config.AE_LR, batch_size: int = config.AE_BATCH_SIZE,
                          clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None, device: Optional[str] = None,
                          max_train_rows: Optional[int] = None, history_path: Optional[Path] = None,
                          model_path: Optional[Path] = None, seed: int = config.RANDOM_SEED,
                          num_clients: int = config.NUM_CLIENTS, secagg: Optional[SecAggConfig] = None, dp=None,
                          dp_ledger_dir: Optional[Path] = None, record_plaintext: bool = False,
                          capture_masked: bool = False) -> Dict[str, Any]:
    """FedAvg / FedProx with SecAgg+ (and optional Opacus DP) in a single process.

    Same arguments as :func:`federated.simulation.run_simulation` plus ``secagg`` / ``dp``. ``record_plaintext`` and
    ``capture_masked`` are AUDIT switches: they keep each client's true update and the server-visible masked vectors in
    memory so the audit can prove masking + aggregation correctness. Leave them off for real runs.

    Returns ``{"history", "parameters", "strategy", "secagg_audit", "wire", "clients", ...}``.
    """
    from federated.client import FedGuardFlowerClient
    from federated.server import build_strategy, save_global_model
    from flwr.common import Context, RecordSet
    from models.data import n_features as schema_n_features

    secagg = secagg or SecAggConfig(enabled=True)
    nf = schema_n_features(schema_path)
    strategy = build_strategy(strategy_name, nf, mu=mu, local_epochs=local_epochs, lr=lr, batch_size=batch_size, rounds=rounds,
                              num_clients=num_clients, seed=seed, dp=dp)
    node_ids = list(range(1, num_clients + 1))
    clients: Dict[int, FedGuardFlowerClient] = {
        n: FedGuardFlowerClient(n, clients_dir=clients_dir, schema_path=schema_path, device=device, max_train_rows=max_train_rows,
                                batch_size=batch_size, lr=lr, seed=seed, dp_policy=dp, dp_ledger_dir=dp_ledger_dir)
        for n in node_ids}
    secagg.validate(num_clients, max_examples=max(len(c.data.X_train) for c in clients.values()))

    plaintext: Dict[Tuple[int, int], Tuple[List[np.ndarray], int]] = {}
    if record_plaintext:                                              # AUDIT ONLY: remember each client's true local update
        for n, c in clients.items():
            orig = c.fit

            def recording_fit(parameters, config_, _orig=orig, _n=n):
                params, num, metrics = _orig(parameters, config_)
                plaintext[(int(config_.get("server_round", 0)), _n)] = ([p.copy() for p in params], int(num))
                return params, num, metrics

            c.fit = recording_fit                                     # type: ignore[method-assign]

    aggregates: Dict[int, List[np.ndarray]] = {}
    orig_agg = strategy.aggregate_fit

    def recording_aggregate(server_round, results, failures):
        agg, metrics = orig_agg(server_round, results, failures)
        if agg is not None:
            # SecAgg dequantises to float64; the wire contract (docs/CONTRACTS.md section 3) is float32 weights.
            from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
            arrays = [a.astype(np.float32) for a in parameters_to_ndarrays(agg)]
            agg = ndarrays_to_parameters(arrays)
            strategy.latest_parameters = arrays
            if record_plaintext:
                aggregates[server_round] = [a.copy() for a in arrays]
        return agg, metrics

    strategy.aggregate_fit = recording_aggregate                      # type: ignore[method-assign]

    app = build_secagg_client_app(lambda ctx: clients[ctx.node_id])
    driver = InProcessDriver(app, node_ids, capture_masked=capture_masked)
    server_app = build_secagg_server_app(strategy, rounds, secagg)
    t0 = time.time()
    server_app(driver, Context(run_id=1, node_id=0, node_config={}, state=RecordSet(), run_config={}))
    elapsed = time.time() - t0

    wire = driver.wire_summary()
    # LoggingMixin counted `up_fit` from the post-aggregation FitRes (5x the aggregate); replace by measured wire bytes.
    for r, w in wire["rounds"].items():
        if r in strategy.recorder.rounds:
            strategy.recorder.rounds[r]["bytes"]["up_fit"] = int(w["masked_upload_bytes"])
            strategy.recorder.rounds[r]["secagg"] = {"masked_upload_bytes": int(w["masked_upload_bytes"]),
                                                     "protocol_bytes": int(w["protocol_bytes"])}
    _rename_clients(strategy.recorder, {str(n): f"client_{n}" for n in node_ids})
    audit = make_audit_record(secagg, num_clients, mode=MODE_REAL, active=wire["plaintext_parameter_records_uploaded_in_fit"] == 0
                              and wire["fit_uploads"] > 0 and wire["errors"] == 0,
                              measured={"wire": {k: v for k, v in wire.items() if k != "rounds"}, "elapsed_s": round(elapsed, 2),
                                        "rounds": rounds})
    if history_path:
        strategy.recorder.save(history_path)
    if model_path:
        save_global_model(strategy, nf, model_path)
    return {"history": strategy.recorder.to_dict(), "parameters": strategy.latest_parameters, "strategy": strategy_name,
            "secagg_audit": audit.to_dict(), "wire": wire, "clients": {f"client_{n}": c for n, c in clients.items()},
            "plaintext_updates": plaintext, "aggregates": aggregates, "masked_vectors": driver.masked,
            "node_ids": node_ids, "secagg_config": secagg}


def check_clipping_headroom(params: Sequence[np.ndarray], cfg: SecAggConfig, num_examples: int) -> Dict[str, float]:
    """How close a client update is to the quantiser's clip bound: ``max|w| * n/max_weight`` vs ``clipping_range``."""
    scale = num_examples / cfg.max_weight
    peak = float(max(np.abs(p).max() for p in params)) * scale
    return {"peak_scaled_weight": peak, "clipping_range": cfg.clipping_range, "within_range": bool(peak <= cfg.clipping_range)}
