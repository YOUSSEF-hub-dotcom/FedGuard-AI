"""Flower server: strategy factory + networked mode (multi-process, TLS + DP request from Phase 5).

    python -m federated.server --strategy fedprox --mu 0.05 --rounds 30 --address 0.0.0.0:8080
    python -m federated.client --client-id 1 --server-address 127.0.0.1:8080     # x5, one per organisation

Single-command simulation lives in ``federated.simulation`` / ``federated.run_fl_experiments``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional, Sequence

import config
from federated.common import initial_parameters, set_parameters
from federated.fedavg import build_fedavg
from federated.fedprox import build_fedprox
from federated.logging_utils import RoundRecorder
from models.autoencoder import NetworkAutoencoder, save_checkpoint
from models.data import n_features as schema_n_features

logger = logging.getLogger("fedguard.server")
STRATEGIES = ("fedavg", "fedprox")


def build_strategy(name: str, n_features: int, *, mu: float = config.FL_PROXIMAL_MU,
                   local_epochs: int = config.FL_LOCAL_EPOCHS, lr: float = config.AE_LR,
                   batch_size: int = config.AE_BATCH_SIZE, rounds: int = config.FL_ROUNDS,
                   num_clients: int = config.NUM_CLIENTS, seed: int = config.RANDOM_SEED, dp=None,
                   min_fit_clients: Optional[int] = None, min_evaluate_clients: Optional[int] = None,
                   min_available_clients: Optional[int] = None):
    """FedAvg / FedProx with min_fit = min_evaluate = min_available = ``num_clients`` (5).

    ``dp`` (a ``privacy.differential_privacy.DPConfig``) with ``enabled=True`` adds ``dp_enabled`` / ``noise_multiplier`` /
    ``max_grad_norm`` / ``delta`` to every fit config, which makes clients train with Opacus DP-SGD (Phase 5).
    """
    name = name.lower()
    dp_on = bool(dp is not None and dp.enabled)
    extra = dp.to_fit_config() if dp_on else None
    run_cfg = {"strategy": name, "rounds": rounds, "local_epochs": local_epochs, "lr": lr, "batch_size": batch_size,
               "proximal_mu": mu if name == "fedprox" else 0.0, "num_clients": num_clients, "seed": seed}
    if dp_on:
        run_cfg["dp"] = extra
    rec = RoundRecorder(name, run_cfg)
    init = initial_parameters(n_features, seed)
    if name == "fedavg":
        return build_fedavg(init, local_epochs=local_epochs, lr=lr, batch_size=batch_size, num_clients=num_clients, recorder=rec,
                            extra_fit_config=extra, min_fit_clients=min_fit_clients,
                            min_evaluate_clients=min_evaluate_clients, min_available_clients=min_available_clients)
    if name == "fedprox":
        return build_fedprox(init, mu=mu, local_epochs=local_epochs, lr=lr, batch_size=batch_size, num_clients=num_clients, recorder=rec,
                             extra_fit_config=extra, min_fit_clients=min_fit_clients,
                             min_evaluate_clients=min_evaluate_clients, min_available_clients=min_available_clients)
    raise ValueError(f"unknown strategy '{name}' (choose from {STRATEGIES})")


def save_global_model(strategy, n_features: int, path: Path) -> Path:
    """Write the latest aggregated weights as ``global_autoencoder.pt`` (+ model_config.json)."""
    model = NetworkAutoencoder(n_features)
    set_parameters(model, strategy.latest_parameters)
    save_checkpoint(model, path)
    return Path(path)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import flwr as fl
    ap = argparse.ArgumentParser(description="FedGuard Flower server (networked mode)")
    ap.add_argument("--strategy", choices=STRATEGIES, default="fedavg")
    ap.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--mu", type=float, default=config.FL_PROXIMAL_MU)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--address", default="0.0.0.0:8080")
    ap.add_argument("--certificates", nargs=3, metavar=("CA", "CERT", "KEY"), default=None,
                    help="PEM files -> TLS; omit for insecure localhost demo")
    ap.add_argument("--tls", action="store_true", help="TLS using privacy/certs (generated on first use); see privacy.encryption")
    ap.add_argument("--certs-dir", default=str(config.CERTS_DIR))
    ap.add_argument("--dp", action="store_true", help="ask clients to train with Opacus DP-SGD (Phase 5)")
    ap.add_argument("--noise-multiplier", type=float, default=config.DP_NOISE_MULTIPLIER)
    ap.add_argument("--max-grad-norm", type=float, default=config.DP_MAX_GRAD_NORM)
    ap.add_argument("--delta", type=float, default=config.DP_TARGET_DELTA)
    ap.add_argument("--secagg", action="store_true",
                    help="Secure aggregation. NOT available on this legacy gRPC path (needs Flower's Driver API) -> refuses to start")
    ap.add_argument("--allow-insecure-fallback", action="store_true", help="with --secagg: continue with plaintext aggregation")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if (a.secagg or config.SECAGG_ENABLED) and not a.allow_insecure_fallback:
        raise SystemExit("Secure aggregation was requested but Flower 1.13.1's SecAgg+ workflow runs only on the Driver/ClientApp "
                         "API (privacy.secure_aggregation.build_secagg_server_app / run_secagg_simulation), not on this legacy "
                         "start_server path. Refusing to aggregate in plaintext; pass --allow-insecure-fallback to override.")
    if a.secagg:
        logger.warning("SecAgg requested but unavailable on the legacy path: aggregating in PLAINTEXT (insecure fallback)")
    dp_cfg = None
    if a.dp or config.DP_ENABLED:
        from privacy.differential_privacy import DPConfig
        dp_cfg = DPConfig(enabled=True, noise_multiplier=a.noise_multiplier, max_grad_norm=a.max_grad_norm, target_delta=a.delta).validate()
    nf = schema_n_features()
    strat = build_strategy(a.strategy, nf, mu=a.mu, local_epochs=a.local_epochs, lr=a.lr, batch_size=a.batch_size, rounds=a.rounds, dp=dp_cfg)
    if a.certificates:
        certs = tuple(Path(p).read_bytes() for p in a.certificates)
    elif a.tls:
        from privacy.encryption import ensure_tls_materials, load_server_credentials
        ensure_tls_materials(a.certs_dir)
        certs = load_server_credentials(a.certs_dir)
    else:
        certs = None
    if certs is None:
        logger.warning("starting WITHOUT TLS: model updates cross the network unencrypted (use --tls)")
    fl.server.start_server(server_address=a.address, config=fl.server.ServerConfig(num_rounds=a.rounds),
                           strategy=strat, certificates=certs)
    strat.recorder.save(config.EVALUATION_DIR / f"fl_history_{a.strategy}.json")
    save_global_model(strat, nf, config.FED_ARTIFACTS_DIR / f"global_autoencoder_{a.strategy}.pt")
    logger.info("saved history + global model for %s", a.strategy)


if __name__ == "__main__":
    main()
