"""Flower NumPyClient for one organisation (client_1 .. client_5).

Reads ONLY ``data/clients/client_i`` - zero cross-client data access. Networked mode:

    python -m federated.client --client-id 3 --server-address 127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from flwr.client import NumPyClient

import config
from federated.common import get_parameters, local_train, set_parameters, validation_metrics
from privacy.differential_privacy import DPConfig, DifferentialPrivacyManager, dp_requested
from models.autoencoder import NetworkAutoencoder, evaluate_mse, get_device
from models.data import ClientData, client_name

logger = logging.getLogger("fedguard.client")


class FedGuardFlowerClient(NumPyClient):
    """Wraps :class:`NetworkAutoencoder`. ``fit`` config keys (all optional):
    ``local_epochs``, ``proximal_mu`` (FedProx when > 0), ``lr``, ``batch_size``, ``server_round`` and the Phase-5 DP request
    ``dp_enabled`` / ``noise_multiplier`` / ``max_grad_norm`` / ``delta`` (Opacus DP-SGD; see ``privacy.differential_privacy``).
    ``dp_policy`` is this organisation's LOCAL privacy floor: the server can strengthen but never weaken it."""

    def __init__(self, client_id, *, clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
                 device: Optional[str] = None, max_train_rows: Optional[int] = None,
                 batch_size: int = config.AE_BATCH_SIZE, lr: float = config.AE_LR, seed: int = config.RANDOM_SEED,
                 model_kwargs: Optional[dict] = None, dp_policy: Optional[DPConfig] = None,
                 dp_ledger_dir: Optional[Path] = None):
        self.cid = client_name(client_id)
        self.data = ClientData(self.cid, clients_dir, schema_path, max_train_rows=max_train_rows, seed=seed)
        self.device = get_device(device)
        self.batch_size, self.lr, self.seed = batch_size, lr, seed
        self.model = NetworkAutoencoder(len(self.data.features), **(model_kwargs or {})).to(self.device)
        self.dp_policy = dp_policy or DPConfig()                  # defaults from config.py (DP_ENABLED etc.)
        self.dp_ledger_dir = Path(dp_ledger_dir) if dp_ledger_dir else None
        self.dp: Optional[DifferentialPrivacyManager] = None      # created lazily; persists across rounds (accountant)

    def dp_manager(self) -> DifferentialPrivacyManager:
        if self.dp is None:
            ledger = self.dp_ledger_dir / f"{self.cid}_dp_ledger.json" if self.dp_ledger_dir else None
            self.dp = DifferentialPrivacyManager(self.dp_policy, client_id=self.cid, seed=self.seed, ledger_path=ledger)
        return self.dp

    # --- Flower API ------------------------------------------------------- #
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_parameters(self.model)

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        set_parameters(self.model, parameters)

    def fit(self, parameters, config_: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        mu = float(config_.get("proximal_mu", 0.0))
        epochs = int(config_.get("local_epochs", 1))
        rnd = int(config_.get("server_round", 0))
        batch_size, lr = int(config_.get("batch_size", self.batch_size)), float(config_.get("lr", self.lr))
        metrics: Dict = {"proximal_mu": mu}
        if self.dp_policy.enabled or dp_requested(config_):       # Phase 5: Opacus DP-SGD (per-sample clip + Gaussian noise)
            dp_metrics = self.dp_manager().train_round(self.model, self.data.X_train, epochs=epochs, batch_size=batch_size, lr=lr,
                                                       proximal_mu=mu, device=self.device, seed=self.seed + 1000 * rnd,
                                                       server_round=rnd, fit_config=config_)
            loss = dp_metrics.pop("train_loss")
            metrics.update(dp_metrics)                            # epsilon, delta, noise_multiplier, ... (docs/CONTRACTS.md 4)
        else:
            loss = local_train(self.model, self.data.X_train, epochs=epochs, batch_size=batch_size, lr=lr,
                               proximal_mu=mu, device=self.device, seed=self.seed + 1000 * rnd)
        logger.info("%s round=%d mu=%.3f train_loss=%.5f%s", self.cid, rnd, mu, loss,
                    f" eps={metrics['epsilon']:.3f}" if "epsilon" in metrics else "")
        return get_parameters(self.model), len(self.data.X_train), {"train_loss": float(loss), **metrics}

    def evaluate(self, parameters, config_: Dict) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        X_val, y_val = self.data.load("val")
        m = validation_metrics(self.model, X_val, y_val, self.device)
        n = int((y_val == 0).sum())          # loss = MSE over val-Normal rows, weighted by their count
        return float(m["val_mse_normal"]), n, {k: float(v) for k, v in m.items()}


def main(argv: Optional[List[str]] = None) -> None:
    import flwr as fl
    ap = argparse.ArgumentParser(description="FedGuard Flower client (networked mode)")
    ap.add_argument("--client-id", type=int, required=True, choices=range(1, config.NUM_CLIENTS + 1))
    ap.add_argument("--server-address", default=config.FL_SERVER_ADDRESS)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.AE_LR)
    ap.add_argument("--root-certificates", default=None, help="CA cert (PEM) -> TLS; omit for insecure")
    ap.add_argument("--tls", action="store_true", help="TLS using the CA in privacy/certs (ca.crt)")
    ap.add_argument("--certs-dir", default=str(config.CERTS_DIR))
    ap.add_argument("--dp", action="store_true", help="always train with DP-SGD (local policy; the server cannot disable it)")
    ap.add_argument("--noise-multiplier", type=float, default=config.DP_NOISE_MULTIPLIER, help="local sigma floor")
    ap.add_argument("--max-grad-norm", type=float, default=config.DP_MAX_GRAD_NORM)
    ap.add_argument("--delta", type=float, default=config.DP_TARGET_DELTA)
    ap.add_argument("--dp-ledger-dir", default=None, help="persist the privacy ledger so epsilon survives client restarts")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    policy = DPConfig(enabled=a.dp or config.DP_ENABLED, noise_multiplier=a.noise_multiplier, max_grad_norm=a.max_grad_norm,
                      target_delta=a.delta).validate()
    client = FedGuardFlowerClient(a.client_id, device=a.device, max_train_rows=a.max_train_rows, batch_size=a.batch_size, lr=a.lr,
                                  dp_policy=policy, dp_ledger_dir=a.dp_ledger_dir)
    if a.root_certificates:
        kw = {"root_certificates": Path(a.root_certificates).read_bytes()}
    elif a.tls:
        from privacy.encryption import load_client_root_certificates
        kw = {"root_certificates": load_client_root_certificates(a.certs_dir)}
    else:
        logger.warning("connecting WITHOUT TLS (insecure channel)")
        kw = {"insecure": True}
    fl.client.start_client(server_address=a.server_address, client=client.to_client(), **kw)


if __name__ == "__main__":
    main()
