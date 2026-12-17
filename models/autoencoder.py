"""Opacus-compatible symmetric Autoencoder + training loop (Phase 3).

63 -> 48 -> 24 -> Latent(12) -> 24 -> 48 -> 63, LayerNorm + LeakyReLU + Dropout(0.1), linear output.
No BatchNorm anywhere (Phase 5 / Opacus per-sample gradients).
"""
from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config

logger = logging.getLogger(__name__)


def get_device(device: Optional[str] = None) -> torch.device:
    """``None``/"auto" -> cuda if available else cpu."""
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _block(d_in: int, d_out: int, dropout: float) -> List[nn.Module]:
    return [nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.LeakyReLU(0.1), nn.Dropout(dropout)]


class NetworkAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = config.AE_HIDDEN_DIMS,
                 latent_dim: int = config.AE_LATENT_DIM, dropout: float = config.AE_DROPOUT):
        super().__init__()
        self.input_dim, self.hidden_dims = int(input_dim), tuple(int(h) for h in hidden_dims)
        self.latent_dim, self.dropout = int(latent_dim), float(dropout)
        enc: List[nn.Module] = []
        d = self.input_dim
        for h in self.hidden_dims:
            enc += _block(d, h, dropout)
            d = h
        enc.append(nn.Linear(d, self.latent_dim))            # linear bottleneck
        dec: List[nn.Module] = []
        d = self.latent_dim
        for h in reversed(self.hidden_dims):
            dec += _block(d, h, dropout)
            d = h
        dec.append(nn.Linear(d, self.input_dim))             # linear output
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)

    # --- clean API -------------------------------------------------------- #
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def compute_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample MSE ``mean((x - x_hat)^2, dim=1)`` -> (n,)."""
        return torch.mean((x - self(x)) ** 2, dim=1)

    def model_config(self) -> dict:
        return {"n_features": self.input_dim, "hidden_dims": list(self.hidden_dims),
                "latent_dim": self.latent_dim, "dropout": self.dropout}

    @classmethod
    def from_config(cls, cfg: dict) -> "NetworkAutoencoder":
        return cls(cfg["n_features"], cfg["hidden_dims"], cfg["latent_dim"], cfg.get("dropout", config.AE_DROPOUT))


def has_batchnorm(model: nn.Module) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


# --------------------------------------------------------------------------- #
# Inference helpers (batched, eval mode, no grad)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def reconstruction_errors(model: NetworkAutoencoder, X: np.ndarray, device: Optional[torch.device] = None,
                          batch_size: int = 8192) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = [model.compute_reconstruction_error(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


@torch.no_grad()
def extract_latents(model: NetworkAutoencoder, X: np.ndarray, device: Optional[torch.device] = None,
                    batch_size: int = 8192) -> np.ndarray:
    device = device or next(model.parameters()).device
    model.eval()
    out = [model.encode(torch.from_numpy(X[i:i + batch_size]).to(device)).cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, model.latent_dim), np.float32)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    epochs: int = config.AE_EPOCHS
    batch_size: int = config.AE_BATCH_SIZE
    lr: float = config.AE_LR
    weight_decay: float = config.AE_WEIGHT_DECAY
    grad_clip: float = config.AE_GRAD_CLIP
    patience: int = config.AE_PATIENCE
    min_delta: float = 1e-6
    device: Optional[str] = None
    seed: int = config.RANDOM_SEED


def _loader(X: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=shuffle, generator=g)


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device,
                    grad_clip: Optional[float] = config.AE_GRAD_CLIP, proximal_mu: float = 0.0,
                    global_params: Optional[List[torch.Tensor]] = None) -> float:
    """One MSE epoch; adds ``mu/2 * ||w - w_global||^2`` when ``proximal_mu > 0`` (FedProx)."""
    model.train()
    mse = nn.MSELoss()
    total, n = 0.0, 0
    for (xb,) in loader:
        xb = xb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = mse(model(xb), xb)
        data_loss = float(loss.detach())
        if proximal_mu > 0.0 and global_params is not None:
            loss = loss + proximal_term(model, global_params, proximal_mu)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += data_loss * len(xb)
        n += len(xb)
    return total / max(n, 1)


def proximal_term(model: nn.Module, global_params: List[torch.Tensor], mu: float) -> torch.Tensor:
    """``(mu / 2) * sum_i ||w_i - w_global_i||_2^2``."""
    sq = sum(torch.sum((p - g) ** 2) for p, g in zip(model.parameters(), global_params))
    return 0.5 * mu * sq


@torch.no_grad()
def evaluate_mse(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 8192) -> float:
    model.eval()
    tot = 0.0
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        tot += float(torch.sum((model(xb) - xb) ** 2)) / xb.shape[1]
    return tot / max(len(X), 1)


def train_autoencoder(X_train: np.ndarray, X_val_normal: np.ndarray, model: Optional[NetworkAutoencoder] = None,
                      cfg: Optional[TrainConfig] = None, verbose: bool = True) -> Tuple[NetworkAutoencoder, Dict]:
    """Train on Normal-only ``X_train`` (AdamW + MSE + clip_grad_norm_), early-stop on val-Normal MSE.

    Returns the best-val model (restored) and a history dict.
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = get_device(cfg.device)
    model = (model or NetworkAutoencoder(X_train.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = _loader(X_train, cfg.batch_size, True, cfg.seed)
    best, best_state, bad = float("inf"), copy.deepcopy(model.state_dict()), 0
    hist: Dict = {"train_loss": [], "val_loss": [], "epochs_run": 0, "best_epoch": 0, "device": str(device)}
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        tr = train_one_epoch(model, loader, opt, device, cfg.grad_clip)
        va = evaluate_mse(model, X_val_normal, device) if len(X_val_normal) else tr
        hist["train_loss"].append(tr)
        hist["val_loss"].append(va)
        hist["epochs_run"] = ep
        if verbose:
            logger.info("epoch %02d train=%.5f val_normal=%.5f", ep, tr, va)
        if va < best - cfg.min_delta:
            best, best_state, bad, hist["best_epoch"] = va, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    hist.update(best_val_loss=best, train_seconds=time.time() - t0)
    return model.eval(), hist


# --------------------------------------------------------------------------- #
# Checkpoints (docs/CONTRACTS.md section 2): autoencoder.pt = state_dict, sibling model_config.json
# --------------------------------------------------------------------------- #
def save_checkpoint(model: NetworkAutoencoder, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
    (path.parent / "model_config.json").write_text(json.dumps(model.model_config(), indent=2))


def load_checkpoint(path: Path, device: Optional[str] = None) -> NetworkAutoencoder:
    path = Path(path)
    cfg = json.loads((path.parent / "model_config.json").read_text())
    model = NetworkAutoencoder.from_config(cfg)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(get_device(device)).eval()
