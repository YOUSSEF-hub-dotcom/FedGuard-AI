"""Shared FL helpers: parameter (de)serialisation, local training, local validation metrics.

Wire format (docs/CONTRACTS.md section 3): list of float32 ``np.ndarray`` = ``state_dict`` values in a fixed
key order. The AE has no BatchNorm buffers, so state_dict == parameters.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import config
from models.autoencoder import (NetworkAutoencoder, evaluate_mse, reconstruction_errors, train_one_epoch, _loader)


def get_parameters(model: torch.nn.Module) -> List[np.ndarray]:
    return [v.detach().cpu().numpy().astype(np.float32) for v in model.state_dict().values()]


def set_parameters(model: torch.nn.Module, params: List[np.ndarray]) -> None:
    keys = list(model.state_dict().keys())
    if len(keys) != len(params):
        raise ValueError(f"expected {len(keys)} arrays, got {len(params)}")
    model.load_state_dict({k: torch.as_tensor(np.asarray(p, dtype=np.float32)) for k, p in zip(keys, params)}, strict=True)


def parameter_nbytes(params: List[np.ndarray]) -> int:
    return int(sum(p.nbytes for p in params))


def initial_parameters(n_features: int, seed: int = config.RANDOM_SEED, **model_kw) -> List[np.ndarray]:
    """Seeded fresh-model weights, so FedAvg / FedProx start from the identical global model."""
    torch.manual_seed(seed)
    return get_parameters(NetworkAutoencoder(n_features, **model_kw))


def local_train(model: NetworkAutoencoder, X_train: np.ndarray, *, epochs: int, batch_size: int, lr: float,
                weight_decay: float = config.AE_WEIGHT_DECAY, grad_clip: float = config.AE_GRAD_CLIP,
                proximal_mu: float = 0.0, device: torch.device, seed: int = 0) -> float:
    """``epochs`` of local AdamW/MSE training. ``proximal_mu > 0`` adds the FedProx term against the
    weights the model had at entry (= the received global weights). Returns the mean last-epoch MSE."""
    model.to(device)
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss = float("nan")
    for e in range(int(epochs)):
        loss = train_one_epoch(model, _loader(X_train, batch_size, True, seed + e), opt, device, grad_clip,
                               proximal_mu, global_params)
    return loss


def validation_metrics(model: NetworkAutoencoder, X_val: np.ndarray, y_val: np.ndarray, device: torch.device,
                       percentile: float = config.REC_CALIB_PERCENTILE) -> Dict[str, float]:
    """Reconstruction-MSE on val-Normal + detection metrics of the reconstruction score on all of val.

    The decision threshold is the ``percentile`` of val-Normal errors (label-free). Keys include the
    contract's ``val_auc`` / ``val_f1``.
    """
    err = reconstruction_errors(model, X_val, device)
    normal = err[y_val == 0]
    tau = float(np.percentile(normal, percentile)) if len(normal) else float("inf")
    flag = err > tau
    tp, fp = int(((y_val == 1) & flag).sum()), int(((y_val == 0) & flag).sum())
    fn, tn = int(((y_val == 1) & ~flag).sum()), int(((y_val == 0) & ~flag).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    two = len(np.unique(y_val)) == 2
    return {"val_mse_normal": float(normal.mean()) if len(normal) else float("nan"),
            "val_auc": float(roc_auc_score(y_val, err)) if two else float("nan"),
            "val_pr_auc": float(average_precision_score(y_val, err)) if two else float("nan"),
            "val_f1": float(2 * prec * rec / max(prec + rec, 1e-12)), "val_precision": float(prec),
            "val_recall": float(rec), "val_fpr": float(fp / max(fp + tn, 1)), "val_tau_rec": tau}
