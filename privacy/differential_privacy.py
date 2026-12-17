"""Client-level DP-SGD for the autoencoder via Opacus (Phase 5.3).

``DifferentialPrivacyManager`` wraps ``opacus.PrivacyEngine`` (RDP accountant) around ``NetworkAutoencoder``, an AdamW
optimizer and the local DataLoader: per-sample gradient clipping to ``max_grad_norm`` (C), Gaussian noise
``N(0, (sigma*C)^2)`` on the clipped sum, Poisson sampling, and a *persistent* accountant so (epsilon, delta) composes
over local epochs AND federated rounds.

Design points that matter for correctness
-----------------------------------------
* **FedProx under DP.** Opacus replaces ``p.grad`` with ``(sum of clipped per-sample grads + noise) / B`` right before
  the optimizer step, so a proximal term added to the *loss* would be silently discarded. ``ProximalAdamW`` therefore
  adds ``mu * (w - w_global)`` to ``p.grad`` AFTER noising - pure post-processing of already-private quantities, so the
  DP guarantee is untouched and FedProx keeps working.
* **Client-side policy.** The server may *request* DP through the fit config, but never weakens it: the effective
  sigma is ``max(local policy, requested)``; a locally enabled policy cannot be switched off remotely. Epsilon is
  always computed by the client from what actually ran.
* **delta < 1/N_train** is enforced (:func:`resolve_delta`) - see ``config.DP_TARGET_DELTA``.
* Training runs on a deep copy of the model and copies the weights back, so no Opacus hooks / ``grad_sample``
  attributes are ever left on the long-lived client model (non-DP rounds are unaffected).
* The Gaussian noise comes from torch's default (non-cryptographic) PRNG unless Opacus ``secure_mode`` (torchcsprng) is
  installed - fine for evaluation, flagged in the audit report as a production caveat.
"""
from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config

logger = logging.getLogger("fedguard.privacy.dp")

# Fit-config keys (docs/CONTRACTS.md section 4)
CFG_ENABLED, CFG_SIGMA, CFG_CLIP, CFG_DELTA = "dp_enabled", "noise_multiplier", "max_grad_norm", "delta"


# --------------------------------------------------------------------------- #
# delta policy
# --------------------------------------------------------------------------- #
def max_allowed_delta(n_train: int) -> float:
    """Exclusive upper bound: delta must be strictly below 1 / N_train."""
    if n_train <= 0:
        raise ValueError("n_train must be positive")
    return 1.0 / n_train


def resolve_delta(n_train: int, requested: float = config.DP_TARGET_DELTA,
                  fallback_fraction: float = config.DP_DELTA_FALLBACK_FRACTION) -> Tuple[float, bool]:
    """Return ``(effective_delta, adjusted)`` with ``effective_delta < 1/n_train``.

    A requested delta that already satisfies the rule is kept; otherwise it is tightened to
    ``fallback_fraction / n_train`` (default ``0.1 / N``) and ``adjusted=True`` is reported so the change is auditable.
    """
    if not (0.0 < requested < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {requested}")
    bound = max_allowed_delta(n_train)
    if requested < bound:
        return float(requested), False
    if not (0.0 < fallback_fraction < 1.0):
        raise ValueError("fallback_fraction must be in (0, 1)")
    return float(fallback_fraction * bound), True


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DPConfig:
    enabled: bool = config.DP_ENABLED
    noise_multiplier: float = config.DP_NOISE_MULTIPLIER
    max_grad_norm: float = config.DP_MAX_GRAD_NORM
    target_delta: float = config.DP_TARGET_DELTA
    accountant: str = config.DP_ACCOUNTANT

    def validate(self) -> "DPConfig":
        if self.enabled and self.noise_multiplier <= 0:
            raise ValueError("DP requires noise_multiplier > 0 (sigma = 0 gives no privacy: epsilon = infinity)")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be > 0")
        if not (0.0 < self.target_delta < 1.0):
            raise ValueError("target_delta must be in (0, 1)")
        if self.accountant not in ("rdp", "prv", "gdp"):
            raise ValueError(f"unknown accountant '{self.accountant}'")
        return self

    def to_fit_config(self) -> Dict[str, Any]:
        """Server -> client request, merged into every fit config (``docs/CONTRACTS.md`` section 4 key names)."""
        return {CFG_ENABLED: bool(self.enabled), CFG_SIGMA: float(self.noise_multiplier),
                CFG_CLIP: float(self.max_grad_norm), CFG_DELTA: float(self.target_delta)}


def dp_requested(fit_config: Mapping[str, Any]) -> bool:
    return bool(fit_config.get(CFG_ENABLED, False))


# --------------------------------------------------------------------------- #
# FedProx-compatible optimizer
# --------------------------------------------------------------------------- #
class ProximalAdamW(torch.optim.AdamW):
    """AdamW that adds the FedProx gradient ``mu * (w - w_ref)`` to ``p.grad`` just before the update.

    Under Opacus this runs AFTER clipping + noising (``DPOptimizer.step -> original_optimizer.step``), so the proximal
    pull is post-processing and costs no privacy. With ``mu == 0`` it is exactly AdamW.
    """

    def __init__(self, params, *, lr: float, weight_decay: float, proximal_mu: float = 0.0,
                 reference: Optional[List[torch.Tensor]] = None):
        params = list(params)
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.proximal_mu = float(proximal_mu)
        self._ref = {id(p): r.detach().clone() for p, r in zip(params, reference)} if (reference and proximal_mu > 0) else {}

    @torch.no_grad()
    def step(self, closure=None):
        if self.proximal_mu > 0 and self._ref:
            for group in self.param_groups:
                for p in group["params"]:
                    ref = self._ref.get(id(p))
                    if p.grad is not None and ref is not None:
                        p.grad.add_(p.detach() - ref, alpha=self.proximal_mu)
        return super().step(closure)


# --------------------------------------------------------------------------- #
# Manager
# --------------------------------------------------------------------------- #
class DifferentialPrivacyManager:
    """Per-client DP-SGD driver with a persistent privacy accountant.

    ``policy`` is the *local* minimum (from ``config.py`` unless overridden); ``train_round`` merges it with the
    server's fit-config request. ``ledger_path`` (optional) persists the accountant history + records as JSON so a
    restarted client process (e.g. a Flower deployment ClientApp) keeps composing instead of resetting epsilon.
    """

    def __init__(self, policy: Optional[DPConfig] = None, *, client_id: str = "client", seed: int = config.RANDOM_SEED,
                 ledger_path: Optional[Path] = None, secure_mode: bool = False):
        from opacus import PrivacyEngine
        self.policy = (policy or DPConfig()).validate()
        self.client_id, self.seed, self.secure_mode = client_id, int(seed), bool(secure_mode)
        self.engine = PrivacyEngine(accountant=self.policy.accountant, secure_mode=self.secure_mode)
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.round_records: List[Dict[str, Any]] = []      # one per fit()  -> privacy_report.json
        self.epoch_records: List[Dict[str, Any]] = []      # one per local epoch
        self.n_train: Optional[int] = None
        if self.ledger_path and self.ledger_path.exists():
            self._load_ledger()

    # --- accountant --------------------------------------------------------- #
    @property
    def accountant(self):
        return self.engine.accountant

    def epsilon(self, delta: Optional[float] = None) -> float:
        """Cumulative epsilon of everything this client has ever trained (0.0 before the first DP step)."""
        d = float(delta if delta is not None else self.policy.target_delta)
        return float(self.engine.get_epsilon(delta=d)) if len(self.accountant) else 0.0

    def history(self) -> List[Tuple[float, float, int]]:
        """Accountant history ``[(noise_multiplier, sample_rate, num_steps), ...]``."""
        return [tuple(h) for h in self.accountant.history]

    def total_steps(self) -> int:
        return int(sum(h[2] for h in self.accountant.history))

    # --- model / privatisation ---------------------------------------------- #
    @staticmethod
    def validate_model(model: nn.Module) -> List[Exception]:
        """Opacus ``ModuleValidator.validate`` (e.g. flags BatchNorm). Empty list == DP compatible."""
        from opacus.validators import ModuleValidator
        return list(ModuleValidator.validate(model, strict=False))

    @classmethod
    def ensure_compatible(cls, model: nn.Module) -> nn.Module:
        """Return ``model`` itself when valid; otherwise ``ModuleValidator.fix`` (which returns a *copy*)."""
        from opacus.validators import ModuleValidator
        errors = cls.validate_model(model)
        if not errors:
            return model
        logger.warning("model not Opacus-compatible (%s) - applying ModuleValidator.fix", [str(e) for e in errors])
        fixed = ModuleValidator.fix(model)
        left = cls.validate_model(fixed)
        if left:
            raise ValueError(f"model still incompatible with Opacus after fix: {left}")
        return fixed

    def make_private(self, model: nn.Module, optimizer: torch.optim.Optimizer, data_loader: DataLoader, *,
                     noise_multiplier: Optional[float] = None, max_grad_norm: Optional[float] = None,
                     noise_seed: Optional[int] = None):
        """``PrivacyEngine.make_private`` with this manager's persistent accountant.

        Returns ``(GradSampleModule, DPOptimizer, DPDataLoader)``. Anything trained outside these objects is NOT private.
        """
        sigma = float(self.policy.noise_multiplier if noise_multiplier is None else noise_multiplier)
        clip = float(self.policy.max_grad_norm if max_grad_norm is None else max_grad_norm)
        if sigma <= 0 or clip <= 0:
            raise ValueError("noise_multiplier and max_grad_norm must be > 0 for a meaningful DP guarantee")
        dev = next(model.parameters()).device
        gen = None if self.secure_mode else torch.Generator(device=dev).manual_seed(self.seed if noise_seed is None else int(noise_seed))
        return self.engine.make_private(module=model, optimizer=optimizer, data_loader=data_loader, noise_multiplier=sigma,
                                        max_grad_norm=clip, poisson_sampling=True, noise_generator=gen)

    def resolve_config(self, fit_config: Optional[Mapping[str, Any]] = None, n_train: Optional[int] = None) -> Tuple[DPConfig, bool]:
        """Merge the server request with the local policy; returns ``(effective DPConfig, delta_adjusted)``.

        Never weaker than the local policy: sigma = max(policy, request), delta = min(policy, request); enabled if either side enabled it.
        """
        fc = dict(fit_config or {})
        enabled = self.policy.enabled or dp_requested(fc)
        # The local policy is a FLOOR, whether or not it is switched on: a (mis)configured or malicious server can
        # request stronger privacy but never weaker noise / a looser delta than this client agreed to.
        sigma = max(float(fc.get(CFG_SIGMA, self.policy.noise_multiplier)), self.policy.noise_multiplier)
        delta = min(float(fc.get(CFG_DELTA, self.policy.target_delta)), self.policy.target_delta)
        adjusted = False
        if n_train:
            delta, adjusted = resolve_delta(n_train, delta)
        eff = replace(self.policy, enabled=enabled, noise_multiplier=sigma,
                      max_grad_norm=float(fc.get(CFG_CLIP, self.policy.max_grad_norm)), target_delta=delta).validate()
        return eff, adjusted

    # --- training ----------------------------------------------------------- #
    def train_round(self, model: nn.Module, X_train: np.ndarray, *, epochs: int, batch_size: int, lr: float,
                    weight_decay: float = config.AE_WEIGHT_DECAY, proximal_mu: float = 0.0, device: torch.device,
                    seed: int = 0, server_round: int = 0, fit_config: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
        """``epochs`` of DP-SGD (AdamW + MSE; FedProx when ``proximal_mu > 0``) starting from ``model``'s weights.

        ``model`` is updated in place with the trained weights. Returns ``{train_loss, epsilon, delta, noise_multiplier,
        max_grad_norm, sample_rate, dp_steps, delta_adjusted}`` where epsilon is cumulative over ALL rounds so far.
        """
        n = len(X_train)
        if n == 0:
            raise ValueError("empty training set")
        cfg, adjusted = self.resolve_config(fit_config, n_train=n)
        if not cfg.enabled:
            raise RuntimeError("train_round called while DP is disabled")
        if adjusted:
            logger.warning("%s: requested delta >= 1/N_train (N=%d) -> using delta=%.3g", self.client_id, n, cfg.target_delta)
        self.n_train = n
        torch.manual_seed(int(seed) + self.seed)                      # Poisson sampling + dropout reproducibility

        work = self.ensure_compatible(copy.deepcopy(model).to(device).train()).train()   # Opacus rejects eval-mode modules (client model is in eval after evaluate())
        reference = [p.detach().clone() for p in work.parameters()] if proximal_mu > 0 else None
        opt = ProximalAdamW(work.parameters(), lr=lr, weight_decay=weight_decay, proximal_mu=proximal_mu, reference=reference)
        loader = DataLoader(TensorDataset(torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32))),
                            batch_size=int(batch_size), shuffle=True)
        gs_model, dp_opt, dp_loader = self.make_private(work, opt, loader, noise_multiplier=cfg.noise_multiplier,
                                                         max_grad_norm=cfg.max_grad_norm, noise_seed=int(seed) + self.seed)
        sample_rate = 1.0 / len(dp_loader)
        last_loss = float("nan")
        try:
            for ep in range(int(epochs)):
                tot, cnt = 0.0, 0
                for (xb,) in dp_loader:                                # variable-size Poisson batches (may be empty)
                    xb = xb.to(device)
                    dp_opt.zero_grad(set_to_none=True)
                    out = gs_model(xb)
                    # Empty Poisson batch: still take a (noise-only) step so the accountant stays exact.
                    loss = torch.mean((out - xb) ** 2) if len(xb) else out.sum() * 0.0
                    loss.backward()
                    dp_opt.step()
                    if len(xb):
                        tot += float(loss.detach()) * len(xb)
                        cnt += len(xb)
                last_loss = tot / max(cnt, 1)
                self.epoch_records.append({"round": int(server_round), "epoch": ep + 1, "epsilon": self.epsilon(cfg.target_delta),
                                           "delta": cfg.target_delta, "total_steps": self.total_steps(), "train_loss": last_loss})
        finally:
            close = getattr(gs_model, "_close", None)
            if callable(close):
                close()                                               # release Opacus hooks
        model.load_state_dict({k: v.detach().to(next(model.parameters()).device) for k, v in work.state_dict().items()}, strict=True)

        eps = self.epsilon(cfg.target_delta)
        rec = {"round": int(server_round), "epsilon": eps, "delta": cfg.target_delta, "noise_multiplier": cfg.noise_multiplier,
               "max_grad_norm": cfg.max_grad_norm, "sample_rate": sample_rate, "steps_this_round": int(epochs) * len(dp_loader),
               "total_steps": self.total_steps(), "n_train": n, "delta_adjusted": bool(adjusted), "accountant": cfg.accountant}
        self.round_records.append(rec)
        self._save_ledger()
        logger.info("%s round=%d sigma=%.2f C=%.2f q=%.4f eps=%.3f delta=%.2e", self.client_id, server_round,
                    cfg.noise_multiplier, cfg.max_grad_norm, sample_rate, eps, cfg.target_delta)
        return {"train_loss": float(last_loss), "epsilon": float(eps), "delta": float(cfg.target_delta),
                "noise_multiplier": float(cfg.noise_multiplier), "max_grad_norm": float(cfg.max_grad_norm),
                "sample_rate": float(sample_rate), "dp_steps": float(self.total_steps()), "delta_adjusted": float(adjusted)}

    # --- reporting / persistence -------------------------------------------- #
    def contract_rows(self) -> List[Dict[str, float]]:
        """``[{"round", "epsilon", "delta"}, ...]`` - the per-client entry of ``privacy/artifacts/privacy_report.json``."""
        return [{"round": r["round"], "epsilon": r["epsilon"], "delta": r["delta"]} for r in self.round_records]

    def _save_ledger(self) -> None:
        if not self.ledger_path:
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(json.dumps({"client_id": self.client_id, "history": self.history(), "rounds": self.round_records,
                                                "epochs": self.epoch_records}, indent=2))

    def _load_ledger(self) -> None:
        data = json.loads(self.ledger_path.read_text())
        self.accountant.history = [tuple(h) for h in data.get("history", [])]
        self.round_records, self.epoch_records = data.get("rounds", []), data.get("epochs", [])
        logger.info("%s: restored privacy ledger (%d steps)", self.client_id, self.total_steps())


def write_privacy_report(per_client_rows: Mapping[str, List[Mapping[str, float]]], path: Optional[Path] = None) -> Path:
    """Write ``privacy/artifacts/privacy_report.json`` = ``{client_id: [{"round", "epsilon", "delta"}]}``."""
    path = Path(path or (config.PRIVACY_ARTIFACTS_DIR / config.PRIVACY_REPORT_NAME))
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {cid: [{"round": int(r["round"]), "epsilon": float(r["epsilon"]), "delta": float(r["delta"])} for r in rows]
             for cid, rows in per_client_rows.items()}
    path.write_text(json.dumps(clean, indent=2))
    return path


def independent_epsilon(history: List[Tuple[float, float, int]], delta: float) -> float:
    """Recompute epsilon straight from the RDP analysis (no PrivacyEngine) - an independent audit cross-check."""
    from opacus.accountants.analysis import rdp as rdp_analysis
    from opacus.accountants.rdp import RDPAccountant
    orders = RDPAccountant.DEFAULT_ALPHAS
    total = None
    for sigma, q, steps in history:
        r = rdp_analysis.compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=orders)
        total = r if total is None else total + r
    if total is None:
        return 0.0
    eps, _ = rdp_analysis.get_privacy_spent(orders=orders, rdp=total, delta=delta)
    return float(eps)
