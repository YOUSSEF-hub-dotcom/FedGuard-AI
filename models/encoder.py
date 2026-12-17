"""Encoder-side helpers: latent extraction for clustering (the Encoder is the AE's front half)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import nn

from models.autoencoder import NetworkAutoencoder, extract_latents

__all__ = ["encoder_module", "extract_latents", "LatentEncoder"]


def encoder_module(model: NetworkAutoencoder) -> nn.Module:
    """The encoder ``nn.Sequential`` (63 -> 48 -> 24 -> 12), sharing weights with ``model``."""
    return model.encoder


class LatentEncoder:
    """Frozen numpy-in / numpy-out wrapper around a trained AE's encoder."""

    def __init__(self, model: NetworkAutoencoder, device: Optional[torch.device] = None):
        self.model = model.eval()
        self.device = device or next(model.parameters()).device

    @property
    def latent_dim(self) -> int:
        return self.model.latent_dim

    def __call__(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        return extract_latents(self.model, X, self.device, batch_size)
