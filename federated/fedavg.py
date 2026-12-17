"""FedAvg strategy builder (baseline): weighted by ``num_examples``; no proximal term."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

from flwr.common import ndarrays_to_parameters
from flwr.server.strategy import FedAvg

import config
from federated.logging_utils import LoggingMixin, RoundRecorder, weighted_average


class LoggedFedAvg(LoggingMixin, FedAvg):
    pass


def fit_config_fn(local_epochs: int, lr: float, batch_size: int, extra: Optional[Dict] = None) -> Callable[[int], Dict]:
    """Per-round fit config. ``extra`` (e.g. the Phase-5 ``dp_enabled`` / ``noise_multiplier`` / ``max_grad_norm`` /
    ``delta`` request) is merged into every round's config."""
    return lambda rnd: {"server_round": rnd, "local_epochs": local_epochs, "lr": lr, "batch_size": batch_size, **(extra or {})}


def build_fedavg(initial_parameters: List, *, local_epochs: int = config.FL_LOCAL_EPOCHS, lr: float = config.AE_LR,
                 batch_size: int = config.AE_BATCH_SIZE, num_clients: int = config.NUM_CLIENTS,
                 recorder: Optional[RoundRecorder] = None, extra_fit_config: Optional[Dict] = None,
                 min_fit_clients: Optional[int] = None, min_evaluate_clients: Optional[int] = None,
                 min_available_clients: Optional[int] = None) -> LoggedFedAvg:
    # Defaults preserve the project contract: all five clients are required.
    min_fit_clients = num_clients if min_fit_clients is None else int(min_fit_clients)
    min_evaluate_clients = num_clients if min_evaluate_clients is None else int(min_evaluate_clients)
    min_available_clients = num_clients if min_available_clients is None else int(min_available_clients)
    return LoggedFedAvg(
        fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=min_fit_clients, min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients, initial_parameters=ndarrays_to_parameters(initial_parameters),
        on_fit_config_fn=fit_config_fn(local_epochs, lr, batch_size, extra_fit_config),
        on_evaluate_config_fn=lambda rnd: {"server_round": rnd},
        fit_metrics_aggregation_fn=weighted_average, evaluate_metrics_aggregation_fn=weighted_average,
        recorder=recorder or RoundRecorder("fedavg"))
