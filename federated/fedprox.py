"""FedProx strategy builder: identical to FedAvg aggregation, but the server ships ``proximal_mu`` in every
fit config; clients add ``mu/2 * ||w - w_global||^2`` to their local loss (see ``federated.common.local_train``)."""
from __future__ import annotations

from typing import Dict, List, Optional

from flwr.common import ndarrays_to_parameters
from flwr.server.strategy import FedProx

import config
from federated.fedavg import fit_config_fn
from federated.logging_utils import LoggingMixin, RoundRecorder, weighted_average


class LoggedFedProx(LoggingMixin, FedProx):
    pass


def build_fedprox(initial_parameters: List, *, mu: float = config.FL_PROXIMAL_MU, local_epochs: int = config.FL_LOCAL_EPOCHS,
                  lr: float = config.AE_LR, batch_size: int = config.AE_BATCH_SIZE, num_clients: int = config.NUM_CLIENTS,
                  recorder: Optional[RoundRecorder] = None, extra_fit_config: Optional[Dict] = None,
                  min_fit_clients: Optional[int] = None, min_evaluate_clients: Optional[int] = None,
                  min_available_clients: Optional[int] = None) -> LoggedFedProx:
    if mu <= 0:
        raise ValueError("FedProx needs proximal_mu > 0 (use FedAvg for mu = 0)")
    min_fit_clients = num_clients if min_fit_clients is None else int(min_fit_clients)
    min_evaluate_clients = num_clients if min_evaluate_clients is None else int(min_evaluate_clients)
    min_available_clients = num_clients if min_available_clients is None else int(min_available_clients)
    return LoggedFedProx(
        fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=min_fit_clients, min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients, initial_parameters=ndarrays_to_parameters(initial_parameters),
        on_fit_config_fn=fit_config_fn(local_epochs, lr, batch_size, extra_fit_config),
        on_evaluate_config_fn=lambda rnd: {"server_round": rnd},
        fit_metrics_aggregation_fn=weighted_average, evaluate_metrics_aggregation_fn=weighted_average,
        proximal_mu=mu, recorder=recorder or RoundRecorder("fedprox"))
