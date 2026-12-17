"""Phase 5 runner: TLS + SecAgg+ + Opacus DP end-to-end, then the automated privacy audit.

    python -m privacy.run_privacy_checks --rounds 3 --strategy fedprox            # real data in data/clients/
    python -m privacy.run_privacy_checks --synthetic --rounds 3                    # no CICIDS2017 needed (tiny synthetic clients)

Writes ``evaluation/privacy_metrics.json``, ``evaluation/privacy_evaluation_report.md`` and the contract artifact
``privacy/artifacts/privacy_report.json`` (``{client_id: [{"round", "epsilon", "delta"}]}``). Exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import config
from privacy.audit import run_audit, write_outputs
from privacy.differential_privacy import DPConfig, write_privacy_report
from privacy.encryption import ensure_tls_materials
from privacy.secure_aggregation import SecAggConfig, run_secagg_simulation

logger = logging.getLogger("fedguard.privacy.run")


def run_checks(*, rounds: int = 3, strategy: str = "fedprox", clients_dir: Optional[Path] = None, schema_path: Optional[Path] = None,
               synthetic: bool = False, noise_multiplier: float = config.DP_NOISE_MULTIPLIER, max_grad_norm: float = config.DP_MAX_GRAD_NORM,
               delta: float = config.DP_TARGET_DELTA, local_epochs: int = config.FL_LOCAL_EPOCHS, batch_size: int = config.AE_BATCH_SIZE,
               mu: float = config.FL_PROXIMAL_MU, device: Optional[str] = None, max_train_rows: Optional[int] = None,
               certs_dir: Optional[Path] = None, eval_dir: Optional[Path] = None, artifacts_dir: Optional[Path] = None) -> Dict:
    from federated.common import initial_parameters
    from models.data import n_features as schema_n_features

    tmp = None
    if synthetic:
        from privacy.synthetic import make_synthetic_clients
        tmp = tempfile.TemporaryDirectory()
        clients_dir, schema_path = make_synthetic_clients(Path(tmp.name))
        batch_size = min(batch_size, 128)
    elif not (Path(clients_dir or config.CLIENTS_DIR) / "client_1" / "train.parquet").exists():
        raise SystemExit("data/clients/client_*/train.parquet not found - run Phases 1-2 first, or pass --synthetic")
    try:
        ensure_tls_materials(certs_dir)
        dp = DPConfig(enabled=True, noise_multiplier=noise_multiplier, max_grad_norm=max_grad_norm, target_delta=delta).validate()
        secagg = SecAggConfig(enabled=True, max_weight=min(config.SECAGG_MAX_WEIGHT, 1000.0) if synthetic else config.SECAGG_MAX_WEIGHT)
        res = run_secagg_simulation(strategy, rounds=rounds, local_epochs=local_epochs, mu=mu, batch_size=batch_size, clients_dir=clients_dir,
                                    schema_path=schema_path, device=device, max_train_rows=max_train_rows, secagg=secagg, dp=dp,
                                    history_path=Path(eval_dir or config.EVALUATION_DIR) / f"fl_history_privacy_{strategy}.json",
                                    record_plaintext=True, capture_masked=True)
        shapes = [p.shape for p in initial_parameters(schema_n_features(schema_path))]
        doc = run_audit(res, model_shapes=shapes, certs_dir=certs_dir,
                        dp_params={"n_features": schema_n_features(schema_path), "sigma": noise_multiplier, "max_grad_norm": max_grad_norm})
        doc["run"]["data_source"] = "synthetic Non-IID clients (smoke data, NOT CICIDS2017)" if synthetic else "data/clients (CICIDS2017 partitions)"
        paths = write_outputs(doc, eval_dir)
        rows: Dict[str, List] = {cid: c.dp.contract_rows() for cid, c in res["clients"].items() if c.dp}
        paths["privacy_report"] = write_privacy_report(rows, (Path(artifacts_dir) / config.PRIVACY_REPORT_NAME) if artifacts_dir else None)
        doc["outputs"] = {k: str(v) for k, v in paths.items()}
        return doc
    finally:
        if tmp:
            tmp.cleanup()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--strategy", choices=("fedavg", "fedprox"), default="fedprox")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--noise-multiplier", type=float, default=config.DP_NOISE_MULTIPLIER)
    ap.add_argument("--max-grad-norm", type=float, default=config.DP_MAX_GRAD_NORM)
    ap.add_argument("--delta", type=float, default=config.DP_TARGET_DELTA)
    ap.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.AE_BATCH_SIZE)
    ap.add_argument("--max-train-rows", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--certs-dir", default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    doc = run_checks(rounds=a.rounds, strategy=a.strategy, synthetic=a.synthetic, noise_multiplier=a.noise_multiplier,
                     max_grad_norm=a.max_grad_norm, delta=a.delta, local_epochs=a.local_epochs, batch_size=a.batch_size,
                     max_train_rows=a.max_train_rows, device=a.device, certs_dir=Path(a.certs_dir) if a.certs_dir else None)
    for k, v in doc["checks"].items():
        print(f"[{'PASS' if v['passed'] else 'FAIL'}] {k}: {v['detail']}")
    print("outputs:", doc["outputs"])
    return 0 if doc["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
