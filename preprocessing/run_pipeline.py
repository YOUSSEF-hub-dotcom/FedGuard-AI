"""End-to-end CLI for Phase 1 (cleaning) and Phase 2 (partition + local scaling).

Examples
--------
    python -m preprocessing.run_pipeline --sample-frac 0.02      # quick smoke test
    python -m preprocessing.run_pipeline                         # full dataset
    python -m preprocessing.run_pipeline --stage partition       # reuse cleaned parquet
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python preprocessing/run_pipeline.py`

import pandas as pd  # noqa: E402

import config  # noqa: E402
from preprocessing.cleaning import run_cleaning  # noqa: E402
from preprocessing.partitioning import partition_clients, write_partition_report  # noqa: E402
from preprocessing.scaling import (compute_client_stats, save_client_artifacts, scale_client_splits,  # noqa: E402
                                   scaler_label)

logger = logging.getLogger("fedguard.pipeline")


def run_partitioning(processed_dir: Path, clients_dir: Path, seed: int,
                     normal_mode: str = config.NORMAL_PARTITION_MODE,
                     attack_mode: str = config.ATTACK_PARTITION_MODE) -> List[dict]:
    """Phase 2: partition cleaned data, scale locally, save all client artifacts."""
    schema = json.loads((processed_dir / config.FEATURE_SCHEMA_NAME).read_text())
    feats: List[str] = schema["features"]
    df = pd.read_parquet(processed_dir / config.CLEANED_PARQUET_NAME)
    parts = partition_clients(df, seed=seed, normal_mode=normal_mode, attack_mode=attack_mode)
    del df

    all_stats = []
    for client, splits in parts.items():
        scaled, scaler = scale_client_splits(splits, feats)
        family = config.CLIENT_ATTACKS[client] if attack_mode == "single_family" else "ALL"
        stats = compute_client_stats(client, family, scaled, feats, scaler_label())
        save_client_artifacts(clients_dir / client, scaled, scaler, stats)
        all_stats.append(stats)
        logger.info("Saved %s -> %s", client, clients_dir / client)
    write_partition_report(all_stats, clients_dir / config.PARTITION_REPORT_NAME, normal_mode, attack_mode)
    (clients_dir / config.PARTITION_CONFIG_NAME).write_text(
        json.dumps({"normal_mode": normal_mode, "attack_mode": attack_mode, "seed": seed,
                    "scaler": scaler_label(), "scaled_clip": config.SCALED_CLIP}, indent=2) + "\n")
    return all_stats


def run_all(
    raw_dir: Path = config.RAW_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    clients_dir: Path = config.CLIENTS_DIR,
    sample_frac: Optional[float] = None,
    seed: int = config.RANDOM_SEED,
    stage: str = "all",
    normal_mode: str = config.NORMAL_PARTITION_MODE,
    attack_mode: str = config.ATTACK_PARTITION_MODE,
) -> None:
    """Run the requested stage(s): ``clean``, ``partition`` or ``all``."""
    clients_dir.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "clean"):
        run_cleaning(raw_dir, processed_dir, sample_frac=sample_frac, seed=seed)
    if stage in ("all", "partition"):
        run_partitioning(processed_dir, clients_dir, seed, normal_mode, attack_mode)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="FedGuard AI preprocessing (Phases 1 & 2)")
    ap.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    ap.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    ap.add_argument("--clients-dir", type=Path, default=config.CLIENTS_DIR)
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="Stratified per-class sample fraction in (0,1] for smoke tests")
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--stage", choices=["all", "clean", "partition"], default="all")
    ap.add_argument("--normal-mode", choices=config.NORMAL_PARTITION_MODES, default=config.NORMAL_PARTITION_MODE,
                    help="iid = random Normal chunks (legacy); contiguous = row_id blocks (real covariate shift)")
    ap.add_argument("--attack-mode", choices=config.ATTACK_PARTITION_MODES, default=config.ATTACK_PARTITION_MODE,
                    help="single_family = legacy; all_families = every family in every client's val/test")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)
    if args.sample_frac is not None and not 0 < args.sample_frac <= 1:
        ap.error("--sample-frac must be in (0, 1]")

    logging.basicConfig(level=args.log_level.upper(),
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    t0 = time.time()
    run_all(args.raw_dir, args.processed_dir, args.clients_dir, args.sample_frac, args.seed, args.stage,
            args.normal_mode, args.attack_mode)
    logger.info("Done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
