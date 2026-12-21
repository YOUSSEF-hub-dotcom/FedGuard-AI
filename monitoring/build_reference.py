"""Build the per-client drift reference from the (scaled) Normal training split.

    python -m monitoring.build_reference --clients-dir data\\clients_v2 --artifacts-dir evaluation\\runs_v2\\seed_42\\artifacts\\local_only

Writes ``<artifacts-dir>/<client>/drift_reference.json`` for every client. Torch-free.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

import config
from monitoring.drift import REFERENCE_NAME, build_reference, save_reference


def build_for_client(client: str, clients_dir: Path, artifacts_dir: Path, schema_path: Path, bins: int = 10,
                     max_rows: int = 200_000) -> Path:
    names = list(json.loads(Path(schema_path).read_text(encoding="utf-8"))["features"])
    train = pd.read_parquet(Path(clients_dir) / client / "train.parquet", columns=names)
    if len(train) > max_rows:
        train = train.sample(max_rows, random_state=config.RANDOM_SEED)
    return save_reference(build_reference(train.to_numpy(), names, bins), Path(artifacts_dir) / client / REFERENCE_NAME)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clients-dir", default=str(config.CLIENTS_DIR))
    ap.add_argument("--artifacts-dir", default=str(config.ARTIFACTS_DIR))
    ap.add_argument("--schema", default=str(config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--clients", default=None, help="comma-separated (default: all five)")
    a = ap.parse_args(argv)
    for client in ([c for c in a.clients.split(",") if c] if a.clients else list(config.CLIENT_ATTACKS)):
        path = build_for_client(client, Path(a.clients_dir), Path(a.artifacts_dir), Path(a.schema), a.bins)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
