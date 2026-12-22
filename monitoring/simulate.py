"""Replay traffic against a RUNNING API and show how the monitoring metrics react (drift vs attack demo).

    python -m monitoring.simulate --api http://localhost:8000 --client client_1 --other-client client_3 ^
        --clients-dir data\\clients_v2 --cleaned data\\processed\\cleaned_cicids2017.parquet

Phases (each sends ``--flows`` flows, more than the monitor's rolling window so every reading reflects one phase):
  baseline    the client's own Normal test traffic                      -> flag rate ~ the calibrated 5 %, low PSI
  other_site  another client's Normal traffic scored by this client's   -> the cross-client study predicts a
              model (raw flows, so the API applies THIS client's scaler)   roughly doubled flag rate and higher PSI
  attack      own Normal traffic with ``--attack-share`` attack flows   -> high flag rate
The script reads ``/metrics`` after each phase; it needs the drift reference (``python -m monitoring.build_reference``)
for the PSI columns. Flows are RAW features (looked up by row_id in the cleaned parquet), as a real sensor would send.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

import config

PHASES = ("baseline", "other_site", "attack")


def load_raw_flows(clients_dir: Path, cleaned_path: Path, clients: Sequence[str],
                   features: Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Raw feature rows of each client's TEST split plus a boolean attack mask, looked up by row_id.

    The cleaned parquet (~1.3 GB in memory) is read ONCE and only the needed rows are kept.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    tests = {c: pd.read_parquet(Path(clients_dir) / c / "test.parquet", columns=[config.ROW_ID_COL, config.Y_COL]) for c in clients}
    wanted = np.unique(np.concatenate([t[config.ROW_ID_COL].to_numpy() for t in tests.values()]))
    table = pq.read_table(cleaned_path, columns=[config.ROW_ID_COL] + list(features))
    positions = pd.Index(table[config.ROW_ID_COL].to_numpy()).get_indexer(wanted)
    if (positions < 0).any():
        raise KeyError(f"{int((positions < 0).sum())} test row_ids are missing from {cleaned_path}")
    subset = table.take(pa.array(positions)).to_pandas().set_index(config.ROW_ID_COL)
    del table
    return {c: (subset.loc[t[config.ROW_ID_COL].to_numpy(), list(features)].to_numpy(dtype=np.float64),
                t[config.Y_COL].to_numpy().astype(bool)) for c, t in tests.items()}


def build_phases(own: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray], n: int,
                 attack_share: float = 0.3, seed: int = 0) -> dict[str, np.ndarray]:
    """Flow matrices for the three phases (each ``n`` rows, sampled with replacement if a pool is too small)."""
    rng = np.random.default_rng(seed)
    pick = lambda pool, k: pool[rng.choice(len(pool), k, replace=len(pool) < k)]
    own_raw, own_attack = own
    other_raw, other_attack = other
    n_attack = int(round(attack_share * n))
    mixed = np.vstack([pick(own_raw[~own_attack], n - n_attack), pick(own_raw[own_attack], n_attack)])
    return {"baseline": pick(own_raw[~own_attack], n), "other_site": pick(other_raw[~other_attack], n),
            "attack": mixed[rng.permutation(len(mixed))]}


def parse_metrics(text: str, client: str) -> dict[str, Optional[float]]:
    """Pick this client's monitoring gauges out of a Prometheus text exposition."""
    from prometheus_client.parser import text_string_to_metric_families
    wanted = {"fedguard_flag_rate": "flag_rate", "fedguard_feature_psi_max": "psi_max", "fedguard_features_drifted": "features_drifted",
              "fedguard_hybrid_score_p95": "score_p95", "fedguard_window_flows": "window_flows", "fedguard_target_flag_rate": "target"}
    out: dict[str, Optional[float]] = {v: None for v in wanted.values()}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            key = wanted.get(sample.name)
            if key and sample.labels.get("client", client) == client:
                out[key] = float(sample.value)
    return out


def run_demo(post: Callable[..., Any], get: Callable[..., Any], client: str, phases: Mapping[str, np.ndarray],
             batch_size: int = 250) -> list[dict]:
    """Send every phase in batches to ``/api/v1/predict`` and read the gauges afterwards."""
    rows = []
    for name, flows in phases.items():
        flagged = 0
        for start in range(0, len(flows), batch_size):
            response = post("/api/v1/predict", json={"client_id": client, "flows": flows[start:start + batch_size].tolist()})
            if response.status_code != 200:
                raise RuntimeError(f"{name}: predict failed ({response.status_code}): {response.text[:200]}")
            flagged += int(response.json()["suspicious_flows"])
        rows.append({"phase": name, "flows": int(len(flows)), "flagged_share_sent": flagged / len(flows),
                     **parse_metrics(get("/metrics").text, client)})
    return rows


def render(rows: Sequence[Mapping[str, Any]], client: str) -> str:
    f = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
    L = [f"Drift / attack demo for {client} (target flag rate on Normal traffic: {f(rows[0].get('target'))})", "",
         "| phase | flows sent | share flagged (sent) | rolling flag rate | max feature PSI | features PSI>0.25 | score p95 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['phase']} | {r['flows']} | {f(r['flagged_share_sent'])} | {f(r['flag_rate'])} | {f(r['psi_max'])} | "
                 f"{'n/a' if r['features_drifted'] is None else int(r['features_drifted'])} | {f(r['score_p95'])} |")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    import httpx
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--client", default="client_1")
    ap.add_argument("--other-client", default="client_3", help="the 'new site' whose Normal traffic is sent to --client's model")
    ap.add_argument("--clients-dir", default=str(config.CLIENTS_DIR))
    ap.add_argument("--cleaned", default=str(config.PROCESSED_DIR / config.CLEANED_PARQUET_NAME))
    ap.add_argument("--schema", default=str(config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME))
    ap.add_argument("--flows", type=int, default=2500, help="flows per phase (> the monitor window of 2000)")
    ap.add_argument("--batch-size", type=int, default=250)
    ap.add_argument("--attack-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    ap.add_argument("--out", default=None, help="also write the table to this file")
    a = ap.parse_args(argv)
    features = list(json.loads(Path(a.schema).read_text(encoding="utf-8"))["features"])
    loaded = load_raw_flows(Path(a.clients_dir), Path(a.cleaned), [a.client, a.other_client], features)
    phases = build_phases(loaded[a.client], loaded[a.other_client], a.flows, a.attack_share, a.seed)
    with httpx.Client(base_url=a.api, timeout=120.0) as http:
        text = render(run_demo(http.post, http.get, a.client, phases, a.batch_size), a.client)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
