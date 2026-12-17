"""Phase 2a - Non-IID client partitioning and per-client Train/Val/Test splits.

All splitting happens on *unscaled* data and BEFORE any scaler is fitted.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)

Splits = Dict[str, pd.DataFrame]  # keys: "train", "val", "test"


def _cut(n: int, frac_a: float) -> int:
    """Number of items going to the first part of an ``n``-item split."""
    return int(round(n * frac_a))


def _assemble(normal: pd.DataFrame, attack: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Concatenate normal + attack rows, add ``y`` / ``attack_category``, shuffle."""
    normal, attack = normal.copy(), attack.copy()
    normal[config.Y_COL] = np.int8(0)
    attack[config.Y_COL] = np.int8(1)
    parts = [normal, attack]
    out = pd.concat(parts, ignore_index=True)
    out[config.ATTACK_CAT_COL] = out[config.LABEL_COL].astype(str)
    out = out.drop(columns=[config.LABEL_COL])
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def partition_clients(
    df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
    client_attacks: Mapping[str, str] = config.CLIENT_ATTACKS,
) -> Dict[str, Splits]:
    """Split the cleaned dataset into 5 Non-IID clients with train/val/test.

    * Normal rows -> shuffled and cut into ``len(client_attacks)`` disjoint,
      (almost) equal chunks, one per client.
    * Each client's Normal chunk -> train / val / test (70/15/15 by default).
    * Each client's attack family -> val / test (50/50 by default).
    * ``train`` = Normal only; ``val`` / ``test`` = Normal + attacks.

    Returns ``{client: {"train": df, "val": df, "test": df}}`` with columns
    ``row_id, <features>, y, attack_category`` (features still UNSCALED).
    """
    rng = np.random.default_rng(seed)
    clients = list(client_attacks)

    normal = df[df[config.LABEL_COL] == config.NORMAL]
    normal_chunks = np.array_split(rng.permutation(len(normal)), len(clients))

    result: Dict[str, Splits] = {}
    for client, chunk in zip(clients, normal_chunks):
        family = client_attacks[client]
        c_normal = normal.iloc[chunk]
        n = len(c_normal)
        order = rng.permutation(n)
        n_tr = _cut(n, config.TRAIN_NORMAL_FRAC)
        n_va = _cut(n, config.VAL_NORMAL_FRAC)
        tr_n = c_normal.iloc[order[:n_tr]]
        va_n = c_normal.iloc[order[n_tr:n_tr + n_va]]
        te_n = c_normal.iloc[order[n_tr + n_va:]]

        c_attack = df[df[config.LABEL_COL] == family]
        if c_attack.empty:
            raise ValueError(f"{client}: no rows for attack family '{family}'")
        a_order = rng.permutation(len(c_attack))
        n_va_a = _cut(len(c_attack), config.VAL_ATTACK_FRAC)
        va_a = c_attack.iloc[a_order[:n_va_a]]
        te_a = c_attack.iloc[a_order[n_va_a:]]

        empty = c_attack.iloc[:0]
        result[client] = {
            "train": _assemble(tr_n, empty, rng),
            "val": _assemble(va_n, va_a, rng),
            "test": _assemble(te_n, te_a, rng),
        }
        logger.info("%s (%s): train=%d val=%d(+%d atk) test=%d(+%d atk)",
                    client, family, len(tr_n), len(va_n), len(va_a), len(te_n), len(te_a))

    _assert_disjoint(result)
    return result


def _assert_disjoint(parts: Dict[str, Splits]) -> None:
    """Raise if any ``row_id`` appears twice across clients / splits."""
    ids = np.concatenate([s[config.ROW_ID_COL].to_numpy() for sp in parts.values() for s in sp.values()])
    if len(np.unique(ids)) != len(ids):
        raise AssertionError("Row overlap detected across clients/splits")
    for sp in parts.values():
        if (sp["train"][config.Y_COL] != 0).any():
            raise AssertionError("Non-normal row in a train split")


def write_partition_report(stats: List[dict], path: Path) -> None:
    """Write ``partition_report.md`` summarising counts and Normal-vs-Attack ratios."""
    lines = [
        "# FedGuard AI - Client Partition Report", "",
        "| Client | Attack family | Split | Rows | Normal | Attack | Attack % |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    tot = {s: [0, 0] for s in ("train", "val", "test")}
    for st in stats:
        for split in ("train", "val", "test"):
            d = st["splits"][split]
            n_norm, n_atk = d["n_normal"], d["n_attack"]
            tot[split][0] += n_norm
            tot[split][1] += n_atk
            lines.append(f"| {st['client']} | {st['attack_family']} | {split} | {d['n_rows']:,} | "
                         f"{n_norm:,} | {n_atk:,} | {100 * d['attack_ratio']:.2f}% |")
    lines += ["", "## Totals across clients", "",
              "| Split | Normal | Attack | Attack % |", "|---|---:|---:|---:|"]
    for split, (n_norm, n_atk) in tot.items():
        tot_n = max(n_norm + n_atk, 1)
        lines.append(f"| {split} | {n_norm:,} | {n_atk:,} | {100 * n_atk / tot_n:.2f}% |")
    lines += ["", "Train splits contain Normal traffic only (unsupervised training). "
              "Val/test keep labels for threshold calibration and offline evaluation only."]
    path.write_text("\n".join(lines) + "\n")
