"""Phase 2a - client partitioning and per-client Train/Val/Test splits.

All splitting happens on *unscaled* data and BEFORE any scaler is fitted.

Two independent switches decide how realistic the federation is
(``config.NORMAL_PARTITION_MODE`` / ``config.ATTACK_PARTITION_MODE``):

* ``normal_mode``
    - ``"iid"``: Normal rows are shuffled and cut into equal random chunks. Because ``train``
      is Normal-only, every client then trains on statistically identical data: the federation
      is IID *by construction* (legacy behaviour, kept for ablations).
    - ``"contiguous"``: Normal rows are sorted by ``row_id`` and cut into equal contiguous
      blocks. ``row_id`` follows the sorted source-file order, so every client holds a
      different slice of the capture => genuine covariate shift between clients.
* ``attack_mode``
    - ``"single_family"``: client i sees only one attack family in val/test (legacy).
    - ``"all_families"``: every attack family is spread evenly over all clients, so every
      client's val/test holds all families and all clients share the same attack prevalence.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Mapping, Optional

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


def _normal_chunks(normal: pd.DataFrame, n_clients: int, mode: str, rng: np.random.Generator):
    """Positional index chunks (into ``normal``) - one per client - for the chosen mode."""
    if mode == "iid":
        return np.array_split(rng.permutation(len(normal)), n_clients)
    order = np.argsort(normal[config.ROW_ID_COL].to_numpy(), kind="stable")
    return np.array_split(order, n_clients)


def _split_attacks_all_families(df: pd.DataFrame, clients: List[str], rng: np.random.Generator):
    """Spread every attack family evenly over ``clients``; each share is cut into val / test."""
    val: Dict[str, list] = {c: [] for c in clients}
    test: Dict[str, list] = {c: [] for c in clients}
    for family in config.CLASS_ORDER:
        if family == config.NORMAL:
            continue
        rows = df[df[config.LABEL_COL] == family]
        if len(rows) < 2 * len(clients):
            raise ValueError(f"attack family '{family}' has {len(rows)} rows; need >= {2 * len(clients)} "
                             "so every client gets at least one val and one test row")
        for client, chunk in zip(clients, np.array_split(rng.permutation(len(rows)), len(clients))):
            share = rows.iloc[chunk]
            n_va = _cut(len(share), config.VAL_ATTACK_FRAC)
            val[client].append(share.iloc[:n_va])
            test[client].append(share.iloc[n_va:])
    return {c: (pd.concat(val[c]), pd.concat(test[c])) for c in clients}


def partition_clients(
    df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
    client_attacks: Mapping[str, str] = config.CLIENT_ATTACKS,
    normal_mode: str = config.NORMAL_PARTITION_MODE,
    attack_mode: str = config.ATTACK_PARTITION_MODE,
) -> Dict[str, Splits]:
    """Split the cleaned dataset into clients with train/val/test (see module docstring for modes).

    * Normal rows -> ``len(client_attacks)`` disjoint, (almost) equal chunks, one per client
      (random chunks for ``normal_mode="iid"``, contiguous ``row_id`` blocks for ``"contiguous"``).
    * Each client's Normal chunk -> train / val / test (70/15/15 by default).
    * Attacks -> val / test (50/50 by default): one family per client (``"single_family"``) or every
      family spread over all clients (``"all_families"``).
    * ``train`` = Normal only; ``val`` / ``test`` = Normal + attacks.

    Returns ``{client: {"train": df, "val": df, "test": df}}`` with columns
    ``row_id, <features>, y, attack_category`` (features still UNSCALED).
    """
    if normal_mode not in config.NORMAL_PARTITION_MODES:
        raise ValueError(f"normal_mode must be one of {config.NORMAL_PARTITION_MODES}, got {normal_mode!r}")
    if attack_mode not in config.ATTACK_PARTITION_MODES:
        raise ValueError(f"attack_mode must be one of {config.ATTACK_PARTITION_MODES}, got {attack_mode!r}")
    rng = np.random.default_rng(seed)
    clients = list(client_attacks)

    normal = df[df[config.LABEL_COL] == config.NORMAL]
    normal_chunks = _normal_chunks(normal, len(clients), normal_mode, rng)
    shared_attacks = _split_attacks_all_families(df, clients, rng) if attack_mode == "all_families" else None

    result: Dict[str, Splits] = {}
    for client, chunk in zip(clients, normal_chunks):
        c_normal = normal.iloc[chunk]
        n = len(c_normal)
        order = rng.permutation(n)
        n_tr = _cut(n, config.TRAIN_NORMAL_FRAC)
        n_va = _cut(n, config.VAL_NORMAL_FRAC)
        tr_n = c_normal.iloc[order[:n_tr]]
        va_n = c_normal.iloc[order[n_tr:n_tr + n_va]]
        te_n = c_normal.iloc[order[n_tr + n_va:]]

        if shared_attacks is None:                       # legacy: one family per client
            family = client_attacks[client]
            c_attack = df[df[config.LABEL_COL] == family]
            if c_attack.empty:
                raise ValueError(f"{client}: no rows for attack family '{family}'")
            a_order = rng.permutation(len(c_attack))
            n_va_a = _cut(len(c_attack), config.VAL_ATTACK_FRAC)
            va_a = c_attack.iloc[a_order[:n_va_a]]
            te_a = c_attack.iloc[a_order[n_va_a:]]
        else:
            va_a, te_a = shared_attacks[client]

        empty = df.iloc[:0]
        result[client] = {
            "train": _assemble(tr_n, empty, rng),
            "val": _assemble(va_n, va_a, rng),
            "test": _assemble(te_n, te_a, rng),
        }
        logger.info("%s [%s/%s]: train=%d val=%d(+%d atk) test=%d(+%d atk)",
                    client, normal_mode, attack_mode, len(tr_n), len(va_n), len(va_a), len(te_n), len(te_a))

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


def write_partition_report(stats: List[dict], path: Path, normal_mode: Optional[str] = None,
                           attack_mode: Optional[str] = None) -> None:
    """Write ``partition_report.md`` summarising counts, Normal-vs-Attack ratios and family mix."""
    lines = ["# FedGuard AI - Client Partition Report", ""]
    if normal_mode or attack_mode:
        lines += [f"Partition modes: normal=`{normal_mode}`, attack=`{attack_mode}`.", ""]
    lines += [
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
    lines += ["", "## Totals across clients", "", "| Split | Normal | Attack | Attack % |", "|---|---:|---:|---:|"]
    for split, (n_norm, n_atk) in tot.items():
        tot_n = max(n_norm + n_atk, 1)
        lines.append(f"| {split} | {n_norm:,} | {n_atk:,} | {100 * n_atk / tot_n:.2f}% |")
    families = [f for f in config.CLASS_ORDER if f != config.NORMAL]
    lines += ["", "## Attack-family composition of the held-out test split", "",
              "| Client | " + " | ".join(families) + " |", "|---|" + "---:|" * len(families)]
    for st in stats:
        dist = st["splits"]["test"].get("class_distribution", {})
        lines.append(f"| {st['client']} | " + " | ".join(f"{dist.get(f, 0):,}" for f in families) + " |")
    lines += ["", "Train splits contain Normal traffic only (unsupervised training). "
              "Val/test keep labels for threshold calibration and offline evaluation only."]
    path.write_text("\n".join(lines) + "\n")
