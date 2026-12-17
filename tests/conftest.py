"""Synthetic Non-IID 5-client dataset in the exact Phase-2 layout (no CICIDS2017 files needed)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import config

N_FEAT = 63


def _normal(rng, n, mu, scales):
    X = rng.normal(0, 1, (n, N_FEAT)) * scales
    X[: n // 2] += mu                                   # two normal modes (dense clusters)
    return X


def _write_client(root: Path, cid: str, family: str, seed: int, feats, n_train=600, n_vn=300, n_va=150):
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.5, 1.5, N_FEAT)
    mu = rng.normal(0, 1.0, N_FEAT)                     # client-specific normal profile (Non-IID)
    shift = rng.choice([-1.0, 1.0], N_FEAT) * rng.uniform(4, 8, N_FEAT)
    d = root / "clients" / cid
    d.mkdir(parents=True, exist_ok=True)
    for split, nn_, na in (("train", n_train, 0), ("val", n_vn, n_va), ("test", n_vn, n_va)):
        parts, y, cat = [_normal(rng, nn_, mu, scales)], [0] * nn_, ["Normal"] * nn_
        if na:
            parts.append(_normal(rng, na, mu, scales) + shift)
            y += [1] * na
            cat += [family] * na
        X = np.concatenate(parts).astype(np.float32)
        X[0, 0] = 5e8 if split == "val" else X[0, 0]    # heavy-tail outlier: loader must clip it
        df = pd.DataFrame(X, columns=feats)
        df.insert(0, config.ROW_ID_COL, np.arange(len(X), dtype=np.int32))
        df[config.Y_COL] = np.array(y, dtype=np.int8)
        df[config.ATTACK_CAT_COL] = cat
        df.to_parquet(d / f"{split}.parquet", index=False)


@pytest.fixture(scope="session")
def synth(tmp_path_factory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("fedguard_synth")
    feats = [f"feat_{i}" for i in range(N_FEAT)]
    (root / "processed").mkdir()
    schema = {"features": feats, "n_features": N_FEAT, "dtype": "float32", "label_column": "Label", "row_id_column": "row_id"}
    (root / "processed" / "feature_schema.json").write_text(json.dumps(schema))
    for i, (cid, fam) in enumerate(config.CLIENT_ATTACKS.items()):
        _write_client(root, cid, fam, seed=i, feats=feats)
    return SimpleNamespace(root=root, clients_dir=root / "clients", schema_path=root / "processed" / "feature_schema.json",
                           features=feats, n_features=N_FEAT)
