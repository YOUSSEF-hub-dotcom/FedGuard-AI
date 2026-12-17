"""Tiny synthetic Non-IID client partitions in the exact Phase-2 layout (used when the real CICIDS2017 partitions are absent)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

import config


def make_synthetic_clients(root: Path, n_features: int = 63, n_train: int = 600, n_val_normal: int = 300, n_val_attack: int = 150) -> Tuple[Path, Path]:
    """Write ``root/clients/client_i/{train,val,test}.parquet`` + ``root/processed/feature_schema.json``; returns (clients_dir, schema_path)."""
    root = Path(root)
    feats = [f"feat_{i}" for i in range(n_features)]
    (root / "processed").mkdir(parents=True, exist_ok=True)
    schema = root / "processed" / config.FEATURE_SCHEMA_NAME
    schema.write_text(json.dumps({"features": feats, "n_features": n_features, "dtype": "float32", "label_column": "Label",
                                  "row_id_column": "row_id"}))

    def normal(rng, n, mu, scales):
        X = rng.normal(0, 1, (n, n_features)) * scales
        X[: n // 2] += mu
        return X

    for i, (cid, family) in enumerate(config.CLIENT_ATTACKS.items()):
        rng = np.random.default_rng(i)
        scales, mu = rng.uniform(0.5, 1.5, n_features), rng.normal(0, 1.0, n_features)
        shift = rng.choice([-1.0, 1.0], n_features) * rng.uniform(4, 8, n_features)
        d = root / "clients" / cid
        d.mkdir(parents=True, exist_ok=True)
        for split, nn_, na in (("train", n_train, 0), ("val", n_val_normal, n_val_attack), ("test", n_val_normal, n_val_attack)):
            parts, y, cat = [normal(rng, nn_, mu, scales)], [0] * nn_, ["Normal"] * nn_
            if na:
                parts.append(normal(rng, na, mu, scales) + shift)
                y += [1] * na
                cat += [family] * na
            df = pd.DataFrame(np.concatenate(parts).astype(np.float32), columns=feats)
            df.insert(0, config.ROW_ID_COL, np.arange(len(df), dtype=np.int32))
            df[config.Y_COL] = np.array(y, dtype=np.int8)
            df[config.ATTACK_CAT_COL] = cat
            df.to_parquet(d / f"{split}.parquet", index=False)
    return root / "clients", schema
