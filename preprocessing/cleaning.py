"""Phase 1 - dataset exploration & *stateless* base cleaning of CICIDS2017.

Everything here is row-/column-wise and never fits statistics that would be
applied to other rows, so it is safe to run on the full dataset before any
partitioning (no leakage). Scaling happens later, per client (Phase 2).
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def label_key(raw: object) -> str:
    """Return the normalised lookup key of a raw label.

    Lower-cases and collapses every run of non ``[a-z0-9]`` characters (spaces,
    hyphens, en-dashes, mojibake such as ``ï¿½``) into a single space.
    """
    return re.sub(r"[^a-z0-9]+", " ", str(raw).lower()).strip()


def normalize_label(raw: object) -> Optional[str]:
    """Map a raw CICIDS2017 label to its canonical class, or ``None`` if unmapped."""
    return config.LABEL_MAP.get(label_key(raw))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def read_raw_csv(path: Path) -> pd.DataFrame:
    """Read one CICIDS2017 CSV (cp1252, falling back to latin1) with stripped headers."""
    try:
        df = pd.read_csv(path, encoding="cp1252", low_memory=False)
    except UnicodeDecodeError:
        logger.warning("%s: cp1252 failed, falling back to latin1", path.name)
        df = pd.read_csv(path, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def _stratified_sample(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Sample ``frac`` of each class, keeping a minimum per class (rare attacks)."""
    parts = []
    for _, grp in df.groupby(config.LABEL_COL, observed=True, sort=False):
        n = len(grp)
        k = min(n, max(int(np.ceil(frac * n)), config.MIN_ROWS_PER_CLASS_WHEN_SAMPLING))
        parts.append(grp.sample(n=k, random_state=seed))
    return pd.concat(parts)


def load_and_prepare_file(
    path: Path,
    raw_counts: Counter,
    unmapped_counts: Counter,
    sample_frac: Optional[float],
    seed: int,
) -> pd.DataFrame:
    """Load a CSV, normalise labels, drop ID + unmapped rows, cast features to float32.

    ``raw_counts`` / ``unmapped_counts`` are updated in place for reporting.
    """
    df = read_raw_csv(path)
    if config.LABEL_COL not in df.columns:
        raise ValueError(f"{path.name}: no '{config.LABEL_COL}' column after stripping headers")

    # Identifier / leakage columns (if present).
    id_lower = {c.lower() for c in config.ID_COLUMNS}
    id_present = [c for c in df.columns if c.lower() in id_lower]
    if id_present:
        df = df.drop(columns=id_present)

    keys = df[config.LABEL_COL].map(label_key)
    raw_counts.update(keys.value_counts().to_dict())
    canonical = keys.map(config.LABEL_MAP)
    unmapped = canonical.isna()
    if unmapped.any():
        unmapped_counts.update(keys[unmapped].value_counts().to_dict())
    df = df.loc[~unmapped].copy()
    df[config.LABEL_COL] = pd.Categorical(
        canonical[~unmapped].to_numpy(), categories=config.CLASS_ORDER
    )

    feats = [c for c in df.columns if c != config.LABEL_COL]
    # Any non-numeric junk becomes NaN and is dropped with the non-finite rows.
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float32)

    if sample_frac is not None and sample_frac < 1.0:
        df = _stratified_sample(df, sample_frac, seed)
    logger.info("Loaded %-55s kept %9d rows (dropped IDs: %s)", path.name, len(df), id_present)
    return df


# --------------------------------------------------------------------------- #
# Column pruning helpers
# --------------------------------------------------------------------------- #
def find_constant_columns(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Columns with a single unique value (zero variance) over the whole frame."""
    X = df[cols].to_numpy()
    return [c for c, const in zip(cols, X.max(axis=0) == X.min(axis=0)) if const]


def find_duplicate_columns(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Columns whose values are identical to an earlier column (e.g. 'Fwd Header Length.1')."""
    seen: Dict[int, List[str]] = {}
    dups: List[str] = []
    for c in cols:
        arr = df[c].to_numpy()
        h = hash(arr.tobytes())
        if any(np.array_equal(arr, df[o].to_numpy()) for o in seen.get(h, [])):
            dups.append(c)
        else:
            seen.setdefault(h, []).append(c)
    return dups


def _class_dist(labels: pd.Series) -> Dict[str, int]:
    vc = labels.value_counts()
    return {c: int(vc.get(c, 0)) for c in config.CLASS_ORDER}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_cleaning(
    raw_dir: Path = config.RAW_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    sample_frac: Optional[float] = None,
    seed: int = config.RANDOM_SEED,
) -> Tuple[Path, Dict]:
    """Run the full Phase 1 pipeline.

    Outputs (in ``processed_dir``): the cleaned parquet, ``feature_schema.json`` and
    ``cleaning_report.json``. Returns ``(parquet_path, report_dict)``.
    """
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    raw_counts: Counter = Counter()
    unmapped_counts: Counter = Counter()
    frames = [load_and_prepare_file(f, raw_counts, unmapped_counts, sample_frac, seed) for f in files]

    ref_cols = list(frames[0].columns)
    for f, fr in zip(files, frames):
        if set(fr.columns) != set(ref_cols):
            raise ValueError(f"{f.name}: column set differs from {files[0].name}")
    df = pd.concat([fr[ref_cols] for fr in frames], ignore_index=True)
    del frames

    rows_raw = int(sum(raw_counts.values()))
    rows_mapped = len(df)
    feats = [c for c in df.columns if c != config.LABEL_COL]
    dist_mapped = _class_dist(df[config.LABEL_COL])

    # --- Inf / NaN ---------------------------------------------------------
    X = df[feats].to_numpy()
    n_nan_rows = int(np.isnan(X).any(axis=1).sum())
    n_inf_rows = int(np.isinf(X).any(axis=1).sum())
    finite = np.isfinite(X).all(axis=1)
    del X
    df = df.loc[finite].reset_index(drop=True)
    rows_after_nan = len(df)
    logger.info("Dropped %d rows with NaN/Inf (%d NaN rows, %d Inf rows)",
                rows_mapped - rows_after_nan, n_nan_rows, n_inf_rows)

    # --- Exact duplicates ----------------------------------------------------
    # Duplicates are detected on the FEATURE vector. Rows identical in features
    # but with different labels are ambiguous; keeping them would let the same
    # feature vector land in different clients/splits (hidden leakage). The
    # number of such label-conflicting rows is reported separately.
    n_full_dup = int(df.duplicated(keep="first").sum())
    dup_mask = df.duplicated(subset=feats, keep="first")
    n_feat_dup = int(dup_mask.sum())
    df = df.loc[~dup_mask].reset_index(drop=True)
    rows_after_dedup = len(df)
    logger.info("Dropped %d duplicate rows (%d label-conflicting)", n_feat_dup, n_feat_dup - n_full_dup)

    # --- Constant & duplicate columns -----------------------------------------
    const_cols = find_constant_columns(df, feats)
    feats = [c for c in feats if c not in const_cols]
    dup_cols = find_duplicate_columns(df, feats)
    feats = [c for c in feats if c not in dup_cols]
    df = df[feats + [config.LABEL_COL]]
    logger.info("Dropped constant cols: %s | duplicate cols: %s", const_cols, dup_cols)
    logger.info("Surviving features: %d", len(feats))

    df.insert(0, config.ROW_ID_COL, np.arange(len(df), dtype=np.int32))

    # --- Save -------------------------------------------------------------------
    parquet_path = processed_dir / config.CLEANED_PARQUET_NAME
    df.to_parquet(parquet_path, index=False)
    schema = {
        "features": feats,
        "n_features": len(feats),
        "dtype": config.FEATURE_DTYPE,
        "label_column": config.LABEL_COL,
        "row_id_column": config.ROW_ID_COL,
    }
    (processed_dir / config.FEATURE_SCHEMA_NAME).write_text(json.dumps(schema, indent=2))

    report = {
        "input_files": [f.name for f in files],
        "sample_frac": sample_frac,
        "rows_raw_total": rows_raw,
        "raw_label_counts_normalized": dict(sorted(raw_counts.items())),
        "unmapped_classes_dropped": dict(unmapped_counts),
        "rows_after_label_filter": rows_mapped,
        "rows_with_nan": n_nan_rows,
        "rows_with_inf": n_inf_rows,
        "rows_after_nonfinite_drop": rows_after_nan,
        "duplicate_rows_dropped": n_feat_dup,
        "label_conflicting_duplicates_dropped": n_feat_dup - n_full_dup,
        "rows_final": rows_after_dedup,
        "constant_columns_dropped": const_cols,
        "duplicate_columns_dropped": dup_cols,
        "n_features_final": len(feats),
        "class_distribution_before_cleaning": dist_mapped,
        "class_distribution_after_cleaning": _class_dist(df[config.LABEL_COL]),
    }
    (processed_dir / config.CLEANING_REPORT_NAME).write_text(json.dumps(report, indent=2))
    logger.info("Cleaned dataset -> %s (%d rows x %d features)", parquet_path, len(df), len(feats))
    return parquet_path, report
