"""Tests for Phases 1-2: schemas, zero NaN/Inf, float32 and anti-leakage guarantees.

A small synthetic CICIDS2017-like dataset is generated (inf/NaN, duplicates, constant and
duplicated columns, ID columns, mojibake labels, Bot/Infiltration) so the suite is fast and
independent of the real 2.8M-row files.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import pytest

import config
from preprocessing.cleaning import normalize_label
from preprocessing.partitioning import partition_clients
from preprocessing.run_pipeline import run_all
from preprocessing.scaling import build_scaler, signed_expm1, signed_log1p

CLIENTS = list(config.CLIENT_ATTACKS)
SPLITS = ("train", "val", "test")
WEB = "Web Attack \u00ef\u00bf\u00bd "  # what cp1252 shows for the broken en-dash

LABEL_COUNTS = {
    "BENIGN": 4000,
    "DoS Hulk": 300, "DoS GoldenEye": 100, "DoS slowloris": 60, "DoS Slowhttptest": 40, "Heartbleed": 11,
    "DDoS": 400, "PortScan": 400, "FTP-Patator": 150, "SSH-Patator": 150,
    WEB + "Brute Force": 120, WEB + "XSS": 80, WEB + "Sql Injection": 20,
    "Bot": 30, "Infiltration": 8,
}
FEATURES = [" Destination Port", " Flow Duration", "Total Fwd Packets", " Flow Bytes/s", " Pkt Len Mean", " IAT Std"]


def _make_csv(path: Path, labels: list, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = len(labels)
    df = pd.DataFrame({c: rng.lognormal(mean=i, sigma=1.5, size=n) for i, c in enumerate(FEATURES)})
    df[" Const Col"] = 0.0
    df[" Copy Col"] = df[" Flow Duration"]
    df[" Flow Bytes/s"] = df[" Flow Bytes/s"].astype(float)
    df.loc[df.index[:3], " Flow Bytes/s"] = np.inf
    df.loc[df.index[3:5], " IAT Std"] = np.nan
    df.insert(0, "Flow ID", [f"f{seed}-{i}" for i in range(n)])
    df.insert(1, " Timestamp", "7/7/2017 8:59")
    df[" Label"] = labels
    df = pd.concat([df, df.iloc[10:20]], ignore_index=True)  # exact duplicates
    df.to_csv(path, index=False, encoding="cp1252")


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> Dict[str, Path]:
    root = tmp_path_factory.mktemp("fedguard")
    raw, processed, clients = root / "raw", root / "processed", root / "clients"
    raw.mkdir()
    labels = [l for l, n in LABEL_COUNTS.items() for _ in range(n)]
    rng = np.random.default_rng(0)
    labels = list(np.array(labels, dtype=object)[rng.permutation(len(labels))])
    half = len(labels) // 2
    _make_csv(raw / "day1.csv", labels[:half], 1)
    _make_csv(raw / "day2.csv", labels[half:], 2)
    run_all(raw, processed, clients)
    return {"raw": raw, "processed": processed, "clients": clients}


@pytest.fixture(scope="module")
def schema(pipeline) -> dict:
    return json.loads((pipeline["processed"] / config.FEATURE_SCHEMA_NAME).read_text())


@pytest.fixture(scope="module")
def cleaned(pipeline) -> pd.DataFrame:
    return pd.read_parquet(pipeline["processed"] / config.CLEANED_PARQUET_NAME)


def _load(pipeline, client: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(pipeline["clients"] / client / f"{split}.parquet")


# ------------------------------- Phase 1 ------------------------------------ #
@pytest.mark.parametrize("raw,expected", [
    ("BENIGN", "Normal"), ("DoS Hulk", "DoS"), ("Heartbleed", "DoS"), ("DDoS", "DDoS"),
    ("PortScan", "PortScan"), ("FTP-Patator", "Brute Force"), ("SSH-Patator", "Brute Force"),
    ("Web Attack \u2013 XSS", "Web Attacks"), ("Web Attack - Sql Injection", "Web Attacks"),
    ("Web Attack \u00ef\u00bf\u00bd Brute Force", "Web Attacks"), ("  BENIGN ", "Normal"),
    ("Bot", None), ("Infiltration", None),
])
def test_label_normalization(raw, expected):
    assert normalize_label(raw) == expected


def test_cleaning_output(cleaned, schema, pipeline):
    feats = schema["features"]
    assert list(cleaned.columns) == [config.ROW_ID_COL] + feats + [config.LABEL_COL]
    X = cleaned[feats].to_numpy()
    assert np.isfinite(X).all(), "NaN/Inf survived cleaning"
    assert not cleaned.duplicated(subset=feats).any(), "duplicate feature rows survived"
    assert cleaned[config.ROW_ID_COL].is_unique
    assert (X.max(0) != X.min(0)).all(), "constant column survived"
    for gone in ("Const Col", "Copy Col", "Flow ID", "Timestamp"):
        assert gone not in feats
    assert set(cleaned[config.LABEL_COL].astype(str)) <= set(config.CLASS_ORDER)
    report = json.loads((pipeline["processed"] / config.CLEANING_REPORT_NAME).read_text())
    assert set(report["unmapped_classes_dropped"]) == {"bot", "infiltration"}
    assert report["rows_final"] == len(cleaned)
    assert report["rows_with_inf"] > 0 and report["duplicate_rows_dropped"] > 0


def test_feature_names_stripped(schema):
    assert all(f == f.strip() for f in schema["features"])


# ------------------------------- Phase 2 ------------------------------------ #
def test_zero_row_overlap_across_clients_and_splits(pipeline):
    ids = [set(_load(pipeline, c, s)[config.ROW_ID_COL]) for c in CLIENTS for s in SPLITS]
    assert sum(len(i) for i in ids) == len(set().union(*ids)), "row appears in more than one split/client"


def test_no_feature_vector_shared_between_clients(pipeline, cleaned, schema):
    """Row-id disjointness + feature-level dedup => no identical raw vector in 2 clients."""
    feats = schema["features"]
    owner: Dict[int, str] = {}
    for c in CLIENTS:
        for s in SPLITS:
            for rid in _load(pipeline, c, s)[config.ROW_ID_COL]:
                owner[rid] = c
    sub = cleaned.set_index(config.ROW_ID_COL).loc[list(owner)]
    sub["client"] = pd.Series(owner)
    assert (sub.groupby(list(feats))["client"].nunique() == 1).all()


def test_train_is_normal_only(pipeline):
    for c in CLIENTS:
        tr = _load(pipeline, c, "train")
        assert (tr[config.Y_COL] == 0).all()
        assert (tr[config.ATTACK_CAT_COL] == config.NORMAL).all()


def test_val_test_contain_all_attack_families_by_default(pipeline):
    families = {f for f in config.CLASS_ORDER if f != config.NORMAL}
    for c in CLIENTS:
        for s in ("val", "test"):
            df = _load(pipeline, c, s)
            assert set(df[config.Y_COL]) == {0, 1}
            assert set(df[config.ATTACK_CAT_COL]) == {config.NORMAL} | families
            assert ((df[config.Y_COL] == 1) == (df[config.ATTACK_CAT_COL] != config.NORMAL)).all()


def test_legacy_single_family_mode_still_available(cleaned):
    parts = partition_clients(cleaned, seed=7, normal_mode="iid", attack_mode="single_family")
    for c, fam in config.CLIENT_ATTACKS.items():
        for s in ("val", "test"):
            assert set(parts[c][s][config.ATTACK_CAT_COL]) == {config.NORMAL, fam}


def test_all_families_attack_prevalence_is_similar_across_clients(cleaned):
    parts = partition_clients(cleaned, seed=7)
    ratios = [parts[c]["test"][config.Y_COL].mean() for c in CLIENTS]
    assert max(ratios) - min(ratios) < 0.02


def test_every_attack_row_assigned_to_exactly_one_client_split(cleaned):
    parts = partition_clients(cleaned, seed=7)
    ids = np.concatenate([parts[c][s].loc[parts[c][s][config.Y_COL] == 1, config.ROW_ID_COL].to_numpy()
                          for c in CLIENTS for s in ("val", "test")])
    expected = cleaned.loc[cleaned[config.LABEL_COL] != config.NORMAL, config.ROW_ID_COL].to_numpy()
    assert len(ids) == len(np.unique(ids)) and set(ids) == set(expected)


def test_contiguous_mode_gives_each_client_a_disjoint_row_id_block(cleaned):
    parts = partition_clients(cleaned, seed=7, normal_mode="contiguous")
    spans = []
    for c in CLIENTS:
        ids = np.concatenate([parts[c][s].loc[parts[c][s][config.Y_COL] == 0, config.ROW_ID_COL].to_numpy()
                              for s in SPLITS])
        spans.append((ids.min(), ids.max()))
    for (_, hi), (lo, _) in zip(spans, spans[1:]):
        assert hi < lo, "Normal row_id blocks of consecutive clients overlap"


def test_iid_mode_interleaves_row_ids(cleaned):
    parts = partition_clients(cleaned, seed=7, normal_mode="iid")
    spans = []
    for c in CLIENTS:
        ids = parts[c]["train"][config.ROW_ID_COL].to_numpy()
        spans.append((ids.min(), ids.max()))
    assert spans[0][1] > spans[1][0], "iid chunks should overlap in row_id space"


@pytest.mark.parametrize("kwargs", [{"normal_mode": "bogus"}, {"attack_mode": "bogus"}])
def test_invalid_partition_mode_rejected(cleaned, kwargs):
    with pytest.raises(ValueError):
        partition_clients(cleaned, seed=7, **kwargs)


def test_partition_config_recorded(pipeline):
    rec = json.loads((pipeline["clients"] / config.PARTITION_CONFIG_NAME).read_text())
    assert rec["normal_mode"] == config.NORMAL_PARTITION_MODE
    assert rec["attack_mode"] == config.ATTACK_PARTITION_MODE


def test_normal_partitions_equal_and_split_ratios(pipeline):
    sizes = []
    for c in CLIENTS:
        n = sum((_load(pipeline, c, s)[config.Y_COL] == 0).sum() for s in SPLITS)
        sizes.append(n)
        tr = (_load(pipeline, c, "train")[config.Y_COL] == 0).sum()
        assert abs(tr / n - config.TRAIN_NORMAL_FRAC) < 0.01
    assert max(sizes) - min(sizes) <= 1


def test_attacks_split_half_half(pipeline):
    for c in CLIENTS:
        a_val = (_load(pipeline, c, "val")[config.Y_COL] == 1).sum()
        a_test = (_load(pipeline, c, "test")[config.Y_COL] == 1).sum()
        # each attack family is halved separately and rounds by at most 1 row
        assert abs(int(a_val) - int(a_test)) <= len(config.CLASS_ORDER) - 1


def test_scaled_matrices_finite_and_float32(pipeline, schema):
    feats = schema["features"]
    for c in CLIENTS:
        for s in SPLITS:
            df = _load(pipeline, c, s)
            assert all(df[f].dtype == np.float32 for f in feats)
            assert np.isfinite(df[feats].to_numpy()).all()
            assert not df.isna().any().any()


def test_identical_feature_order_across_clients(pipeline, schema):
    for c in CLIENTS:
        for s in SPLITS:
            cols = list(_load(pipeline, c, s).columns)
            assert cols == [config.ROW_ID_COL] + schema["features"] + [config.Y_COL, config.ATTACK_CAT_COL]


def _robust_step(scaler):
    """The RobustScaler inside the (optional) log1p pipeline."""
    return scaler.named_steps["scale"] if hasattr(scaler, "named_steps") else scaler


def test_scaler_fit_on_local_train_only(pipeline, cleaned, schema):
    """Anti-leakage: scaler.center_ must equal the median of the client's (log-transformed) RAW train rows."""
    feats = schema["features"]
    raw = cleaned.set_index(config.ROW_ID_COL)[feats]
    centers = []
    for c in CLIENTS:
        scaler = joblib.load(pipeline["clients"] / c / "scaler.joblib")
        ids = _load(pipeline, c, "train")[config.ROW_ID_COL]
        x = raw.loc[ids].to_numpy(np.float64)
        if config.LOG1P_TRANSFORM:
            x = signed_log1p(x)
        np.testing.assert_allclose(_robust_step(scaler).center_, np.median(x, axis=0), rtol=1e-9)
        centers.append(_robust_step(scaler).center_)
        # Median of scaled train is 0 by construction; val/test are NOT re-centred.
        assert np.abs(np.median(_load(pipeline, c, "train")[feats].to_numpy(), axis=0)).max() < 1e-4
    assert not np.allclose(centers[0], centers[1]), "clients share identical scalers"


def test_stored_scaler_reproduces_saved_features(pipeline, cleaned, schema):
    """Inference path (raw -> scaler.transform -> clip) must equal what training saw on disk."""
    feats = schema["features"]
    raw = cleaned.set_index(config.ROW_ID_COL)[feats]
    for c in CLIENTS:
        scaler = joblib.load(pipeline["clients"] / c / "scaler.joblib")
        val = _load(pipeline, c, "val").head(200)
        X = scaler.transform(raw.loc[val[config.ROW_ID_COL]].to_numpy(np.float64))
        X = np.clip(X, -config.SCALED_CLIP, config.SCALED_CLIP).astype(np.float32)
        np.testing.assert_allclose(X, val[feats].to_numpy(), rtol=1e-5, atol=1e-5)


def test_signed_log1p_roundtrip_and_sign():
    x = np.array([[-1e9, -3.0, 0.0, 2.5, 7e8]])
    np.testing.assert_allclose(signed_expm1(signed_log1p(x)), x, rtol=1e-9)
    assert (np.sign(signed_log1p(x)) == np.sign(x)).all()


def test_build_scaler_log1p_switch():
    assert hasattr(build_scaler("robust", log1p=True), "named_steps")
    assert not hasattr(build_scaler("robust", log1p=False), "named_steps")


def test_log1p_scaling_keeps_heavy_tails_below_clip():
    rng = np.random.default_rng(0)
    x = rng.lognormal(mean=3, sigma=6, size=(5000, 4))           # tails far beyond 1e6
    plain = build_scaler("robust", log1p=False).fit_transform(x)
    logged = build_scaler("robust", log1p=True).fit_transform(x)
    assert np.abs(plain).max() > 100 and np.abs(logged).max() < config.SCALED_CLIP


def test_artifacts_exist(pipeline):
    for c in CLIENTS:
        for name in ("train.parquet", "val.parquet", "test.parquet", "scaler.joblib", "stats.json"):
            assert (pipeline["clients"] / c / name).exists()
        stats = json.loads((pipeline["clients"] / c / "stats.json").read_text())
        assert stats["splits"]["train"]["n_attack"] == 0
    assert (pipeline["clients"] / config.PARTITION_REPORT_NAME).exists()


def test_partition_is_deterministic(cleaned):
    a, b = partition_clients(cleaned, seed=7), partition_clients(cleaned, seed=7)
    for c in CLIENTS:
        for s in SPLITS:
            pd.testing.assert_frame_equal(a[c][s], b[c][s])


# --------------------------------------------------------------------------- #
# Zero-IQR fallback (RobustStdScaler)
# --------------------------------------------------------------------------- #
def _zero_inflated(n=4000, seed=0, d=20, k=4):
    """d features: the first k are 80 % exact zeros with heavy-tailed positive values, the rest are continuous."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, d))
    X[:, :k] = np.where(rng.random((n, k)) < 0.8, 0.0, rng.lognormal(6, 3, (n, k)))      # raw values up to ~1e8
    return X


def test_robust_std_scaler_equals_sklearn_where_iqr_positive_and_uses_std_otherwise():
    from sklearn.preprocessing import RobustScaler
    from preprocessing.scaling import RobustStdScaler
    X = _zero_inflated()
    mine, ref = RobustStdScaler().fit(X), RobustScaler().fit(X)
    ok = ~mine.fallback_mask_
    assert mine.fallback_mask_[:4].all() and not mine.fallback_mask_[4:].any()
    np.testing.assert_allclose(mine.transform(X)[:, ok], ref.transform(X)[:, ok], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mine.scale_[:4], np.maximum(X[:, :4].std(axis=0), config.ZERO_IQR_STD_FLOOR))
    assert (ref.scale_[:4] == 1.0).all()                                  # what sklearn silently did before


def test_std_floor_bounds_amplification_of_nearly_constant_features():
    from preprocessing.scaling import RobustStdScaler
    X = np.zeros((1000, 2)); X[0, 0] = 1.0                                # one non-zero in 1000 rows, std ~0.03
    Z = RobustStdScaler(std_floor=0.1).fit(X).transform(X)
    assert np.abs(Z).max() <= 1.0 / 0.1 + 1e-9 and np.isfinite(Z).all()   # divided by the floor, not by 0.03 / 0


def test_robust_std_scaler_inverse_roundtrip_and_pickle(tmp_path):
    from preprocessing.scaling import RobustStdScaler
    X = _zero_inflated()
    s = RobustStdScaler().fit(X)
    np.testing.assert_allclose(s.inverse_transform(s.transform(X)), X, rtol=1e-9, atol=1e-9)
    joblib.dump(s, tmp_path / "s.joblib")
    np.testing.assert_allclose(joblib.load(tmp_path / "s.joblib").transform(X), s.transform(X))


def test_zero_inflated_features_no_longer_dominate_the_scaled_variance():
    from preprocessing.scaling import build_scaler, variance_concentration
    X = _zero_inflated(k=4)
    names = [f"f{i}" for i in range(X.shape[1])]
    before = variance_concentration(build_scaler("robust", log1p=True, std_fallback=False).fit_transform(X), names, top=4)
    after = variance_concentration(build_scaler("robust", log1p=True, std_fallback=True).fit_transform(X), names, top=4)
    assert before["top_share"] > 3 * before["fair_share"]                  # the pre-fix situation (~0.84 vs fair 0.20)
    assert after["top_share"] < 0.5 and after["top_share"] < 0.6 * before["top_share"]


def test_build_scaler_switch_and_label():
    from sklearn.preprocessing import RobustScaler
    from preprocessing.scaling import RobustStdScaler, build_scaler, scaler_label
    assert isinstance(build_scaler("robust", log1p=False, std_fallback=True), RobustStdScaler)
    assert isinstance(build_scaler("robust", log1p=False, std_fallback=False), RobustScaler)
    assert scaler_label("robust", True, True) == "log1p+robust+stdfallback" and scaler_label("robust", True, False) == "log1p+robust"
    assert config.ROBUST_STD_FALLBACK is True


def test_client_stats_report_train_variance_concentration(pipeline):
    for c in CLIENTS:
        st = json.loads((pipeline["clients"] / c / "stats.json").read_text())
        tv = st["train_variance"]
        top = min(8, st["n_features"])
        assert 0.0 < tv["top_share"] <= 1.0 and tv["fair_share"] == pytest.approx(top / st["n_features"])
        assert len(tv["top_features"]) == top and "stdfallback" in st["scaler"]
