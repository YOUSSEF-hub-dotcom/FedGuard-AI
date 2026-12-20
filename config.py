"""Central configuration for FedGuard AI (single source of truth)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Final, List, Optional

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED: Final[int] = 42

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = BASE_DIR / "data"
RAW_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DIR: Final[Path] = DATA_DIR / "processed"
CLIENTS_DIR: Final[Path] = DATA_DIR / "clients"

CLEANED_PARQUET_NAME: Final[str] = "cleaned_cicids2017.parquet"
FEATURE_SCHEMA_NAME: Final[str] = "feature_schema.json"
CLEANING_REPORT_NAME: Final[str] = "cleaning_report.json"
PARTITION_REPORT_NAME: Final[str] = "partition_report.md"

# --------------------------------------------------------------------------- #
# Column names
# --------------------------------------------------------------------------- #
LABEL_COL: Final[str] = "Label"          # canonical class in cleaned data
ROW_ID_COL: Final[str] = "row_id"        # unique id assigned at end of Phase 1
Y_COL: Final[str] = "y"                  # binary label (0 normal / 1 attack)
ATTACK_CAT_COL: Final[str] = "attack_category"

# Identifier / leakage columns (compared after stripping, case-insensitive).
ID_COLUMNS: Final[List[str]] = [
    "Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP", "Timestamp",
]

# --------------------------------------------------------------------------- #
# Label normalisation
# Keys are *normalised* raw labels: lower-case, every run of non [a-z0-9]
# characters collapsed to a single space. This makes the mapping immune to the
# en-dash / mojibake variants of "Web Attack - XSS" etc.
# Anything not listed (Bot, Infiltration) is dropped & logged.
# --------------------------------------------------------------------------- #
NORMAL: Final[str] = "Normal"
LABEL_MAP: Final[Dict[str, str]] = {
    "benign": "Normal",
    "dos hulk": "DoS",
    "dos goldeneye": "DoS",
    "dos slowloris": "DoS",
    "dos slowhttptest": "DoS",
    "heartbleed": "DoS",
    "ddos": "DDoS",
    "portscan": "PortScan",
    "ftp patator": "Brute Force",
    "ssh patator": "Brute Force",
    "web attack brute force": "Web Attacks",
    "web attack xss": "Web Attacks",
    "web attack sql injection": "Web Attacks",
}
CLASS_ORDER: Final[List[str]] = [
    "Normal", "DoS", "DDoS", "PortScan", "Brute Force", "Web Attacks",
]

# --------------------------------------------------------------------------- #
# Non-IID federated simulation
# --------------------------------------------------------------------------- #
CLIENT_ATTACKS: Final[Dict[str, str]] = {
    "client_1": "DoS",
    "client_2": "DDoS",
    "client_3": "PortScan",
    "client_4": "Brute Force",
    "client_5": "Web Attacks",
}

# Per-client split of that client's *Normal* rows (must sum to 1.0):
# --- Partitioning realism switches (see preprocessing/partitioning.py) ---------------------
# NORMAL_PARTITION_MODE
#   "iid"        : Normal rows shuffled into equal random chunks. Train is Normal-only, so the
#                  federation is statistically IID by construction (legacy; ablation only).
#   "contiguous" : Normal rows sorted by row_id and cut into contiguous blocks. row_id follows the
#                  sorted source-file order, so each client holds a different slice of the capture
#                  => genuine covariate shift between clients.
# ATTACK_PARTITION_MODE
#   "single_family": client i sees only CLIENT_ATTACKS[client_i] in val/test (legacy).
#   "all_families" : every attack family is spread evenly over all clients, so every client's
#                    val/test contains ALL families (tests generalisation to unseen attacks and
#                    gives every client the same attack prevalence).
NORMAL_PARTITION_MODE: Final[str] = "contiguous"
ATTACK_PARTITION_MODE: Final[str] = "all_families"
NORMAL_PARTITION_MODES: Final[tuple] = ("iid", "contiguous")
ATTACK_PARTITION_MODES: Final[tuple] = ("single_family", "all_families")
PARTITION_CONFIG_NAME: Final[str] = "partition_config.json"
TRAIN_NORMAL_FRAC: Final[float] = 0.70
VAL_NORMAL_FRAC: Final[float] = 0.15
TEST_NORMAL_FRAC: Final[float] = 0.15
# Per-client split of that client's *Attack* rows (val gets this share):
VAL_ATTACK_FRAC: Final[float] = 0.50

# --------------------------------------------------------------------------- #
# Scaling
# --------------------------------------------------------------------------- #
SCALER_NAME: Final[str] = "robust"        # "robust" | "minmax"
# Symmetric clip applied AFTER scaling (None = disabled). RobustScaler can emit values
# of ~5e8 on heavy-tailed flow features, which explode MSELoss gradients in Phase 3/4.
# Default 100.0 -> [-100, 100]: tames the tail but keeps a strong anomaly signal.
# NOTE: clip is idempotent; models/data.py re-applies it at load time, so client parquets
# written before this change are protected without re-running preprocessing.
# Signed log1p BEFORE the RobustScaler (scaler becomes a Pipeline stored in scaler.joblib, so every
# consumer that calls ``scaler.transform`` gets it automatically). CICIDS2017 features are extremely
# heavy-tailed (max raw ~2e9): without it ~4.7 % of Normal and ~9 % of attack cells hit the old
# clip=100 bound and the autoencoder MSE is dominated by those saturated cells.
# RobustScaler divides by the IQR, which is 0 for zero-inflated features (Idle*/Active*, many flag counts: >75 % of the
# flows are exactly 0) and sklearn then silently uses scale 1. After log1p those features still reach ~17 while every
# other feature has unit-ish spread, so 8 Idle/Active features held 89 % of the total variance (fair share 13 %) and
# dominated the autoencoder loss, its latent space and the kNN/DBSCAN distances. With this switch a zero-IQR feature
# is divided by max(std, ZERO_IQR_STD_FLOOR) instead; features with IQR > 0 are unchanged.
ROBUST_STD_FALLBACK: Final[bool] = True
ZERO_IQR_STD_FLOOR: Final[float] = 0.1
LOG1P_TRANSFORM: Final[bool] = True
# After log1p+robust the train max is ~47 and the 99.9th percentile ~18, so 20 clips ~0 % of cells.
SCALED_CLIP: Final[Optional[float]] = 20.0
FEATURE_DTYPE: Final[str] = "float32"

# Smoke-test sampling keeps at least this many rows per class.
MIN_ROWS_PER_CLASS_WHEN_SAMPLING: Final[int] = 20

assert abs(TRAIN_NORMAL_FRAC + VAL_NORMAL_FRAC + TEST_NORMAL_FRAC - 1.0) < 1e-9

# --------------------------------------------------------------------------- #
# Phase 3 - local ML (models/)
# --------------------------------------------------------------------------- #
ARTIFACTS_DIR: Final[Path] = BASE_DIR / "models" / "artifacts"
EVALUATION_DIR: Final[Path] = BASE_DIR / "evaluation"
FED_ARTIFACTS_DIR: Final[Path] = BASE_DIR / "federated" / "artifacts"

AE_HIDDEN_DIMS: Final[tuple] = (48, 24)      # 63 -> 48 -> 24 -> latent -> 24 -> 48 -> 63
AE_LATENT_DIM: Final[int] = 12
AE_DROPOUT: Final[float] = 0.1
AE_LR: Final[float] = 1e-3
AE_WEIGHT_DECAY: Final[float] = 1e-5
AE_BATCH_SIZE: Final[int] = 512
AE_EPOCHS: Final[int] = 30
AE_PATIENCE: Final[int] = 5
AE_GRAD_CLIP: Final[float] = 1.0

CLUSTER_DETECTORS: Final[tuple] = ("kmeans", "dbscan", "hdbscan")
CLUSTER_MAX_FIT_SAMPLES: Final[int] = 20_000
CLUSTER_CALIB_PERCENTILE: Final[float] = 95.0   # val-Normal percentile -> ~5 % FPR budget
REC_CALIB_PERCENTILE: Final[float] = 95.0       # tau_rec: val-Normal reconstruction-error percentile
# Operating point of the *combined* hybrid rule (reconstruction OR cluster). Each detector alone is
# calibrated at the 95th percentile, but OR-ing two such rules gives an FPR of ~8-10 %, not 5 %.
# ``HybridAnomalyScorer.calibrate_target_fpr`` rescales both thresholds by one common factor so the
# OR rule flags exactly TARGET_FPR of the validation Normal flows.
TARGET_FPR: Final[float] = 0.05
# Fixed-FPR operating points reported as TPR@FPR (prevalence-independent detection quality).
REPORT_FPRS: Final[tuple] = (0.01, 0.05)
SELECTION_METRIC: Final[str] = "f1"             # "f1" | "pr_auc" (the other is the tie-break)

# --------------------------------------------------------------------------- #
# Phase 4 - federated learning (federated/)
# --------------------------------------------------------------------------- #
NUM_CLIENTS: Final[int] = len(CLIENT_ATTACKS)
FL_ROUNDS: Final[int] = 30
FL_LOCAL_EPOCHS: Final[int] = 2
FL_PROXIMAL_MU: Final[float] = 0.01
FL_SERVER_ADDRESS: Final[str] = "127.0.0.1:8080"

# --------------------------------------------------------------------------- #
# Phase 5 - privacy & security (privacy/)
# --------------------------------------------------------------------------- #
PRIVACY_DIR: Final[Path] = BASE_DIR / "privacy"
PRIVACY_ARTIFACTS_DIR: Final[Path] = PRIVACY_DIR / "artifacts"       # privacy_report.json (docs/CONTRACTS.md section 4)
PRIVACY_REPORT_NAME: Final[str] = "privacy_report.json"

# --- TLS transport security (privacy/encryption.py) ---
CERTS_DIR: Final[Path] = PRIVACY_DIR / "certs"                       # git-ignored; holds the private key
TLS_CA_CERT_NAME: Final[str] = "ca.crt"
TLS_SERVER_CERT_NAME: Final[str] = "server.crt"
TLS_SERVER_KEY_NAME: Final[str] = "server.key"
TLS_VALID_DAYS: Final[int] = 365
TLS_KEY_BITS: Final[int] = 3072                                      # RSA modulus size
TLS_SERVER_HOSTS: Final[tuple] = ("localhost", "127.0.0.1", "::1")   # SANs; add the server's real DNS name / IP in prod
TLS_MIN_REMAINING_DAYS: Final[int] = 7                               # validity check fails inside this window

# --- Secure aggregation: Flower SecAgg+ (privacy/secure_aggregation.py) ---
SECAGG_ENABLED: Final[bool] = False
SECAGG_NUM_SHARES: Final[int] = NUM_CLIENTS                          # Shamir shares per client secret (5 -> every client is a neighbour)
SECAGG_RECONSTRUCTION_THRESHOLD: Final[int] = NUM_CLIENTS // 2 + 1   # honest-majority threshold: any 2 colluders learn nothing
SECAGG_CLIPPING_RANGE: Final[float] = 8.0                            # |weight * n_i/max_weight| is clipped to this before quantisation
SECAGG_QUANTIZATION_RANGE: Final[int] = 2 ** 22
SECAGG_MODULUS_RANGE: Final[int] = 2 ** 32                           # must be a power of two > QUANTIZATION_RANGE (and < 2**32+1)
# Per-client aggregation weight is n_i / SECAGG_MAX_WEIGHT and must be <= 1: keep this >= the largest local
# train set (290,032 Normal rows per client in the real partition).
SECAGG_MAX_WEIGHT: Final[float] = 1_000_000.0

# --- Differential privacy via Opacus (privacy/differential_privacy.py) ---
DP_ENABLED: Final[bool] = False
DP_NOISE_MULTIPLIER: Final[float] = 0.6
DP_MAX_GRAD_NORM: Final[float] = 2.5
# Requested delta. The code ENFORCES delta < 1/N_train per client (docs/CONTRACTS.md section 4): with the real
# 290,032-row train sets 1/N = 3.4e-6 < 1e-5, so privacy.differential_privacy.resolve_delta() tightens it to
# DP_DELTA_FALLBACK_FRACTION / N_train and records the adjustment in every report. Set this < 1/N to avoid it.
DP_TARGET_DELTA: Final[float] = 1e-5
DP_DELTA_FALLBACK_FRACTION: Final[float] = 0.1
DP_ACCOUNTANT: Final[str] = "rdp"                                    # RDPAccountant (opacus.accountants)
DP_EPSILON_BUDGET: Final[Optional[float]] = None                     # optional cap; the audit flags a client that exceeds it
