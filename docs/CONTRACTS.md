# FedGuard AI - Data Schemas & Inter-Module Contracts

All feature tensors are **`float32`**. `N_FEAT` = `feature_schema.json["n_features"]` (identical for all clients).
`RANDOM_SEED = 42` everywhere (see `config.py`).

## 1. Data Engineering (Phases 1-2) - produced artifacts

| Artifact | Path | Contract |
|---|---|---|
| Cleaned dataset | `data/processed/cleaned_cicids2017.parquet` | Columns: `row_id` (int32, unique), `N_FEAT` float32 features (schema order), `Label` (category: Normal, DoS, DDoS, PortScan, Brute Force, Web Attacks). No NaN/Inf, no duplicate feature vectors. |
| Feature schema | `data/processed/feature_schema.json` | `{"features": [ordered names], "n_features": int, "dtype": "float32", "label_column": "Label", "row_id_column": "row_id"}` |
| Cleaning report | `data/processed/cleaning_report.json` | Row counts per stage, dropped classes/columns, class distributions. |
| Client splits | `data/clients/client_{1..5}/{train,val,test}.parquet` | Columns, in order: `row_id` (int32), `N_FEAT` scaled float32 features (schema order), `y` (int8, 0 normal / 1 attack), `attack_category` (str: `Normal` or the client's family). |
| Local scaler | `data/clients/client_i/scaler.joblib` | Fitted `sklearn.preprocessing.RobustScaler` (fit on that client's `train` only). |
| Client stats | `data/clients/client_i/stats.json` | `{client, attack_family, scaler, n_features, splits:{train/val/test:{n_rows,n_normal,n_attack,attack_ratio,class_distribution,feature_summary{feat:{min,max,median}}}}}` |
| Partition report | `data/clients/partition_report.md` | Human-readable counts / ratios. |

Client -> attack family: `client_1` DoS, `client_2` DDoS, `client_3` PortScan, `client_4` Brute Force, `client_5` Web Attacks.

**Invariants (enforced by `tests/test_preprocessing.py`):** `train` is Normal-only (`y == 0`); no `row_id` appears in more than
one (client, split); scaler centres equal the medians of the client's raw train rows; identical column order for all clients.

**Loader helper for downstream modules:**
```python
X = df[schema["features"]].to_numpy(dtype=np.float32)   # shape (n, N_FEAT)
y = df["y"].to_numpy(dtype=np.int8)                       # labels: eval/threshold ONLY, never for training
```

## 2. ML module - Autoencoder + K-Means / DBSCAN / HDBSCAN (`models/`)

* **Scaling stability:** `config.SCALED_CLIP = 100.0` (symmetric `[-100, 100]`). `preprocessing/scaling.py` applies it when
  clients are (re)generated; `models/data.py` re-applies it at load time, so older parquets are safe too.
* **Input:** `X: float32 (batch, N_FEAT)` from `train.parquet` (Normal only). `row_id`, `y`, `attack_category` are ALWAYS dropped
  before the model (`models.data.split_xy`). `y` is used for calibration/evaluation only, never for training.
* **Autoencoder (`NetworkAutoencoder`):** `N_FEAT(63) -> 48 -> 24 -> Latent(12) -> 24 -> 48 -> N_FEAT`; Linear + LayerNorm + LeakyReLU +
  Dropout(0.1) hidden blocks, linear bottleneck and output; **no BatchNorm** (Opacus). API: `encode(x)`, `decode(z)`, `forward(x)`,
  `compute_reconstruction_error(x)` = `mean((x - x_hat)^2, dim=1)`, `float32 (n,)`.
* **Training:** `train_autoencoder` - AdamW + MSELoss + `clip_grad_norm_`, early stopping on val-Normal MSE, cuda/cpu.
* **Cluster detectors** (`kmeans_detector`, `dbscan_detector`, `hdbscan_detector`) share one interface on the 12-D latent space:
  `fit(Z_train)`, `predict(Z) -> (cluster_labels int32, anomaly_scores float32, is_cluster_anomaly bool)` (label `-1` <=> anomalous),
  `calibrate(Z_val_normal, percentile)`. DBSCAN score = dist(nearest core point)/eps; HDBSCAN score = dist(nearest clustered point) /
  that point's local core distance (density-relative); K-Means score = Euclidean distance to nearest centroid.
* **Selection:** every client benchmarks all three on `val` (Precision, Recall, F1, PR-AUC, FPR, latency ms/1k flows); the winner by
  F1 (tie-break PR-AUC, or vice versa with `--select-by pr_auc`) is carried into the hybrid scorer; the global pick (best mean val metric)
  is written to `models/artifacts/global_clustering_choice.json` and used by Phase 4.
* **Hybrid scorer** (`HybridAnomalyScorer`): `E(x) > tau_rec` AND cluster anomaly -> `HIGH`; exactly one -> `MEDIUM`; neither -> `NORMAL`
  (`is_anomaly = severity != NORMAL`). `tau_rec` = percentile (99) of val-Normal reconstruction errors. Per-flow output:
  `{anomaly_score (=E(x)), is_anomaly, threshold (=tau_rec), severity, reconstruction_anomaly, cluster_anomaly, cluster_label, cluster_score, hybrid_score}`.
* **Artifacts per client** `models/artifacts/client_i/`: `autoencoder.pt` (= `state_dict`) + `model_config.json`
  (`{n_features, hidden_dims, latent_dim, dropout}`), `kmeans.joblib`, `dbscan.joblib`, `hdbscan.joblib`, `scorer_config.json`
  (`client_id, version, model_path, n_features, latent_dim, tau_rec, cluster_detector, cluster_detector_file, cluster_threshold, severity_rules, val_benchmark, ...`).
* **Reports:** `evaluation/local_baseline_results.json`, `evaluation/clustering_comparison.md`.

## 3. Federated module - Flower (`federated/`)

* **Parameters on the wire:** list of `np.ndarray` (float32) = autoencoder `state_dict` values in a fixed key order.
* **Client (`FedGuardFlowerClient`) `fit(parameters, config) -> (parameters, num_examples, metrics)`:** `num_examples = len(train)`;
  `metrics = {"train_loss": float, "proximal_mu": float}`. Fit config keys: `local_epochs`, `proximal_mu` (>0 => FedProx term
  `mu/2 * ||w - w_global||^2`), `lr`, `batch_size`, `server_round`.
* **`evaluate(...) -> (loss, num_examples, metrics)`:** `loss` = reconstruction MSE on val-Normal, `num_examples` = number of val-Normal rows;
  `metrics = {val_mse_normal, val_auc, val_pr_auc, val_f1, val_precision, val_recall, val_fpr, val_tau_rec}` (reconstruction score, val-Normal 99th-percentile threshold).
* **Strategies:** FedAvg and FedProx (weighted by `num_examples`), `min_fit = min_evaluate = min_available = 5`. Local scalers and
  clustering models are **never** shared (only AE weights are). FedAvg and FedProx start from the identical seeded initial model.
* **Logging:** `evaluation/fl_history_{strategy}.json` = `{strategy, config, rounds:[{round, fit:{clients, train_loss}, evaluate:{loss, metrics, clients},
  bytes:{down_fit, up_fit, down_eval}}], communication_bytes}`.
* **Modes:** single-command simulation (`python -m federated.run_fl_experiments`, in-process engine or `--engine ray`) and networked
  (`python -m federated.server` + `python -m federated.client --client-id i`).
* **Global model artifacts:** `federated/artifacts/global_autoencoder_{fedavg,fedprox}.pt`; `global_autoencoder.pt` = the strategy with the
  better final mean val PR-AUC (same format as 2). Report: `evaluation/fl_comparison_report.md` (+ `fl_comparison_results.json`).
* Clients load data from `data/clients/client_{cid+1}/` only.

## 4. Privacy module - TLS, SecAgg+, Opacus DP (`privacy/`)

**Differential privacy (`privacy/differential_privacy.py`)**

* `DifferentialPrivacyManager` wraps each client's `AdamW` (`ProximalAdamW`) + `DataLoader` + `NetworkAutoencoder` with
  `PrivacyEngine(accountant="rdp").make_private(...)` (Poisson sampling, per-sample clip `C`, Gaussian noise `sigma*C`). One manager (= one
  persistent accountant) per client, so epsilon composes over local epochs **and** rounds. Training tensors stay `float32`.
* **Config keys** (`config.py`: `DP_ENABLED`, `DP_NOISE_MULTIPLIER`, `DP_MAX_GRAD_NORM`, `DP_TARGET_DELTA`, `DP_ACCOUNTANT`,
  `DP_DELTA_FALLBACK_FRACTION`, `DP_EPSILON_BUDGET`). **Fit-config keys** (server -> client): `dp_enabled: bool`, `noise_multiplier: float`,
  `max_grad_norm: float`, `delta: float`, plus the existing `batch_size`. The client's local policy is a *floor*: effective
  `sigma = max(local, requested)`, `delta = min(local, requested)`; the server cannot disable or weaken DP.
* **delta rule:** `delta < 1/len(train)` is enforced (`resolve_delta`). Because `1e-5 > 1/290,032`, the default request is tightened to
  `0.1/N_train` (= 3.4e-7) on the real partition; the report records `delta_adjusted`.
* **FedProx + DP:** Opacus overwrites `p.grad` with the noised private gradient, so the proximal gradient `mu*(w - w_global)` is added *after*
  noising inside `ProximalAdamW.step` (post-processing, no privacy cost). Non-DP rounds keep the Phase-4 loss-based term unchanged.
* **Per-round output:** `fit` metrics gain `{"epsilon": float, "delta": float}` (cumulative epsilon over all rounds so far) plus
  `noise_multiplier, max_grad_norm, sample_rate, dp_steps, delta_adjusted`. Non-DP runs return exactly `{"train_loss", "proximal_mu"}`.
* Model must be Opacus-compatible (no BatchNorm; `ModuleValidator.validate` is run each round, `.fix` applied if needed).
* **Report artifact:** `privacy/artifacts/privacy_report.json` = `{client_id: [{"round": int, "epsilon": float, "delta": float}]}`.

**Secure aggregation (`privacy/secure_aggregation.py`)**

* Flower 1.13.1 `SecAggPlusWorkflow` + `secaggplus_mod` (Driver/ClientApp API; **not** available on the legacy `start_server` path, which
  refuses `--secagg` rather than silently aggregating in plaintext). `run_secagg_simulation` runs the real protocol in one process via
  `InProcessDriver`; `build_secagg_server_app` / `build_secagg_client_app` are the deployment-engine equivalents.
* Parameters (`config.SECAGG_*`): `num_shares=5`, `reconstruction_threshold=3`, `clipping_range=8.0`, `quantization_range=2**22`,
  `modulus_range=2**32`, `max_weight=1e6` (must be >= the largest local train set). Each client uploads masked `int64` arrays (`[w]` + one per
  weight tensor, values in `[0, 2**32)`); the strategy sees only the aggregate, cast back to `float32` weights.
* Still visible to the server: `num_examples` and scalar metrics. Audit record: `SecAggAuditRecord` (`active`, `mode`, parameters, limits).

**TLS (`privacy/encryption.py`)**: `privacy/certs/{ca.crt,server.crt,server.key}` (git-ignored; CA key discarded). Server:
`load_server_credentials() -> (ca, cert, key)` bytes; client: `load_client_root_certificates() -> ca` bytes. Server auth only (no mTLS).

**Audit (`privacy/audit.py`, `python -m privacy.run_privacy_checks`)** -> `evaluation/privacy_metrics.json`,
`evaluation/privacy_evaluation_report.md` (+ the contract artifact above).

## 5. Backend - FastAPI (`backend/`)

**Scorer artifact** `models/artifacts/scorer.json` (loaded at startup):
```json
{
  "model_path": "federated/artifacts/global_autoencoder.pt",
  "n_features": 63,
  "feature_names": ["Destination Port", "..."],
  "scaler_path": "data/clients/client_1/scaler.joblib",
  "threshold": 0.0123,
  "threshold_method": "best_f1_on_val",
  "score": "reconstruction_mse",
  "dtype": "float32",
  "version": "1.0.0"
}
```
**`POST /score`** request: `{"flows": [{"<feature_name>": float, ...}], "client_id": "client_1"}` -> response:
```json
{"results": [{"anomaly_score": 0.031, "is_anomaly": true, "threshold": 0.0123}], "model_version": "1.0.0"}
```
Missing/extra features -> HTTP 422. The backend applies the *client's* `scaler.joblib` (selected by `client_id`) before inference.
**`GET /health`** -> `{"status": "ok", "model_loaded": bool}`.

## 6. Evaluation / Dashboard (Phase 6)

**Leakage boundary:** `evaluation.metrics.evaluate_client_test_split` reads only the feature columns from one client's `test.parquet`, calls the predictor, and only after prediction reads `y` and `attack_category`. Test labels are used only for final reporting; they are never used for fitting, detector selection, threshold calibration, IID resampling, or federated model selection. Every client is evaluated against its own isolated test split.

**Detection metrics** (`evaluation/metrics.py`): Precision, Recall, F1, FPR, ROC-AUC, PR-AUC (average precision), and TP/FP/TN/FN, per client and unweighted macro mean across the five clients. Confusion counts are additionally pooled as counts (not averaged). Attack-family slices use `Normal ∪ family` rows for each of `DoS`, `DDoS`, `PortScan`, `Brute Force`, and `Web Attacks`. A one-class slice has undefined ROC-AUC/PR-AUC (`null` in JSON), not a fabricated score.

**Latency:** report Autoencoder reconstruction inference, latent extraction + winning clustering detector, and combined hybrid inference, each as median `ms/batch` and `ms/flow` on feature-only batches. No labels enter timing.

**System metrics:** communication upload bytes = `up_fit`; download bytes = `down_fit + down_eval`; SecAgg+ `protocol_bytes` are reported separately and added once to the overall total. MB uses decimal `1,000,000` bytes. Training wall time is reported for local, centralized, federated, and IID runs. Privacy budgets are the final cumulative per-client Opacus RDP accountant values (`epsilon`, `delta`); the runner never estimates missing epsilon values.

**Mandatory comparisons:**

1. K-Means vs DBSCAN vs HDBSCAN, selected on macro validation F1 (or `SELECTION_METRIC`) with the other metric as tie-breaker; report FPR and latency. Test data is not used for selection.
2. Local-only vs centralized reference vs federated. The centralized reference is an offline upper-bound model trained on pooled Normal training rows. Since Phase 2 stores client-local scaled arrays, the centralized reference pools those already-scaled representations and is explicitly not a production global-scaler deployment.
3. FedAvg vs FedProx under the original Non-IID client partitions, reporting round-wise global validation MSE, convergence stability, and macro/per-client test metrics. Local clustering models remain client-side.
4. FedProx without DP vs DP at `sigma=0.8` and `sigma=1.5`; DP runs use the Phase-5 Opacus manager and persistent per-client RDP accountants. Report exact final epsilon/delta and F1/FPR changes. If Opacus/artifacts are unavailable, mark the run unavailable rather than inventing a budget.
5. Non-IID vs an empirically IID resampled mode. IID construction shuffles pooled **Normal train rows only**, without replacement, preserving each client's train-row count; original validation and test splits remain unchanged.

**CLI and outputs:** `python -m evaluation.experiments --run` executes the comparisons; `--aggregate-only` aggregates existing Phase 3-5 artifacts without retraining; `--synthetic --fast --reference-fl --skip-dp` is a five-client smoke mode. The runner writes `evaluation/final_evaluation_report.md` and strict JSON `evaluation/all_experiments.json`. Missing artifacts are explicitly marked unavailable. Tests live in `tests/test_evaluation.py`.

## 7. Phase 7 - versioned inference and monitoring API (`backend/`, `dashboard/`)

The original feature-name keyed `POST /score` contract in section 5 remains supported: the backend reads `models/artifacts/scorer.json` metadata at startup when present, applies the selected client scaler, and returns reconstruction-score threshold decisions. Per-client Phase-3 `scorer_config.json` artifacts take precedence for the versioned hybrid API. Phase 7 adds a versioned batch API for the dashboard and monitoring endpoints:

- `GET /health` -> `{status, model_loaded, loaded_clients, artifact_modes}`. Model loading is lazy and isolated per client.
- `POST /api/v1/predict` accepts `FlowBatchRequest`: `client_id` (integer 1..5 or `client_1`..`client_5`) and exactly one of (a) `flows: float[N, N_FEAT]` or (b) `use_test_sample=true, sample_size`. Request-supplied arrays are raw feature values and are transformed with that client's `scaler.joblib`. Test replay is already Phase-2-scaled and is not scaled a second time.
- Test replay reads only `schema.features` from that client's `test.parquet`; `y`, `attack_category`, and `row_id` are not loaded. If parquet is unavailable, the backend returns deterministic synthetic demo traffic and marks `traffic_source=synthetic_demo`.
- Per-flow output includes `reconstruction_error`, `cluster_label`, `cluster_anomaly_score`, `combined_score`, `is_anomaly`, and `severity`. Batch output includes severity counts, reconstruction summary, `tau_rec`, and inference latency. The `HIGH` / `MEDIUM` / `NORMAL` rules remain exactly those in section 2. The legacy `/score` response retains its reconstruction-threshold `is_anomaly` semantics; `/api/v1/predict` exposes the hybrid severity decision.
- `GET /api/v1/clients/status`, `/api/v1/federated/progress`, `/api/v1/privacy/status`, and `/api/v1/evaluation/summary` expose read-only views of the existing client stats, FL histories, privacy audit and Phase-6 report artifacts. Missing artifacts are marked unavailable; no privacy budget or benchmark metric is fabricated.
- `GET /api/v1/alerts` returns a bounded prediction/alert ring buffer. It is in-memory by default; `FEDGUARD_ALERT_LOG` optionally enables JSON persistence. The dashboard consumes the API and does not read parquet files or instantiate PyTorch/clustering models.
- When trained client artifacts are absent, the backend may load the available federated global Autoencoder with a client-local demo detector, or use a seeded demo model/detector. Every prediction response exposes `artifact_mode` (`trained`, `global_fallback`, `partial_fallback`, or `seeded_demo`). Fallback output is only for UI continuity and is not scientific evidence.

## 8. Phase 8 - integration and fault-tolerance verification

- `tests/test_e2e.py` exercises FastAPI routes through `TestClient`, including 63-feature validation, the legacy `/score` feature-key contract, alert-buffer updates, and all dashboard read endpoints.
- Dashboard helper functions are import-safe when Streamlit is not installed; Streamlit is imported only when the dashboard entry point runs.
- The normal production FL configuration remains `min_fit = min_evaluate = min_available = NUM_CLIENTS` (five), as required by section 3. `federated.simulation.run_simulation` exposes explicit minimum-client overrides for a fault-tolerance test/deployment profile; the integration test registers four of five clients and sets all three minimums to four. This does not silently weaken the default five-client contract.
- The one-command launcher is `python scripts/run_demo.py`. The API and dashboard may also be launched independently as described in `README.md`.
