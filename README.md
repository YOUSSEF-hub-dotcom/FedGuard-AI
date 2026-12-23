# FedGuard AI

Privacy-preserving **federated network intrusion detection** across five Non-IID organizations using CICIDS2017. The ML pipeline combines a Normal-only Autoencoder with a client-local K-Means / DBSCAN / HDBSCAN detector and a `NORMAL` / `MEDIUM` / `HIGH` hybrid severity scorer. Flower provides FedAvg/FedProx training; Phase 5 adds TLS, SecAgg+ and Opacus Differential Privacy; Phase 6 evaluates the held-out client test partitions; Phases 7–8 provide the FastAPI service, Streamlit dashboard, integration tests and demo documentation.

**Project phases:** 0–2 preprocessing and partitioning · 3 local ML · 4 federated learning · 5 privacy/security · 6 scientific evaluation · 7 backend/dashboard · 8 integration/fault tolerance/documentation.

The normative data and module contracts are in [`docs/CONTRACTS.md`](docs/CONTRACTS.md). Architecture and defense/demo guidance are in [`docs/ARCHITECTURE_AND_DEMO.md`](docs/ARCHITECTURE_AND_DEMO.md).

---

## 1. Environment setup

Python **3.10 or 3.11** is recommended. Use a virtual environment from the repository root.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### PyTorch / CUDA

For a CUDA-capable NVIDIA machine, install the PyTorch 2.5.1 wheel matching the machine's supported CUDA runtime using the official PyTorch installation selector. For example, for CUDA 12.1:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only machines:

```bash
pip install torch==2.5.1
```

Then install the remaining pinned project dependencies:

```bash
pip install -r requirements.txt
```

The requirements include NumPy, pandas, PyArrow, scikit-learn, Flower 1.13.1, Opacus, cryptography, FastAPI, Pydantic v2, HTTPX, Uvicorn, Streamlit, Plotly and pytest. For Flower's optional Ray-backed simulator only, also install:

```bash
pip install "flwr[simulation]==1.13.1"
```

---

## 2. Prepare CICIDS2017 data (Phases 1–2)

Place the eight CICIDS2017 `MachineLearningCVE/*.csv` source files in `data/raw/`. Do not place client test labels into any training pipeline; the preprocessing runner owns cleaning, splitting and local scaling.

Run the full preprocessing pipeline:

```bash
python -m preprocessing.run_pipeline
```

For a quick pipeline smoke test only:

```bash
python -m preprocessing.run_pipeline --sample-frac 0.05
```

The pipeline produces:

- `data/processed/cleaned_cicids2017.parquet`
- `data/processed/feature_schema.json`
- `data/processed/cleaning_report.json`
- `data/clients/client_1/` through `client_5/`, each with `train.parquet`, `val.parquet`, `test.parquet`, `scaler.joblib` and `stats.json`

Each client's `train` split is Normal-only. Client scalers are fitted on that client's training data only.

Two switches in `config.py` (or the CLI flags `--normal-mode` / `--attack-mode`) control how realistic the federation is:

| Switch | Default | Meaning |
|---|---|---|
| `NORMAL_PARTITION_MODE` | `contiguous` | Normal rows are cut into contiguous `row_id` blocks (different source days per client => real covariate shift). `iid` shuffles them (legacy; the federation is then IID by construction because train is Normal-only). |
| `ATTACK_PARTITION_MODE` | `all_families` | Every attack family is spread over all clients, so each client's val/test contains all families. `single_family` restores the legacy one-family-per-client layout. |

The modes used are recorded in `data/clients/partition_config.json`. Re-run `python -m preprocessing.run_pipeline --stage partition` after changing them; all downstream artifacts (models, FL, evaluation) must then be regenerated.

---

## 3. Train local models (Phase 3)

Train all five client-local Autoencoders, benchmark the three latent clustering detectors on validation, select each client's winner, calibrate the hybrid scorer on validation-Normal data and save the local artifacts:

```bash
python -m models.train_local_baseline --all-clients --epochs 30 --device auto
```

Artifacts are written to `models/artifacts/client_i/` and the local comparison report to `evaluation/`. For a quick development run, cap training rows and epochs, but do not present the smoke-run metrics as final research results.

---

## 4. Run federated learning (Phase 4)

Run the Flower in-process experiment for FedAvg and FedProx:

```bash
python -m federated.run_fl_experiments --rounds 30 --local-epochs 2 --mu 0.05
```

The experiment compares the local-only, FedAvg and FedProx paradigms, records round metrics and communication bytes, and saves the selected global Autoencoder. Only Autoencoder weights are federated; local scalers and clustering detectors remain on each client.

For the networked mode, start the server and one client process per organization:

```bash
python -m federated.server --strategy fedprox --mu 0.05 --rounds 30 --address 0.0.0.0:8080 --tls
python -m federated.client --client-id 1 --server-address 127.0.0.1:8080 --tls
# Repeat the client command for --client-id 2, 3, 4 and 5.
```

Use the same TLS CA certificate on the clients. Secure Aggregation is supported through the Phase-5 Flower Driver/ClientApp workflow; the legacy `start_server` path refuses SecAgg+ rather than silently claiming it is active.

---

## 5. Run privacy and security checks (Phase 5)

Run the TLS + SecAgg+ + Opacus DP audit against the real client partitions:

```bash
python -m privacy.run_privacy_checks --rounds 3 --strategy fedprox --device auto
```

This writes the privacy audit and the persistent per-client accountant report. A synthetic-only protocol smoke test (not CICIDS2017 evidence) is:

```bash
python -m privacy.run_privacy_checks --synthetic --rounds 3 --strategy fedprox --device cpu
```

The audit reports TLS transport checks, SecAgg+ masking/protocol checks and Opacus DP mechanics/accounting. Interpret these as separate complementary protections; see `docs/CONTRACTS.md` and `docs/ARCHITECTURE_AND_DEMO.md`.

---

## 6. Run the scientific evaluation (Phase 6)

Run all mandatory comparisons on the real five-client partitions:

```bash
python -m evaluation.experiments --run --device auto
```

Or aggregate existing Phase 3–5 artifacts without retraining:

```bash
python -m evaluation.experiments --aggregate-only
```

A five-client synthetic smoke run is:

```bash
python -m evaluation.experiments --synthetic --fast --reference-fl --skip-dp --device cpu
```

Phase 6 writes:

- `evaluation/final_evaluation_report.md`
- `evaluation/all_experiments.json`

The report includes clustering comparison; local vs centralized reference vs federated; FedAvg vs FedProx under Non-IID; no-DP vs two DP noise settings; and empirically resampled IID vs original Non-IID behavior. Test labels are accessed only after prediction. Missing real artifacts remain explicitly unavailable; privacy budgets are never estimated when accountant outputs are absent.

---

## 7. Launch the FastAPI backend and Streamlit dashboard (Phase 7)

### One-command demo launcher

From the repository root:

```bash
python scripts/run_demo.py
```

The launcher starts:

- FastAPI: `http://127.0.0.1:8000`
- Swagger API docs: `http://127.0.0.1:8000/docs`
- Streamlit dashboard: `http://127.0.0.1:8501`

Stop both processes with `Ctrl+C`. You can start only one service when needed:

```bash
python scripts/run_demo.py --backend-only
python scripts/run_demo.py --dashboard-only
```

### Launch services independently

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py
```

The dashboard consumes the FastAPI endpoints. Its **Use direct local service fallback** toggle is for standalone local demonstrations; it calls the same backend service layer in-process and does not move model inference or parquet access into Streamlit.

### Main API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API and loaded-model status |
| `POST` | `/api/v1/predict` | Client-specific 63-feature batch inference or feature-only test-split replay |
| `POST` | `/score` | Backward-compatible feature-name keyed scoring contract from `docs/CONTRACTS.md` |
| `GET` | `/api/v1/clients/status` | Five organization profiles, dataset stats, model status and local metrics |
| `GET` | `/api/v1/federated/progress` | FedAvg/FedProx round history and communication bytes |
| `GET` | `/api/v1/privacy/status` | TLS, SecAgg+ and Opacus audit/accountant summary |
| `GET` | `/api/v1/evaluation/summary` | Phase 6 comparison artifacts |
| `GET` | `/api/v1/alerts` | Bounded prediction/alert ring buffer |

`POST /api/v1/predict` accepts either `flows` (an `N × 63` list of raw feature values, transformed by the selected client's scaler) or `use_test_sample=true` plus `sample_size`. The test replay reader requests only the ordered feature columns; it does not read `y` or `attack_category`. If model artifacts or parquet files are absent, the backend can use a deterministic seeded synthetic demo fallback and returns `artifact_mode` / `traffic_source` to make that state visible. A seeded fallback is not a trained detector and must not be used as scientific performance evidence.

For optional JSON alert persistence, set `FEDGUARD_ALERT_LOG` to a protected local path. The default is a bounded in-memory ring buffer.

---

## 8. End-to-end tests and verification (Phase 8)

Run all project tests from the repository root:

```bash
python -m pytest -q
```

The suite covers preprocessing invariants, model contracts, federated aggregation, TLS/SecAgg+/Opacus privacy behavior, Phase 6 metrics/reports, FastAPI endpoint integration, malformed input rejection, alert logging, dashboard import/helpers and the Flower client-dropout test (when Flower and its test dependencies are installed).

The recommended full verification environment is the pinned Python 3.10–3.11 environment from section 1. If optional dependencies are missing, pytest may report a collection/import error or skip an integration test; record the environment limitation rather than describing the whole suite as passing.

---

## 9. Important deployment and research caveats

- The default API launcher is for localhost demos, not an internet-facing production service. Add authentication/authorization, TLS termination, request limits, secret management and operational log retention before deployment.
- TLS, SecAgg+ and DP solve different problems and do not replace one another.
- Local scalers and local clustering detectors are intentionally not federated.
- The centralized reference is an offline benchmark on pooled client-scaled Normal training rows; it is not a production global-scaler design.
- Synthetic fallback predictions are solely for UI bootability. Final performance claims require actual trained model artifacts, the real five-client partitions, completed Phase 6 reports and a passing full test suite.

## Evaluation protocols beyond the per-client test split

```powershell
# 1) one full seeded run (trains local / centralized / FedAvg / FedProx / IID baselines)
python -m evaluation.experiments --run --device auto --seed 42 --skip-dp --eval-dir "evaluation\runs\seed_42"

# 2) several seeds -> mean +/- std and paired per-seed differences (needs >= 3 seeds for verdicts)
python -m evaluation.multi_seed

# 3) cross-client generalisation on the artifacts of run (1): no retraining for the matrix
python -m evaluation.cross_client --eval-dir "evaluation\runs\seed_42"
#    + leave-one-client-out (trains global models on 4 clients; slow, resumable, can be limited to some folds)
python -m evaluation.cross_client --eval-dir "evaluation\runs\seed_42" --loco --loco-strategy fedavg
#    + the like-for-like baseline of LOCO: another client's local AE with the detector refit on the new client (cheap)
python -m evaluation.cross_client --eval-dir "evaluation\runs\seed_42" --loco --ae-transfer
```

`cross_client` evaluates every deployed pipeline (local-only, FedAvg, FedProx, pooled centralized) on the test split of
**every** client and reports the FPR *as deployed* (thresholds from the source client's validation data) next to the
threshold-free `TPR@1%/5% FPR` and ROC-AUC. Two preprocessing semantics are shown: `source` (the source client's scaler
is applied to the target's raw flows, i.e. the whole pipeline is shipped) and `target` (the target normalises with its own
scaler). Output: `cross_client_report.md` / `cross_client_results.json` inside the eval dir.

## Explainability (SHAP)

```powershell
pip install shap==0.46.0
python -m explain.run_explain --eval-dir "evaluation\runs\seed_42" --client client_1     # ~5-10 min, no training
```

For one client's local detector this explains, per attack family **and for Normal flows** (what drives false alarms):
the **SHAP** attribution of the deployed hybrid score (PermutationExplainer, Normal k-means background), the **exact
reconstruction-error decomposition** of the autoencoder, and the **single-feature AUC** (how well one scaled feature alone
separates the family from Normal). Output: `<eval-dir>\explain\<client>\explain_report.md` / `explain_results.json`.
`explain.scores.top_reconstruction_contributors` gives a millisecond per-flow explanation (no SHAP) for serving.
PermutationExplainer is used because KernelExplainer's feature ranking was not reproducible on this non-smooth score
(Spearman 0.37 vs 0.98 between repeats).

## Scaling A/B (zero-IQR fallback)

`RobustScaler` divides by the IQR, which is 0 for zero-inflated features (Idle*/Active*: >75 % exact zeros), so sklearn
silently uses scale 1 and 8 features held ~89 % of the scaled training variance (fair share 13 %). `ROBUST_STD_FALLBACK`
(default `True`) divides such features by `max(std, ZERO_IQR_STD_FLOOR)`; features with IQR > 0 are unchanged, and
`ROBUST_STD_FALLBACK = False` reproduces the previous data exactly. `stats.json` of every client now reports
`train_variance` (share of the variance held by the 8 highest-variance features). To compare without touching the
existing results, write the new data and runs to separate directories:

```powershell
python -m preprocessing.run_pipeline --stage partition --clients-dir data\clients_v2
python -m evaluation.experiments --run --device auto --seed 42 --skip-dp --clients-dir data\clients_v2 --eval-dir "evaluation\runs_v2\seed_42"
python -m evaluation.multi_seed --runs-dir evaluation\runs_v2 --out-dir evaluation\runs_v2   # after >= 3 seeds
```

```powershell
# Compare two multi-seed summaries (e.g. before / after the scaling change) with paired noise-aware verdicts
python -m evaluation.multi_seed --runs-dir evaluation\runs_v2 --out-dir evaluation\runs_v2
python -m evaluation.compare_runs --a evaluation --b evaluation\runs_v2 --label-a "old scaling" --label-b "std fallback"
```

## Serving, Docker and monitoring

```powershell
# 1) drift reference per client (scaled Normal training rows -> quantile bins), stored next to the model artifacts
python -m monitoring.build_reference --clients-dir data\clients_v2 --artifacts-dir evaluation\runs_v2\seed_42\artifacts\local_only

# 2) run API + dashboard + Prometheus (artifacts/data are mounted, not baked into the image)
docker compose up --build          # API :8000 (/docs, /health, /metrics), dashboard :8501, Prometheus :9090
# serve a different run:
$env:FEDGUARD_ARTIFACTS="evaluation/runs/seed_42/artifacts/local_only"; $env:FEDGUARD_CLIENTS="data/clients"; docker compose up
```

`/metrics` (Prometheus) exposes request/latency/error counters, flows scored and flagged per client and severity, the
**rolling flag rate** (the detector is calibrated to flag ~5 % of NORMAL traffic, so a much higher rate means attack or
environment shift; it is *not* an FPR), the rolling hybrid-score p95 and the **PSI of every scaled input feature** against
the training reference. `monitoring/alerts.yml` ships rules for API down, flag rate > 3x target, PSI > 0.25, latency, server
errors and a missing drift reference. Monitoring is optional (`FEDGUARD_MONITORING=0`, or no `prometheus-client`) and a
monitoring failure never fails a prediction. The image contains only what the API/dashboard import (see `Dockerfile`);
the TLS-audit panel of the dashboard needs `privacy/` and shows a validation error inside the container.

### Drift / attack demo against the running API

```powershell
python -m monitoring.simulate --client client_1 --other-client client_3 --clients-dir data\clients_v2
```
Replays three phases (own Normal traffic, another site's Normal traffic, own traffic with 30 % attacks) through
`/api/v1/predict` and prints the rolling flag rate and PSI after each phase. In a test run the flag rate went from ~4 % to
~16 % (other site, consistent with the cross-client study) and ~30 % (attack). **PSI rose in both** (0.28 / 0.24), so it is an
"inputs changed" signal, not an attack-vs-drift classifier.

## Results and honest scope

Measured results (3 seeds, macro over the five clients, paired tests) are generated, never typed, into
[`docs/RESULTS.md`](docs/RESULTS.md):

```powershell
python -m evaluation.build_results --current evaluation\runs_v2 --baseline evaluation\runs `
    --label-current "std-fallback scaling" --label-baseline "original scaling" --out docs\RESULTS.md
```

A one-page summary of what can and cannot be claimed is in [`docs/CV_SUMMARY.md`](docs/CV_SUMMARY.md).

### Limitations (read before citing any number)

**Data and protocol**
- **CICIDS2017 only.** A 2017 lab capture with known labelling issues; five "organizations" are contiguous blocks of the
  capture (different source days), not real independent networks. Heterogeneity is therefore moderate and artificial.
- **Test Normal flows come from the same capture blocks as the training flows** (random split inside a block). A proxy
  experiment with a temporal split lowered ROC-AUC by ~0.02 and pushed the FPR from 5 % to ~7 %, so deployed FPR will be
  somewhat higher than the calibrated 5 %. A real temporal / cross-day evaluation has not been done.
- **3 seeds and many comparisons.** Welch tests with n = 3 have low power, and the A/B report runs ~50 uncorrected
  comparisons. "Within noise" means *not detected*, not *no effect*; leave-one-client-out and the explainability runs use a
  single seed.

**What the detector cannot do**
- **Web Attacks are essentially undetected** (recall ≈ 4-11 % at 5 % FPR, TPR@1 %FPR ≈ 0.6 %). A single flow feature separates them
  from Normal (AUC ≈ 0.94) but their values lie *inside* the Normal range, so a Normal-only (one-class) detector cannot flag them
  without flagging Normal traffic. Fixing this needs labelled/semi-supervised signal or application-layer features.
- **Brute Force detection leans on `Destination Port`** (single-feature AUC 0.997): it will not generalise to the same attack on
  another port/service.
- **Strict operating points are weak for most families**: at 1 % FPR only DoS/DDoS are caught reliably.

**Federated learning**
- **No accuracy advantage over local training was demonstrated.** Local models are more accurate and far more stable across seeds
  (std 0.6-3 points vs 5-13 for FedAvg). The federated global autoencoder gave only a small, not significant gain when onboarding a
  new client (+3.4 points TPR@5 %FPR over another client's local autoencoder, single seed).
- **Thresholds must be calibrated per site.** Moving a trained pipeline to another client roughly doubled the false-alarm rate
  (≈ 5 % → ≈ 10 %) for local *and* federated models.
- **Privacy:** differential privacy and SecAgg+ are implemented but SecAgg+ was **not** part of the evaluation runs (0 bytes of
  protocol overhead), the FL server has no client authentication, and the DP results are only as good as the runs that include them
  (see `docs/RESULTS.md`, section 6).

**Serving and monitoring**
- The API has **no authentication**. The Docker image was verified on one machine (WSL2/Docker Desktop).
- `fedguard_flag_rate` is **not an FPR** (there are no labels in production) and **PSI cannot tell an attack from a new environment**
  (both raised it in the replay demo); treat them as triggers for investigation.
- SHAP attributions describe the model, not causality; correlated flow features share credit.
