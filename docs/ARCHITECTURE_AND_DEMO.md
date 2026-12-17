# FedGuard AI — Architecture, Security Boundaries and Demo Guide

## 1. System architecture

```mermaid
flowchart LR
    subgraph Org[Five Non-IID organizations]
      C1[Client 1 · DoS]
      C2[Client 2 · DDoS]
      C3[Client 3 · PortScan]
      C4[Client 4 · Brute Force]
      C5[Client 5 · Web Attacks]
    end
    subgraph FL[Federated training plane]
      FC[Flower clients]
      TLS[TLS transport]
      SA[SecAgg+ workflow]
      DP[Opacus DP-SGD]
      FS[Flower server · FedAvg / FedProx]
    end
    subgraph ML[Client-local detection artifacts]
      AE[Autoencoder]
      CL[Winning local cluster detector]
      HS[Hybrid severity scorer]
    end
    subgraph API[Backend service plane]
      FAST[FastAPI async routes]
      INF[InferenceService · client-isolated loaders]
      BUF[Bounded alert ring buffer]
      READ[Status / privacy / benchmark readers]
    end
    UI[Streamlit + Plotly dashboard]
    REP[Phase 6 JSON / Markdown reports]

    C1 --> FC
    C2 --> FC
    C3 --> FC
    C4 --> FC
    C5 --> FC
    FC --> TLS --> SA --> FS
    DP -. client-side gradient mechanism .-> FC
    FS -->|AE weights only| AE
    AE --> CL --> HS
    HS --> INF
    INF --> FAST
    FAST --> BUF
    FAST --> READ
    UI <-->|HTTP JSON| FAST
    REP --> READ
```

The diagram shows the logical data flow. In particular, client scalers and clustering detectors remain local; the federated payload contains Autoencoder parameters only. The API is the boundary between the dashboard and inference/data access. Streamlit does not load PyTorch models or read client parquet files directly.

## 2. Runtime components and boundaries

- **Preprocessing (`preprocessing/`)** creates the ordered 63-feature schema and five client-local `train`, `val`, and `test` partitions. `train` is Normal-only.
- **Local models (`models/`)** train the symmetric Autoencoder on Normal training rows, benchmark K-Means / DBSCAN / HDBSCAN on validation, and calibrate the hybrid severity scorer on validation-Normal rows.
- **Federated training (`federated/`)** shares Autoencoder weights only. FedAvg and FedProx compare aggregation behavior under the original Non-IID organization splits.
- **Privacy (`privacy/`)** supplies TLS transport, the Flower SecAgg+ workflow, and Opacus DP-SGD. These mechanisms protect different parts of the training exchange and should not be described as interchangeable.
- **Evaluation (`evaluation/`)** uses each client's isolated held-out test split only after prediction. The five mandatory comparisons are emitted as JSON and Markdown.
- **FastAPI (`backend/`)** owns model/scaler loading, test-sample replay, feature validation, inference, and alert logging. The legacy `/score` contract remains supported alongside `/api/v1/predict`.
- **Dashboard (`dashboard/`)** consumes FastAPI JSON endpoints. Its direct local-service fallback is intended only for a local demo when the API process is not running.

### Artifact loading modes

1. `trained`: the client's `models/artifacts/client_i/autoencoder.pt`, `scorer_config.json`, and selected detector artifact load successfully.
2. `global_fallback`: a federated global Autoencoder is present but a complete client scorer is not; the backend builds a deterministic client-local demo detector/calibration.
3. `partial_fallback`: a local Autoencoder exists but the full scorer artifact set does not; a deterministic detector/calibration is used.
4. `seeded_demo`: no trained model artifact is available; a seeded, untrained Autoencoder and seeded synthetic Normal calibration data keep the API/dashboard usable for UI demonstration.

A fallback is a demonstration mode, **not a trained CICIDS2017 detector and not a scientific result**. The API exposes `artifact_mode` so a UI/demo operator can identify it.

## 3. Defense Q&A talking points

### Why an Autoencoder for network intrusion detection?

The training contract supplies Normal-only client training rows. An Autoencoder can learn a compact representation and reconstruction behavior for those normal flows without requiring attack labels during fitting. At inference, elevated reconstruction error is one anomaly signal. It is not sufficient by itself: thresholds are calibrated on validation-Normal rows and evaluated on isolated test splits.

### Why compare K-Means, DBSCAN and HDBSCAN instead of assuming one is best?

The latent-space geometry can differ between organizations. K-Means is a centroid-distance baseline; DBSCAN detects density-relative departures from core points; HDBSCAN provides a hierarchical density-based alternative that can better accommodate varying local densities. The project benchmarks all three on each client's validation data and chooses according to `config.SELECTION_METRIC` with the other metric as tie-breaker. The selected detector remains client-local. HDBSCAN is a candidate, not a guaranteed winner.

### Why FedProx for Non-IID organizations?

Each organization has a different dominant attack family and local data distribution. FedAvg is the baseline weighted parameter average. FedProx adds a proximal penalty during local optimization to limit excessive client drift from the current global parameters. The empirical comparison must use the recorded validation trajectories and held-out client test results; FedProx is not assumed to outperform FedAvg in every run.

### How do Opacus and Secure Aggregation protect privacy?

- **Opacus DP-SGD** clips per-sample gradients and adds calibrated Gaussian noise. The RDP accountant composes privacy loss over a client's training steps and reports cumulative `(epsilon, delta)`. A lower epsilon generally indicates a stronger formal privacy guarantee under the accountant's assumptions, often with a utility cost.
- **SecAgg+** masks client model updates so the aggregation workflow obtains an aggregate rather than each individual update, subject to the configured sharing/reconstruction thresholds and protocol assumptions.
- **TLS** protects data in transit and authenticates the server certificate. The configured TLS profile is server-authentication only, not mutual TLS.

These controls are complementary. DP does not encrypt network traffic; TLS does not hide updates from the aggregation server; and SecAgg+ does not by itself provide a differential-privacy guarantee. The audit also records that Flower scalar metadata such as `num_examples` and permitted scalar metrics remain visible as described in `docs/CONTRACTS.md`.

### What does the hybrid severity label mean?

The Phase 3 contract defines `HIGH` when reconstruction error exceeds `tau_rec` **and** the cluster detector flags an anomaly; `MEDIUM` when exactly one signal flags; and `NORMAL` when neither flags. `is_anomaly` is true for `MEDIUM` and `HIGH`.

## 4. Five-minute live demonstration walkthrough

| Time | Presenter action | What to explain |
|---|---|---|
| 0:00–0:40 | Introduce the five client cards on the Federated Learning tab. | Each client represents a separate organization with a different dominant attack family and a non-IID local distribution. |
| 0:40–1:30 | Open Live Detection, choose Organization 1, select a batch size, and click **Analyze Live Traffic Batch**. | The dashboard calls the FastAPI prediction endpoint. The backend reads feature columns only from the selected client's test parquet, or uses clearly marked synthetic demo traffic if the parquet is unavailable. |
| 1:30–2:10 | Show the reconstruction-error histogram, `tau_rec` line, severity donut, and alert table. | Explain the Autoencoder signal, cluster signal, and NORMAL / MEDIUM / HIGH fusion rule. Point out the model artifact mode label so a fallback is not mistaken for a trained model. |
| 2:10–3:00 | Open Federated Learning and compare FedAvg/FedProx convergence and communication. | Only Autoencoder weights are aggregated. Client scalers and cluster detectors stay local. Discuss validation loss/PR-AUC and per-round communication bytes. |
| 3:00–3:50 | Open Privacy & Security. | Explain TLS, SecAgg+, Opacus clipping/noise and cumulative epsilon/delta. Distinguish an audit artifact from a live deployment guarantee; show unavailable states honestly. |
| 3:50–4:40 | Open Scientific Benchmarks. | Review K-Means/DBSCAN/HDBSCAN, local/centralized/federated, and attack-family recall/F1. Emphasize that validation selects/calibrates; test data is held out for final reporting. |
| 4:40–5:00 | Close with limitations and next steps. | The seeded fallback exists for UI continuity only. Real defense claims require trained artifacts, real client partitions, a completed Phase 6 report, and a full test run in the pinned environment. |

## 5. Launch commands

From the repository root after installing `requirements.txt`:

```bash
# Launch FastAPI and Streamlit together
python scripts/run_demo.py

# Or start them independently
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py
```

Open `http://127.0.0.1:8501` for the dashboard and `http://127.0.0.1:8000/docs` for the interactive API documentation. The dashboard's **Use direct local service fallback** toggle bypasses HTTP and calls the same backend service layer in-process; it does not move inference into Streamlit.

## 6. Operational and scientific limitations

- The default local demo server is not a production deployment. Put it behind an authenticated reverse proxy, use TLS, restrict network access, and configure secrets/retention before exposing it beyond localhost.
- The JSON alert ring buffer is bounded and in-memory by default. Set `FEDGUARD_ALERT_LOG` to a protected path to enable local JSON persistence. Protect and rotate that file as operational security data.
- Synthetic fallback traffic and seeded fallback models exist only to keep UI demonstrations bootable when training artifacts or parquet files are absent. Do not cite those predictions as trained model performance.
- The central reference uses the already client-scaled representation as documented in `docs/CONTRACTS.md`; it is an offline benchmark, not a production global-scaler architecture.
- Privacy budget values are displayed only when present in the Phase 5 accountant/audit artifacts. The API never fabricates epsilon or delta values.
