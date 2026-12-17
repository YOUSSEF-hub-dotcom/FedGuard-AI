# FedGuard-AI — Phase 6 Final Evaluation

- Data source: **CICIDS2017 client partitions**
- Evaluation split: **client-isolated `test.parquet` only**
- Organizations: **5**
- Random seed: **42**
- Test labels are accessed only after prediction; model selection and calibration use `val` only.

> PR-AUC is reported as average precision. Macro metrics are unweighted means of the five client-level rates; confusion counts are pooled separately.

## 1. Clustering comparison — K-Means vs DBSCAN vs HDBSCAN

Validation metrics are used for detector selection; the held-out test split is not used to select the winner.

| Detector | Macro val F1 | Macro val PR-AUC | Macro val FPR | Latency (ms/1k) | Selected |
|---|---:|---:|---:|---:|---:|
| kmeans | 0.1560 | 0.4269 | 0.0500 | 0.382 |  |
| dbscan | 0.4690 | 0.5949 | 0.0500 | 3.864 | YES |
| hdbscan | 0.0499 | 0.4090 | 0.0500 | 5.211 |  |

**Selected winner:** `dbscan`. Selected by highest macro validation F1, with PR-AUC as the tie-breaker; FPR is the final tie-break. Latency is reported but is not used to tune on test data.

## 2. Training paradigm — Local-only vs Centralized reference vs Federated

The centralized reference is an offline upper-bound benchmark trained on pooled Normal training rows; it is not a deployable privacy-preserving setting.

| Training paradigm | Macro test F1 | Macro test PR-AUC | Macro test FPR | Precision | Recall | Status |
|---|---:|---:|---:|---:|---:|---:|
| Local Only | 0.5236 | 0.5501 | 0.0839 | 0.5662 | 0.6590 | available |
| Centralized Reference | 0.5079 | 0.5722 | 0.0771 | 0.5028 | 0.6529 | available |
| Federated | 0.5103 | 0.5842 | 0.0816 | 0.5097 | 0.6634 | available |
Federated model selected by final validation PR-AUC: **fedavg** (test metrics are reported only after selection).

All three paradigms use the same client-isolated test splits. The centralized reference pools Normal training rows and is an offline upper-bound reference.

## 3. FL aggregation under Non-IID — FedAvg vs FedProx

Convergence is summarized from global validation MSE; test F1/PR-AUC are reported after local detector fitting and validation-only calibration.

| Strategy | Final global val MSE | Val MSE std | Non-increasing round fraction | Macro test F1 | Macro test PR-AUC | Macro test FPR | Status |
|---|---:|---:|---:|---:|---:|---:|---:|
| FEDAVG | 9.71377 | 21.91878 | 1.0000 | 0.5103 | 0.5842 | 0.0816 | available |
| FEDPROX | 10.29195 | 21.76781 | 0.9655 | 0.5256 | 0.5544 | 0.0800 | available |

### Global validation-MSE trajectory

| Round | FedAvg val MSE | FedProx val MSE |
|---|---:|---:|
| 1 | 129.86216 | 128.53472 |
| 2 | 46.12668 | 48.86405 |
| 3 | 29.54280 | 30.04607 |
| 4 | 24.42165 | 24.92450 |
| 5 | 21.13093 | 20.93407 |
| 6 | 18.77386 | 18.17134 |
| 7 | 17.07659 | 16.98577 |
| 8 | 15.95075 | 16.08916 |
| 9 | 15.29187 | 15.40143 |
| 10 | 14.50806 | 14.83727 |
| 11 | 13.89443 | 14.32535 |
| 12 | 13.34944 | 13.73255 |
| 13 | 12.83720 | 13.24516 |
| 14 | 12.55412 | 12.83659 |
| 15 | 12.33102 | 12.28148 |
| 16 | 12.14603 | 11.96393 |
| 17 | 12.02933 | 11.95224 |
| 18 | 11.70134 | 11.70551 |
| 19 | 11.55369 | 11.55242 |
| 20 | 11.27690 | 11.34291 |
| 21 | 11.05061 | 11.20593 |
| 22 | 10.79489 | 11.10005 |
| 23 | 10.67123 | 10.74102 |
| 24 | 10.41761 | 10.91427 |
| 25 | 10.35032 | 10.75860 |
| 26 | 10.23748 | 10.58003 |
| 27 | 10.16650 | 10.53826 |
| 28 | 9.99831 | 10.51881 |
| 29 | 9.95520 | 10.38844 |
| 30 | 9.71377 | 10.29195 |

### Per-client test performance (heterogeneous Non-IID organizations)

| Client | FedAvg F1 | FedAvg PR-AUC | FedProx F1 | FedProx PR-AUC |
|---|---:|---:|---:|---:|
| client_1 | 0.9252 | 0.9701 | 0.9240 | 0.9662 |
| client_2 | 0.7943 | 0.9128 | 0.8345 | 0.9162 |
| client_3 | 0.0314 | 0.5312 | 0.0609 | 0.4820 |
| client_4 | 0.5262 | 0.3530 | 0.5303 | 0.2675 |
| client_5 | 0.2745 | 0.1540 | 0.2784 | 0.1400 |

## 4. Privacy–utility trade-off — FL without DP vs DP

Epsilon and delta are cumulative per-client Opacus RDP accountant outputs at convergence. No epsilon is inferred when an accountant record is absent.

| Privacy setting | Max ε | Max δ | Macro test F1 | Macro test FPR | F1 degradation | FPR change | Status |
|---|---:|---:|---:|---:|---:|---:|---:|
| No DP | — | — | 0.5256 | 0.0800 | — | — | available_no_dp |
| DP (σ=0.8) | 3.5963 | 0.00000034 | 0.5107 | 0.0903 | 0.0149 | 0.0103 | available |
| DP (σ=1.5) | 1.1791 | 0.00000034 | 0.5720 | 0.0909 | -0.0464 | 0.0109 | available |

DP epsilon/delta values are emitted only from the persistent per-client Opacus RDP accountants; unavailable runs are not assigned estimated privacy budgets.

## 5. Data distribution sensitivity — IID vs Non-IID

IID mode reassigns only Normal training rows from the pooled training population; client validation and test partitions remain held out and unchanged.

| Training distribution | Macro test F1 | Macro test PR-AUC | Macro test FPR | Mean val MSE | Status |
|---|---:|---:|---:|---:|---:|
| Non-IID | 0.5236 | 0.5501 | 0.0839 | 12.76711 | available |
| IID (resampled) | 0.4963 | 0.5532 | 0.0815 | 12.89589 | available |

IID partitions are shuffled from the pooled Normal train-only population without replacement. Original client validation and test splits are unchanged.

## Held-out test metrics by organization

| Client | Precision | Recall | F1 | FPR | ROC-AUC | PR-AUC | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| client_1 | 0.9456 | 0.8950 | 0.9196 | 0.0802 | 0.9520 | 0.9599 | 86647 | 4986 | 57164 | 10162 |
| client_2 | 0.8921 | 0.6511 | 0.7528 | 0.0811 | 0.9075 | 0.8771 | 41675 | 5042 | 57108 | 22332 |
| client_3 | 0.4396 | 0.0998 | 0.1626 | 0.0928 | 0.5883 | 0.4603 | 4525 | 5769 | 56381 | 40822 |
| client_4 | 0.3920 | 0.7202 | 0.5077 | 0.0822 | 0.8858 | 0.2554 | 3295 | 5110 | 57039 | 1280 |
| client_5 | 0.1615 | 0.9290 | 0.2752 | 0.0831 | 0.9504 | 0.1982 | 995 | 5166 | 56983 | 76 |

**Macro rates:** precision=0.5662; recall=0.6590; f1=0.5236; fpr=0.0839; roc_auc=0.8568; pr_auc=0.5501
**Pooled confusion counts:** TP=137137; FP=26073; TN=284675; FN=74672

## Per-attack-family test breakdown

| Attack family | Attack flows | Recall | Precision | F1 | FPR | PR-AUC | Status |
|---|---:|---:|---:|---:|---:|---:|---:|
| DoS | 96809 | 0.8950 | 0.9456 | 0.9196 | 0.0802 | 0.9599 | ok |
| DDoS | 64007 | 0.6511 | 0.8921 | 0.7528 | 0.0811 | 0.8771 | ok |
| PortScan | 45347 | 0.0998 | 0.4396 | 0.1626 | 0.0928 | 0.4603 | ok |
| Brute Force | 4575 | 0.7202 | 0.3920 | 0.5077 | 0.0822 | 0.2554 | ok |
| Web Attacks | 1071 | 0.9290 | 0.1615 | 0.2752 | 0.0831 | 0.1982 | ok |

## Detection latency

Latency is measured on feature batches without labels. `ms/flow` is the measured batch latency divided by batch size.

| Inference stage | Batch size | ms/batch | ms/flow |
|---|---:|---:|---:|
| autoencoder | 512 | 2.572 | 0.005024 |
| winning clustering detector | 512 | 22.976 | 0.044876 |
| combined | 512 | 25.097 | 0.049017 |

## System and efficiency metrics

- Training time — local autoencoder training sum: **1667.370 s**.
- Training time — local evaluation pipeline wall: **1852.965 s**.
- Training time — centralized reference training: **787.726 s**.
- Training time — centralized evaluation pipeline wall: **869.785 s**.
- Training time — fedavg wall: **1753.498 s**.
- Training time — fedprox wall: **3287.712 s**.
- Training time — dp sigma 0 8 wall: **5459.298 s**.
- Training time — dp sigma 1 5 wall: **5293.010 s**.
- Training time — iid retraining wall: **933.390 s**.
- Communication upload: **24180000 bytes / 24.1800 MB**.
- Communication download: **48360000 bytes / 48.3600 MB**.
- SecAgg+ protocol overhead: **0 bytes / 0.0000 MB**.
- Communication total (payload + protocol): **72540000 bytes / 72.5400 MB**.
- Privacy budget at convergence: max ε=`1.179094755123053`, max δ=`3.4478954046450046e-07`.

## Methodological notes and artifact provenance

- Test labels and attack_category are read only after each prediction function has returned; test data never calibrates thresholds or selects detectors.
- Each local scaler and local clustering detector remains client-side; only Autoencoder weights are federated.
- The centralized reference pools the already client-scaled Normal train arrays. This is an offline benchmark over the Phase-2 client-scaled representation, not a production global-scaler deployment.
- The --reference-fl engine is a deterministic in-process algorithmic reference for smoke testing; production Flower runs should use the default Flower engine.
