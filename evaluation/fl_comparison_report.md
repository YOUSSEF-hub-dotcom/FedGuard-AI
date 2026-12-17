# Phase 4 - Federated comparison: Local vs FedAvg vs FedProx

Rounds: **30**, local epochs: **2**, FedProx mu: **0.05**, clients: 5, clustering detector: **dbscan** (Phase-3 global winner). Detector thresholds and tau_rec are calibrated on `val` (Normal only); metrics below are on the held-out `test` split.

## Hybrid detector (MEDIUM+ = anomaly) - macro average over clients, test split

| Setting | F1 | Precision | Recall | PR-AUC | FPR | Rec-only PR-AUC | Mean test MSE (Normal) |
|---|---:|---:|---:|---:|---:|---:|---:|
| local | 0.1501 | 0.4372 | 0.0955 | 0.5595 | 0.0165 | 0.5218 | 12.71674 |
| fedavg | 0.2455 | 0.4180 | 0.1872 | 0.5645 | 0.0163 | 0.5442 | 9.47550 |
| fedprox | 0.2339 | 0.4912 | 0.1701 | 0.5534 | 0.0170 | 0.5368 | 11.28292 |

## Per client (test): F1 / PR-AUC / FPR

| Client | Attack | local | fedavg | fedprox |
|---|---|:---:|:---:|:---:|
| client_1 | DoS | 0.387 / 0.954 / 0.017 | 0.761 / 0.966 / 0.017 | 0.698 / 0.963 / 0.018 |
| client_2 | DDoS | 0.299 / 0.877 / 0.016 | 0.411 / 0.900 / 0.016 | 0.351 / 0.885 / 0.016 |
| client_3 | PortScan | 0.015 / 0.524 / 0.016 | 0.005 / 0.453 / 0.016 | 0.029 / 0.531 / 0.017 |
| client_4 | Brute Force | 0.002 / 0.246 / 0.017 | 0.001 / 0.309 / 0.017 | 0.042 / 0.302 / 0.018 |
| client_5 | Web Attacks | 0.047 / 0.198 / 0.017 | 0.049 / 0.194 / 0.016 | 0.051 / 0.087 / 0.017 |

## Global MSE convergence (example-weighted mean val-Normal MSE across clients)

| Round | fedavg | fedprox |
|---:|---:|---:|
| 1 | 129.07807 | 136.53548 |
| 2 | 47.03635 | 54.65285 |
| 3 | 29.81850 | 33.22953 |
| 5 | 20.26050 | 22.01470 |
| 10 | 13.82840 | 15.78525 |
| 15 | 11.72158 | 14.11449 |
| 20 | 10.66555 | 12.73985 |
| 25 | 9.90756 | 11.89163 |
| 30 | 9.46112 | 11.29012 |

Reference - mean val-Normal MSE of the purely local models: **12.70112**.

## Communication cost

| Strategy | Down (fit) MB | Up (fit) MB | Down (eval) MB | Total MB |
|---|---:|---:|---:|---:|
| fedavg | 6.04 | 6.04 | 6.04 | 18.14 |
| fedprox | 6.04 | 6.04 | 6.04 | 18.14 |

Selected global model (best final mean val PR-AUC during FL): **fedavg**.
