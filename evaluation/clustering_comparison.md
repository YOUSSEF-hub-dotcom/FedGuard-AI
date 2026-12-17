# Clustering comparison - K-Means vs DBSCAN vs HDBSCAN (12-D latent space)

Selection metric: **f1** on each client's `val` split (tie-break: the other of F1 / PR-AUC). Detector thresholds are calibrated on val-Normal latents only (percentile 95.0); latency = ms per 1000 flows (best of 3).

### Validation

| Client | Detector | Prec | Rec | F1 | PR-AUC | FPR | Latency ms/1k | Winner |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| client_1 | kmeans | 0.7135 | 0.0799 | 0.1438 | 0.8446 | 0.0500 | 0.2536 |  |
| client_1 | dbscan | 0.9628 | 0.8313 | 0.8922 | 0.9448 | 0.0500 | 3.2766 | **yes** |
| client_1 | hdbscan | 0.3063 | 0.0142 | 0.0271 | 0.7266 | 0.0500 | 3.0311 |  |
| client_2 | kmeans | 0.7869 | 0.1794 | 0.2921 | 0.7338 | 0.0500 | 0.2459 |  |
| client_2 | dbscan | 0.9226 | 0.5790 | 0.7115 | 0.8896 | 0.0500 | 2.5959 | **yes** |
| client_2 | hdbscan | 0.2730 | 0.0182 | 0.0342 | 0.6371 | 0.0500 | 3.4852 |  |
| client_3 | kmeans | 0.0920 | 0.0069 | 0.0129 | 0.4004 | 0.0500 | 0.4173 |  |
| client_3 | dbscan | 0.2906 | 0.0281 | 0.0512 | 0.6119 | 0.0500 | 3.5292 |  |
| client_3 | hdbscan | 0.5439 | 0.0817 | 0.1421 | 0.5621 | 0.0500 | 5.1579 | **yes** |
| client_4 | kmeans | 0.0016 | 0.0011 | 0.0013 | 0.1071 | 0.0500 | 0.3554 |  |
| client_4 | dbscan | 0.3166 | 0.3148 | 0.3157 | 0.2715 | 0.0500 | 3.3945 | **yes** |
| client_4 | hdbscan | 0.0080 | 0.0055 | 0.0065 | 0.0843 | 0.0500 | 3.8822 |  |
| client_5 | kmeans | 0.0266 | 0.0793 | 0.0399 | 0.0233 | 0.0500 | 0.3412 |  |
| client_5 | dbscan | 0.2418 | 0.9244 | 0.3833 | 0.2564 | 0.0500 | 2.3601 | **yes** |
| client_5 | hdbscan | 0.0022 | 0.0065 | 0.0033 | 0.0305 | 0.0500 | 2.9770 |  |

### Mean over clients (val)

| Detector | F1 | PR-AUC | FPR | Latency ms/1k |
|---|---:|---:|---:|---:|
| kmeans | 0.0980 | 0.4219 | 0.0500 | 0.323 |
| dbscan | 0.4708 | 0.5948 | 0.0500 | 3.031 |
| hdbscan | 0.0426 | 0.4081 | 0.0500 | 3.707 |

**Global winner: `dbscan`** (per-client votes: {'dbscan': 4, 'hdbscan': 1}).

### Hybrid scorer on `test` (client winner + reconstruction error)

| Client | Winner | Hybrid F1 | Hybrid PR-AUC | Hybrid FPR | Rec-only F1 | Cluster-only F1 | HIGH precision |
|---|---|---:|---:|---:|---:|---:|---:|
| client_1 | dbscan | 0.9145 | 0.9607 | 0.0807 | 0.9130 | 0.8917 | 0.9859 |
| client_2 | dbscan | 0.7528 | 0.8771 | 0.0811 | 0.6727 | 0.7121 | 0.9619 |
| client_3 | hdbscan | 0.1626 | 0.4603 | 0.0928 | 0.0408 | 0.1410 | 0.3129 |
| client_4 | dbscan | 0.5077 | 0.2554 | 0.0822 | 0.5962 | 0.3146 | 0.5693 |
| client_5 | dbscan | 0.2752 | 0.1982 | 0.0831 | 0.0322 | 0.3728 | 0.0515 |
