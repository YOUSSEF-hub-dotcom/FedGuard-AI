# Clustering comparison - K-Means vs DBSCAN vs HDBSCAN (12-D latent space)

Selection metric: **f1** on each client's `val` split (tie-break: the other of F1 / PR-AUC). Detector thresholds are calibrated on val-Normal latents only (percentile 95.0); latency = ms per 1000 flows (best of 3).

### Validation

| Client | Detector | Prec | Rec | F1 | PR-AUC | FPR | Latency ms/1k | Winner |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| client_1 | kmeans | 0.6140 | 0.1167 | 0.1961 | 0.6221 | 0.0500 | 0.2252 |  |
| client_1 | dbscan | 0.9251 | 0.9056 | 0.9152 | 0.9285 | 0.0500 | 3.2291 | **yes** |
| client_1 | hdbscan | 0.8224 | 0.3398 | 0.4809 | 0.8255 | 0.0500 | 4.3736 |  |
| client_2 | kmeans | 0.8326 | 0.3649 | 0.5075 | 0.6678 | 0.0500 | 0.1306 |  |
| client_2 | dbscan | 0.9096 | 0.7380 | 0.8149 | 0.9230 | 0.0500 | 4.3385 | **yes** |
| client_2 | hdbscan | 0.8730 | 0.5042 | 0.6392 | 0.8308 | 0.0500 | 4.6562 |  |
| client_3 | kmeans | 0.8355 | 0.3726 | 0.5154 | 0.7078 | 0.0500 | 0.1238 |  |
| client_3 | dbscan | 0.9168 | 0.8082 | 0.8591 | 0.9165 | 0.0500 | 4.9696 | **yes** |
| client_3 | hdbscan | 0.8899 | 0.5928 | 0.7115 | 0.8877 | 0.0500 | 6.3119 |  |
| client_4 | kmeans | 0.8617 | 0.4571 | 0.5973 | 0.7642 | 0.0500 | 0.2859 |  |
| client_4 | dbscan | 0.9199 | 0.8426 | 0.8796 | 0.9276 | 0.0500 | 6.7898 | **yes** |
| client_4 | hdbscan | 0.7722 | 0.2487 | 0.3763 | 0.7806 | 0.0500 | 8.7957 |  |
| client_5 | kmeans | 0.6828 | 0.1579 | 0.2565 | 0.5763 | 0.0500 | 0.2866 |  |
| client_5 | dbscan | 0.9221 | 0.8686 | 0.8946 | 0.9446 | 0.0500 | 8.5451 | **yes** |
| client_5 | hdbscan | 0.8168 | 0.3272 | 0.4672 | 0.7891 | 0.0500 | 9.3691 |  |

### Mean over clients (val)

| Detector | F1 | PR-AUC | FPR | Latency ms/1k |
|---|---:|---:|---:|---:|
| kmeans | 0.4146 | 0.6676 | 0.0500 | 0.210 |
| dbscan | 0.8727 | 0.9280 | 0.0500 | 5.574 |
| hdbscan | 0.5350 | 0.8227 | 0.0500 | 6.701 |

**Global winner: `dbscan`** (per-client votes: {'dbscan': 5}).

### Hybrid scorer on `test` (client winner + reconstruction error)

| Client | Winner | Hybrid F1 | Hybrid PR-AUC | Hybrid FPR | Rec-only F1 | Cluster-only F1 | HIGH precision |
|---|---|---:|---:|---:|---:|---:|---:|
| client_1 | dbscan | 0.8960 | 0.9214 | 0.0485 | 0.7475 | 0.8709 | 0.9769 |
| client_2 | dbscan | 0.7919 | 0.9168 | 0.0504 | 0.7687 | 0.7284 | 0.9713 |
| client_3 | dbscan | 0.8756 | 0.9270 | 0.0485 | 0.7472 | 0.8022 | 0.9606 |
| client_4 | dbscan | 0.8692 | 0.9314 | 0.0521 | 0.7567 | 0.7972 | 0.9674 |
| client_5 | dbscan | 0.9037 | 0.9327 | 0.0481 | 0.7549 | 0.8613 | 0.9777 |
