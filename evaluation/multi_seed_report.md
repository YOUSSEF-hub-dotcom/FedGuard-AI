# FedGuard AI - Multi-seed Evaluation

Runs aggregated: **3** (seed_42, seed_43, seed_44). Values are mean ± std across seeds (sample std). With few seeds the std is itself noisy: read 'consistent' as an indication, not a proof.

## Systems (macro over clients)

| System | f1 | fpr | roc_auc | pr_auc_lift | tpr_at_1pct_fpr | tpr_at_5pct_fpr | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| centralized | 0.748 ± 0.010 | 0.049 ± 0.000 | 0.937 ± 0.007 | 0.815 ± 0.009 | 0.244 ± 0.060 | 0.675 ± 0.024 | 3 |
| fedavg | 0.796 ± 0.095 | 0.050 ± 0.000 | 0.952 ± 0.013 | 0.851 ± 0.058 | 0.336 ± 0.164 | 0.721 ± 0.135 | 3 |
| federated | 0.795 ± 0.094 | 0.049 ± 0.000 | 0.951 ± 0.013 | 0.841 ± 0.054 | 0.255 ± 0.165 | 0.720 ± 0.134 | 3 |
| fedprox | 0.845 ± 0.034 | 0.050 ± 0.001 | 0.955 ± 0.008 | 0.846 ± 0.009 | 0.228 ± 0.078 | 0.791 ± 0.056 | 3 |
| iid_resampled | 0.828 ± 0.037 | 0.050 ± 0.000 | 0.955 ± 0.004 | 0.853 ± 0.010 | 0.263 ± 0.033 | 0.764 ± 0.059 | 3 |
| local_only | 0.881 ± 0.018 | 0.050 ± 0.000 | 0.966 ± 0.003 | 0.884 ± 0.007 | 0.263 ± 0.019 | 0.848 ± 0.031 | 3 |
| no_dp | 0.845 ± 0.034 | 0.050 ± 0.001 | 0.955 ± 0.008 | 0.846 ± 0.009 | 0.228 ± 0.078 | 0.791 ± 0.056 | 3 |
| non_iid | 0.881 ± 0.018 | 0.050 ± 0.000 | 0.966 ± 0.003 | 0.884 ± 0.007 | 0.263 ± 0.019 | 0.848 ± 0.031 | 3 |

## Paired per-seed differences (A − B)

Positive = A higher. `+k/-m` counts seeds where A>B / A<B. **Consistent** = same sign in every seed; **> std** = |mean| exceeds the std of the differences.

| Comparison | Metric | mean diff ± std | seeds | consistent | > std |
|---|---|---:|---:|:---:|:---:|
| federated - local_only | f1 | -0.0866 ± 0.0856 | +0/-3 | yes | yes |
| federated - local_only | fpr | -0.0001 ± 0.0001 | +0/-3 | yes | no |
| federated - local_only | roc_auc | -0.0145 ± 0.0119 | +0/-3 | yes | yes |
| federated - local_only | pr_auc_lift | -0.0433 ± 0.0513 | +1/-2 | no | no |
| federated - local_only | tpr_at_1pct_fpr | -0.0083 ± 0.1546 | +1/-2 | no | no |
| federated - local_only | tpr_at_5pct_fpr | -0.1276 ± 0.1211 | +0/-3 | yes | yes |
| federated - centralized | f1 | +0.0462 ± 0.0907 | +2/-1 | no | no |
| federated - centralized | fpr | +0.0000 ± 0.0004 | +1/-2 | no | no |
| federated - centralized | roc_auc | +0.0145 ± 0.0067 | +3/-0 | yes | yes |
| federated - centralized | pr_auc_lift | +0.0257 ± 0.0455 | +2/-1 | no | no |
| federated - centralized | tpr_at_1pct_fpr | +0.0104 ± 0.1956 | +1/-2 | no | no |
| federated - centralized | tpr_at_5pct_fpr | +0.0453 ± 0.1110 | +2/-1 | no | no |
| fedprox - fedavg | f1 | +0.0495 ± 0.0700 | +2/-1 | no | no |
| fedprox - fedavg | fpr | -0.0001 ± 0.0005 | +1/-2 | no | no |
| fedprox - fedavg | roc_auc | +0.0031 ± 0.0059 | +2/-1 | no | no |
| fedprox - fedavg | pr_auc_lift | -0.0048 ± 0.0502 | +1/-2 | no | no |
| fedprox - fedavg | tpr_at_1pct_fpr | -0.1084 ± 0.2402 | +1/-2 | no | no |
| fedprox - fedavg | tpr_at_5pct_fpr | +0.0701 ± 0.0917 | +2/-1 | no | no |
| iid_resampled - non_iid | f1 | -0.0538 ± 0.0209 | +0/-3 | yes | yes |
| iid_resampled - non_iid | fpr | +0.0002 ± 0.0005 | +2/-1 | no | no |
| iid_resampled - non_iid | roc_auc | -0.0109 ± 0.0021 | +0/-3 | yes | yes |
| iid_resampled - non_iid | pr_auc_lift | -0.0310 ± 0.0038 | +0/-3 | yes | yes |
| iid_resampled - non_iid | tpr_at_1pct_fpr | -0.0001 ± 0.0256 | +1/-2 | no | no |
| iid_resampled - non_iid | tpr_at_5pct_fpr | -0.0839 ± 0.0322 | +0/-3 | yes | yes |

## Per-attack-family results (top-level `per_attack_family` of each run)

| Family | recall | roc_auc | tpr_at_1pct_fpr | pr_auc_lift |
|---|---:|---:|---:|---:|
| Brute Force | 0.807 ± 0.123 | 0.966 ± 0.010 | 0.133 ± 0.145 | 0.195 ± 0.059 |
| DDoS | 0.947 ± 0.023 | 0.981 ± 0.002 | 0.323 ± 0.008 | 0.828 ± 0.006 |
| DoS | 0.881 ± 0.019 | 0.974 ± 0.002 | 0.347 ± 0.035 | 0.860 ± 0.005 |
| PortScan | 0.662 ± 0.086 | 0.932 ± 0.006 | 0.018 ± 0.022 | 0.496 ± 0.044 |
| Web Attacks | 0.039 ± 0.002 | 0.796 ± 0.014 | 0.005 ± 0.005 | 0.005 ± 0.001 |

## Cross-client transfer (scaling = `source`; seeds: seed_42, seed_43, seed_44)

*Own* = each client's pipeline on its own test split; *other* = the same pipeline deployed on another client's traffic (thresholds NOT re-tuned). `drop` = other − own per seed; **consistent** = same sign in every seed (needs >= 3 seeds).

| Paradigm | Metric | own | other | drop (other − own) | seeds + / - | consistent |
|---|---|---:|---:|---:|---:|:---:|
| local_only | fpr | 5.0 ± 0.0 % | 9.7 ± 0.5 % | +4.7 ± 0.6 pts | +3/-0 | yes |
| local_only | tpr_at_1pct_fpr | 26.3 ± 1.9 % | 18.5 ± 1.5 % | -7.8 ± 1.4 pts | +0/-3 | yes |
| local_only | tpr_at_5pct_fpr | 84.8 ± 3.1 % | 61.6 ± 0.6 % | -23.2 ± 2.7 pts | +0/-3 | yes |
| local_only | roc_auc | 0.966 ± 0.003 | 0.937 ± 0.002 | -0.028 ± 0.001 | +0/-3 | yes |
| local_only | f1 | 0.881 ± 0.018 | 0.851 ± 0.015 | -0.030 ± 0.004 | +0/-3 | yes |
| fedavg | fpr | 5.0 ± 0.0 % | 9.3 ± 0.5 % | +4.4 ± 0.5 pts | +3/-0 | yes |
| fedavg | tpr_at_1pct_fpr | 33.6 ± 16.4 % | 23.1 ± 11.0 % | -10.5 ± 5.9 pts | +0/-3 | yes |
| fedavg | tpr_at_5pct_fpr | 72.1 ± 13.5 % | 53.0 ± 13.4 % | -19.0 ± 0.5 pts | +0/-3 | yes |
| fedavg | roc_auc | 0.952 ± 0.013 | 0.922 ± 0.017 | -0.029 ± 0.004 | +0/-3 | yes |
| fedavg | f1 | 0.796 ± 0.095 | 0.769 ± 0.093 | -0.027 ± 0.003 | +0/-3 | yes |
| fedprox | fpr | 5.0 ± 0.1 % | 9.3 ± 1.0 % | +4.4 ± 1.1 pts | +3/-0 | yes |
| fedprox | tpr_at_1pct_fpr | 22.8 ± 7.8 % | 11.9 ± 5.6 % | -10.9 ± 2.7 pts | +0/-3 | yes |
| fedprox | tpr_at_5pct_fpr | 79.1 ± 5.6 % | 54.7 ± 4.1 % | -24.4 ± 9.6 pts | +0/-3 | yes |
| fedprox | roc_auc | 0.955 ± 0.008 | 0.924 ± 0.002 | -0.030 ± 0.008 | +0/-3 | yes |
| fedprox | f1 | 0.845 ± 0.034 | 0.818 ± 0.028 | -0.028 ± 0.007 | +0/-3 | yes |

### Onboarding a new client - seed_42 (mean over the held-out clients)

| system | fpr | tpr_at_1pct_fpr | tpr_at_5pct_fpr | roc_auc | f1 | clients |
|---|---:|---:|---:|---:|---:|---:|
| local_own | 4.9 % | 27.4 % | 83.5 % | 0.965 | 0.874 | 5 |
| local_zero_shot | 9.7 % | 20.1 % | 61.9 % | 0.937 | 0.844 | 5 |
| local_ae_transfer | 5.0 % | 29.0 % | 72.4 % | 0.951 | 0.794 | 5 |
| fed_all5 | 4.9 % | 44.4 % | 81.3 % | 0.961 | 0.858 | 5 |
| fed_loco | 5.0 % | 36.0 % | 75.9 % | 0.957 | 0.825 | 5 |

*fed_loco − local_ae_transfer, tpr_at_1pct_fpr: +7.1 pts; fed_loco higher on 3/5 clients.*

*fed_loco − local_ae_transfer, tpr_at_5pct_fpr: +3.4 pts; fed_loco higher on 4/5 clients.*

*fed_loco − local_ae_transfer, roc_auc: +0.0063; fed_loco higher on 4/5 clients.*
