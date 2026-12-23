# FedGuard AI - CV summary (what can be claimed, and what cannot)

All numbers: 3 seeds, macro over 5 clients, thresholds calibrated on validation Normal data (target FPR 5 %), CICIDS2017.
Regenerate / verify with `python -m evaluation.build_results` -> `docs/RESULTS.md`. If a number there differs from this page, the
generated file wins - update this page.

## Project in one paragraph
Federated, privacy-aware network intrusion detection: a per-client autoencoder + latent-space cluster detector trained on Normal
traffic only, FedAvg/FedProx aggregation (Flower), differential privacy (Opacus), a FastAPI inference service with a Streamlit
dashboard, SHAP explainability, Prometheus monitoring with drift detection, and a Docker Compose deployment. The most valuable part
is the *evaluation audit*: I found and fixed several flaws in my own earlier pipeline and measured what actually helps.

## CV bullets (pick 3-5)
- Built an end-to-end federated intrusion-detection system on CICIDS2017 (autoencoder + DBSCAN, FedAvg/FedProx on Flower, Opacus
  DP), served through FastAPI/Streamlit and deployed with Docker Compose plus Prometheus monitoring (PSI input-drift, flag-rate
  alerts) — ~170 automated tests.
- Audited my own evaluation and fixed four methodological flaws: a "Non-IID" partition that was IID by construction (client Normal
  data indistinguishable, AUC 0.495), feature scaling that clipped 4.7 % of Normal and 9 % of attack cells, a hybrid threshold that
  flagged ~8 % of Normal flows instead of the 5 % target (now jointly calibrated, FPR 4.9-5.0 %), and 8 zero-inflated features holding 89 % of the
  scaled variance.
- Showed with paired tests over 3 seeds that the variance fix raises the local detector's detection rate at a strict 1 % FPR from
  26 % to 41 % (p = 0.019; DoS 35 % → 62 %, p = 0.001) with no loss at 5 % FPR.
- Quantified cross-site transfer: a trained pipeline moved to another client roughly doubles its false-alarm rate (≈ 5 % → ≈ 10 %) and
  loses 19-24 points of TPR@5 %FPR, consistently across seeds for local and federated models; re-fitting the detector and threshold
  on the new site recovers about half of that gap (leave-one-client-out, single seed: 62 % → 72 % vs 84 % for a locally trained model).
- Used SHAP (PermutationExplainer, chosen over KernelExplainer after measuring rank stability 0.98 vs 0.37) and a model-free
  separability analysis to explain why Web Attacks evade a Normal-only detector (flow-feature values lie inside the Normal range).

## Honest framing for interviews
- *"Did federated learning beat local training?"* No, not in accuracy: local models were more accurate and more stable across seeds.
  The measured value of the federated model is limited to a small, non-significant gain when onboarding a new site. I report that
  instead of a flattering headline.
- *"What is the biggest limitation?"* One-class detection cannot see attacks that live inside the Normal range (Web Attacks, recall
  ≈ 4-11 %); the "organizations" are blocks of one capture; 3 seeds give low statistical power.
- *"What did you learn?"* Preprocessing and evaluation design moved the results more than the choice of FL algorithm; a cheap proxy model
  overstated a fix's benefit (PCA predicted +19 points of recall at 5 % FPR; the real pipeline showed no change at 5 % FPR and +15 points at
  1 % FPR), so I verify on the real pipeline.

## Do NOT claim
- That FL improves detection accuracy, that FedProx beats FedAvg, or that differential privacy "costs nothing" (see `docs/RESULTS.md`
  section 6 for what was actually measured).
- Detection of Web Attacks, or generalisation of Brute-Force detection beyond the targeted ports.
- Production readiness: no API authentication, no FL client authentication, SecAgg+ not exercised in the evaluation.
- That the flag-rate / PSI alerts identify attacks or drift reliably (they are investigation triggers).
