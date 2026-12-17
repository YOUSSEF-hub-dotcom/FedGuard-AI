# Phase 5 - Privacy & security evaluation

Generated 2026-12-08T19:13:08+00:00 | data: **data/clients (CICIDS2017 partitions)** | strategy **fedprox**, 3 rounds | overall: **ALL CHECKS PASSED**

| Check | Result | Evidence |
|---|---|---|
| payload_leakage | PASS | 11 payloads inspected; all weight-only: True; metrics whitelist ok: True |
| tls | PASS | all 12 certificate checks pass (RSA-3072, 364 days left); gRPC TLS handshake ok, plaintext + untrusted-CA clients rejected |
| secure_aggregation | PASS | protocol active=True; plaintext parameter records uploaded=0; masked vectors uniform & uncorrelated=True (max /corr/=0.025); max /SecAgg aggregate - plain FedAvg/=9.46e-06 (tol 0.001) |
| dp_mechanics | PASS | per-sample grad norms up to 15.26 (C=1.0); //sum of clipped// = 9.166 <= B*C = 61.0; noise std 1.0024 vs sigma*C = 1.0000 |
| dp_accounting | PASS | 5 clients accounted; final epsilon in [1.169, 1.169] |

## Transport security (TLS)

Certificate checks: files_exist=ok, parseable=ok, ca_is_ca=ok, server_signed_by_ca=ok, key_matches_certificate=ok, ca_in_validity_window=ok, server_in_validity_window=ok, not_expiring_soon=ok, san_matches_host=ok, server_auth_eku=ok, key_strength_ok=ok, sha2_signature=ok

Live gRPC handshake: {'tls_roundtrip': True, 'plaintext_client_rejected': True, 'untrusted_ca_rejected': True}

## Secure aggregation

Protocol **SecAgg+** via `flower_secaggplus_workflow` (active: **True**), Flower 1.13.1.

| Parameter | Value |
|---|---|
| num_clients | 5 |
| num_shares | 5 |
| reconstruction_threshold | 3 |
| neighbours_per_client | 5 |
| max_colluders_tolerated | 2 |
| max_dropouts_tolerated | 2 |
| num_shares_requested | 5 |
| reconstruction_threshold_requested | 3 |
| clipping_range | 8.0 |
| quantization_range | 4194304 |
| modulus_range | 4294967296 |
| max_weight | 1000000.0 |
| quantisation_step | 3.814697265625e-06 |

Server observes: num_examples per client; scalar fit/evaluate metrics (train_loss, epsilon, val metrics ...); the aggregated global model (public output of FL); ciphertext / public-key traffic of the protocol.

Server does NOT observe: any individual client's weight update (only masked uint32 vectors are uploaded); partial sums over fewer than all active clients.

Masking evidence (server-visible masked upload vs the client's true update):

| Round | Client node | corr(masked, true) | mean/modulus | std/modulus |
|---:|---:|---:|---:|---:|
| 1 | 1 | -0.0003 | 0.5021 | 0.2891 |
| 1 | 2 | +0.0113 | 0.4976 | 0.2895 |
| 1 | 3 | -0.0005 | 0.4997 | 0.2887 |
| 1 | 4 | +0.0038 | 0.4985 | 0.2882 |
| 1 | 5 | -0.0101 | 0.4992 | 0.2879 |
| 2 | 1 | +0.0012 | 0.5013 | 0.2880 |
| 2 | 2 | -0.0093 | 0.5007 | 0.2881 |
| 2 | 3 | -0.0090 | 0.4971 | 0.2895 |
| 2 | 4 | +0.0092 | 0.4949 | 0.2889 |
| 2 | 5 | +0.0030 | 0.5022 | 0.2902 |
| 3 | 1 | -0.0023 | 0.4973 | 0.2901 |
| 3 | 2 | +0.0059 | 0.4993 | 0.2894 |
| 3 | 3 | -0.0030 | 0.4931 | 0.2869 |
| 3 | 4 | -0.0142 | 0.5014 | 0.2896 |
| 3 | 5 | +0.0248 | 0.4937 | 0.2891 |

(Uniform over the modulus => mean 0.5, std 0.2887; correlation ~ 0.)

## Differential privacy (Opacus, RDP accountant)

| Client | N_train | sigma | C | q | steps | delta | final epsilon | independent epsilon | delta adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| client_1 | 290032 | 1.0 | 1.0 | 0.0018 | 3402 | 3.45e-07 | 1.169 | 1.169 | True |
| client_2 | 290032 | 1.0 | 1.0 | 0.0018 | 3402 | 3.45e-07 | 1.169 | 1.169 | True |
| client_3 | 290032 | 1.0 | 1.0 | 0.0018 | 3402 | 3.45e-07 | 1.169 | 1.169 | True |
| client_4 | 290032 | 1.0 | 1.0 | 0.0018 | 3402 | 3.45e-07 | 1.169 | 1.169 | True |
| client_5 | 290032 | 1.0 | 1.0 | 0.0018 | 3402 | 3.45e-07 | 1.169 | 1.169 | True |

Cumulative epsilon by round:

| Round | client_1 | client_2 | client_3 | client_4 | client_5 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.083 | 1.083 | 1.083 | 1.083 | 1.083 |
| 2 | 1.126 | 1.126 | 1.126 | 1.126 | 1.126 |
| 3 | 1.169 | 1.169 | 1.169 | 1.169 | 1.169 |

## Payload leakage audit

| Payload | Arrays | Elements | Raw rows found | Verdict |
|---|---:|---:|---:|---|
| server->client global model | 20 | 9435 | 0 | PASS |
| client_1->server update (as plaintext Parameters) | 20 | 9435 | 0 | PASS |
| client_2->server update (as plaintext Parameters) | 20 | 9435 | 0 | PASS |
| client_3->server update (as plaintext Parameters) | 20 | 9435 | 0 | PASS |
| client_4->server update (as plaintext Parameters) | 20 | 9435 | 0 | PASS |
| client_5->server update (as plaintext Parameters) | 20 | 9435 | 0 | PASS |
| client_1->server SecAgg masked upload | 21 | 9436 | 0 | PASS |
| client_2->server SecAgg masked upload | 21 | 9436 | 0 | PASS |
| client_3->server SecAgg masked upload | 21 | 9436 | 0 | PASS |
| client_4->server SecAgg masked upload | 21 | 9436 | 0 | PASS |
| client_5->server SecAgg masked upload | 21 | 9436 | 0 | PASS |

## Caveats

- Opacus noise uses torch's non-cryptographic PRNG (secure_mode needs torchcsprng).
- Client-level DP is applied on each client's local DP-SGD steps (sample-level guarantee per client, Poisson-sampled mini-batches); it is not a user-level guarantee over the whole federation.
- TLS uses a private CA and authenticates the server only (no client certificates / mTLS).
- SecAgg+ hides individual updates from an honest-but-curious server; num_examples and scalar metrics stay visible.
