"""Automated privacy verification (Phase 5.4).

Each ``check_*`` function returns ``{"passed": bool, "detail": str, ...evidence}``; :func:`run_audit` combines them into the
document written to ``evaluation/privacy_metrics.json`` and rendered by :func:`render_report`.

Checks
------
1. ``payload_leakage``     serialized Flower ``Parameters`` hold ONLY model-weight arrays: exact shapes/dtypes, element count
                           far below the data size, no raw flow row / feature name / metadata column bytes, whitelisted metrics.
2. ``tls``                 certificate chain, validity window, SAN, key match + a real gRPC handshake (plaintext / wrong-CA rejected).
3. ``secure_aggregation``  real SecAgg+ ran (no plaintext parameter records uploaded), masked vectors are uniform and
                           uncorrelated with the true update, and the unmasked aggregate equals plain weighted FedAvg.
4. ``dp_mechanics``        per-sample gradients really are clipped to C and the injected noise has std sigma*C.
5. ``dp_accounting``       per-client epsilon > 0, finite, non-decreasing across rounds, delta < 1/N_train, matches an
                           independent RDP recomputation, within the optional budget.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

import config

ALLOWED_FIT_METRICS = {"num_examples", "train_loss", "proximal_mu", "epsilon", "delta", "noise_multiplier", "max_grad_norm",
                       "sample_rate", "dp_steps", "delta_adjusted"}
FORBIDDEN_TOKENS = tuple(config.ID_COLUMNS) + (config.ROW_ID_COL, config.Y_COL, config.ATTACK_CAT_COL, config.LABEL_COL)


def _res(passed: bool, detail: str, **evidence) -> Dict[str, Any]:
    return {"passed": bool(passed), "detail": detail, **evidence}


# --------------------------------------------------------------------------- #
# 1. payload leakage
# --------------------------------------------------------------------------- #
def audit_parameters_payload(parameters, *, model_shapes: Sequence[tuple], raw_rows: np.ndarray, feature_names: Sequence[str],
                             label: str = "payload", masked: bool = False, max_rows: int = 2000) -> Dict[str, Any]:
    """Inspect a serialized ``flwr.common.Parameters`` (or a list of ndarrays already deserialized from a masked upload)."""
    from flwr.common import bytes_to_ndarray

    if hasattr(parameters, "tensors"):
        blobs = list(parameters.tensors)
        arrays = [bytes_to_ndarray(b) for b in blobs]
    else:
        arrays = list(parameters)
        from flwr.common import ndarray_to_bytes
        blobs = [ndarray_to_bytes(a) for a in arrays]
    expected = ([(1,)] if masked else []) + [tuple(s) for s in model_shapes]
    shapes_ok = [tuple(a.shape) for a in arrays] == expected
    dtype_ok = all((np.issubdtype(a.dtype, np.integer) if masked else a.dtype == np.float32) for a in arrays)
    numel = int(sum(a.size for a in arrays))
    model_numel = int(sum(int(np.prod(s)) for s in model_shapes))
    data_numel = int(raw_rows.size)
    size_ok = numel <= model_numel + (1 if masked else 0) and numel < data_numel
    joined = b"".join(blobs)
    rows = np.ascontiguousarray(raw_rows[:max_rows], dtype=np.float32)
    row_hits = sum(1 for r in rows if r.tobytes() in joined)
    # tokens < 4 bytes (e.g. the metadata column "y") match random float bytes by chance and prove nothing
    token_hits = [t for t in list(feature_names) + list(FORBIDDEN_TOKENS) if len(t) >= 4 and t.encode() in joined]
    ok = shapes_ok and dtype_ok and size_ok and row_hits == 0 and not token_hits
    return _res(ok, f"{label}: {len(arrays)} arrays, {numel} elements (model has {model_numel}; local data has {data_numel}); "
                    f"{row_hits} raw rows and {len(token_hits)} feature/metadata names found in {len(joined)} bytes",
                label=label, arrays=len(arrays), elements=numel, model_elements=model_numel, shapes_match_model=shapes_ok,
                dtype_ok=dtype_ok, raw_row_matches=row_hits, forbidden_tokens_found=token_hits, bytes=len(joined))


def audit_fit_metrics(history: Mapping[str, Any]) -> Dict[str, Any]:
    keys, bad = set(), set()
    for r in history["rounds"]:
        for m in r["fit"]["clients"].values():
            for k, v in m.items():
                keys.add(k)
                if k not in ALLOWED_FIT_METRICS or not isinstance(v, (int, float)):
                    bad.add(k)
    return _res(not bad, f"fit metrics keys {sorted(keys)}; non-whitelisted/non-scalar: {sorted(bad)}",
                keys=sorted(keys), violations=sorted(bad))


def check_payload_leakage(result: Mapping[str, Any], model_shapes: Sequence[tuple]) -> Dict[str, Any]:
    from flwr.common import ndarrays_to_parameters
    feats = next(iter(result["clients"].values())).data.features
    parts: List[Dict[str, Any]] = []
    c1 = result["clients"]["client_1"]
    parts.append(audit_parameters_payload(ndarrays_to_parameters(result["parameters"]), model_shapes=model_shapes,
                                          raw_rows=c1.data.X_train, feature_names=feats, label="server->client global model"))
    for (rnd, nid), (params, _n) in sorted(result["plaintext_updates"].items()):
        if rnd != 1:
            continue
        c = result["clients"][f"client_{nid}"]
        parts.append(audit_parameters_payload(ndarrays_to_parameters(params), model_shapes=model_shapes, raw_rows=c.data.X_train,
                                              feature_names=feats, label=f"client_{nid}->server update (as plaintext Parameters)"))
    for (rnd, nid), arrays in sorted(result["masked_vectors"].items()):
        if rnd != 1:
            continue
        c = result["clients"][f"client_{nid}"]
        parts.append(audit_parameters_payload(arrays, model_shapes=model_shapes, raw_rows=c.data.X_train, feature_names=feats,
                                              label=f"client_{nid}->server SecAgg masked upload", masked=True))
    metrics = audit_fit_metrics(result["history"])
    ok = all(p["passed"] for p in parts) and metrics["passed"]
    return _res(ok, f"{len(parts)} payloads inspected; all weight-only: {all(p['passed'] for p in parts)}; metrics whitelist ok: "
                    f"{metrics['passed']}", payloads=parts, metrics=metrics)


# --------------------------------------------------------------------------- #
# 2. TLS
# --------------------------------------------------------------------------- #
def check_tls(certs_dir: Optional[Path] = None, handshake: bool = True) -> Dict[str, Any]:
    from privacy.encryption import grpc_tls_handshake_check, validate_tls_materials
    rep = validate_tls_materials(certs_dir)
    hs = grpc_tls_handshake_check(certs_dir) if (handshake and rep.ok) else {}
    ok = rep.ok and (not handshake or (bool(hs) and all(hs.values())))
    return _res(ok, f"certificate checks failed: {rep.failed()}; handshake: {hs}" if not ok else
                f"all {len(rep.checks)} certificate checks pass ({rep.details.get('key')}, {rep.details.get('remaining_days')} days left); "
                f"gRPC TLS handshake ok, plaintext + untrusted-CA clients rejected",
                certificate=rep.to_dict(), handshake=hs)


# --------------------------------------------------------------------------- #
# 3. secure aggregation
# --------------------------------------------------------------------------- #
def check_secure_aggregation(result: Mapping[str, Any], *, agg_tol: float = 1e-3, max_abs_corr: float = 0.1) -> Dict[str, Any]:
    audit, wire, cfg = result["secagg_audit"], result["wire"], result["secagg_config"]
    ev: Dict[str, Any] = {"audit_record": audit}
    active = bool(audit["active"]) and audit["mode"] == "flower_secaggplus_workflow"
    no_plain = wire["plaintext_parameter_records_uploaded_in_fit"] == 0 and wire["fit_uploads"] > 0
    # masking statistics (round 1, every client)
    stats = []
    for (rnd, nid), arrays in sorted(result["masked_vectors"].items()):
        flat = np.concatenate([a.ravel() for a in arrays[1:]]).astype(np.float64)
        true = np.concatenate([p.ravel() for p in result["plaintext_updates"][(rnd, nid)][0]]).astype(np.float64)
        corr = float(np.corrcoef(flat, true)[0, 1]) if flat.std() > 0 and true.std() > 0 else 0.0
        frac = flat / float(cfg.modulus_range)
        stats.append({"round": rnd, "node": nid, "corr_with_true_update": corr, "mean_over_modulus": float(frac.mean()),
                      "std_over_modulus": float(frac.std()), "in_range": bool(flat.min() >= 0 and flat.max() < cfg.modulus_range)})
    # uniform on [0,1): mean 0.5, std 0.2887
    masked_ok = bool(stats) and all(abs(s["corr_with_true_update"]) < max_abs_corr and abs(s["mean_over_modulus"] - 0.5) < 0.02
                                    and abs(s["std_over_modulus"] - 0.2887) < 0.02 and s["in_range"] for s in stats)
    # aggregation correctness vs plain weighted FedAvg
    errs = {}
    for rnd, agg in result["aggregates"].items():
        ups = [result["plaintext_updates"][(rnd, n)] for n in result["node_ids"]]
        tot = sum(n for _, n in ups)
        exp = [sum(p[i].astype(np.float64) * n for p, n in ups) / tot for i in range(len(ups[0][0]))]
        errs[rnd] = float(max(np.abs(a - b).max() for a, b in zip(exp, agg)))
    agg_ok = bool(errs) and max(errs.values()) < agg_tol
    ok = active and no_plain and masked_ok and agg_ok
    return _res(ok, f"protocol active={active}; plaintext parameter records uploaded={wire['plaintext_parameter_records_uploaded_in_fit']}; "
                    f"masked vectors uniform & uncorrelated={masked_ok} (max |corr|={max((abs(s['corr_with_true_update']) for s in stats), default=float('nan')):.3f}); "
                    f"max |SecAgg aggregate - plain FedAvg|={max(errs.values(), default=float('nan')):.2e} (tol {agg_tol:g})",
                masking=stats, aggregate_error_by_round=errs, wire=wire, **ev)


# --------------------------------------------------------------------------- #
# 4. DP mechanics (clipping + noise)
# --------------------------------------------------------------------------- #
def check_dp_mechanics(*, n_features: int = 63, sigma: float = config.DP_NOISE_MULTIPLIER, max_grad_norm: float = config.DP_MAX_GRAD_NORM,
                       seed: int = config.RANDOM_SEED) -> Dict[str, Any]:
    """Run one Opacus step on a synthetic batch and measure clipping + noise directly on the optimizer internals."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from models.autoencoder import NetworkAutoencoder
    from privacy.differential_privacy import DPConfig, DifferentialPrivacyManager

    torch.manual_seed(seed)
    X = (torch.randn(256, n_features) * 3.0)
    model = NetworkAutoencoder(n_features).train()
    mgr = DifferentialPrivacyManager(DPConfig(enabled=True, noise_multiplier=sigma, max_grad_norm=max_grad_norm), seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gs, dpo, dpl = mgr.make_private(model, opt, DataLoader(TensorDataset(X), batch_size=64, shuffle=True))
    (xb,) = next(iter(dpl))
    while len(xb) < 8:
        (xb,) = next(iter(dpl))
    dpo.zero_grad(set_to_none=True)
    loss = torch.mean((gs(xb) - xb) ** 2)
    loss.backward()
    raw = torch.sqrt(sum((p.grad_sample.reshape(len(xb), -1) ** 2).sum(1) for p in gs.parameters()))
    dpo.clip_and_accumulate()
    summed_norm = float(torch.sqrt(sum((p.summed_grad ** 2).sum() for p in gs.parameters())))
    dpo.add_noise()
    noise = torch.cat([(p.grad - p.summed_grad).reshape(-1) for p in gs.parameters()])
    measured = float(noise.std())
    target = sigma * max_grad_norm
    bound = len(xb) * max_grad_norm
    clip_ok = summed_norm <= bound * (1 + 1e-4) and bool((raw > max_grad_norm).any())
    noise_ok = abs(measured / target - 1.0) < 0.05
    return _res(clip_ok and noise_ok and bool(torch.isfinite(loss)),
                f"per-sample grad norms up to {float(raw.max()):.2f} (C={max_grad_norm}); ||sum of clipped|| = {summed_norm:.3f} <= B*C = {bound:.1f}; "
                f"noise std {measured:.4f} vs sigma*C = {target:.4f}",
                batch=len(xb), max_raw_per_sample_norm=float(raw.max()), clipped_sum_norm=summed_norm, clipped_sum_bound=float(bound),
                noise_std_measured=measured, noise_std_expected=float(target), loss_finite=bool(torch.isfinite(loss)))


# --------------------------------------------------------------------------- #
# 5. DP accounting
# --------------------------------------------------------------------------- #
def check_dp_accounting(result: Mapping[str, Any], epsilon_budget: Optional[float] = config.DP_EPSILON_BUDGET) -> Dict[str, Any]:
    from privacy.differential_privacy import independent_epsilon, max_allowed_delta
    per_client: Dict[str, Any] = {}
    all_ok = True
    for cid, client in sorted(result["clients"].items()):
        mgr = client.dp
        if mgr is None or not mgr.round_records:
            per_client[cid] = {"ok": False, "reason": "no DP records"}
            all_ok = False
            continue
        recs = mgr.round_records
        eps = [r["epsilon"] for r in recs]
        n = recs[-1]["n_train"]
        delta = recs[-1]["delta"]
        indep = independent_epsilon(mgr.history(), delta)
        checks = {"epsilon_positive_finite": all(e > 0 and math.isfinite(e) for e in eps),
                  "non_decreasing_over_rounds": all(b >= a - 1e-12 for a, b in zip(eps, eps[1:])),
                  "delta_below_1_over_n": all(r["delta"] < max_allowed_delta(r["n_train"]) for r in recs),
                  "matches_independent_rdp": abs(indep - eps[-1]) <= 1e-6 * max(1.0, eps[-1]),
                  "within_budget": True if epsilon_budget is None else eps[-1] <= epsilon_budget}
        ok = all(checks.values())
        all_ok &= ok
        per_client[cid] = {"ok": ok, "checks": checks, "n_train": n, "delta": delta, "delta_adjusted": any(r["delta_adjusted"] for r in recs),
                           "final_epsilon": eps[-1], "independent_epsilon": indep, "epsilon_by_round": eps,
                           "noise_multiplier": recs[-1]["noise_multiplier"], "max_grad_norm": recs[-1]["max_grad_norm"],
                           "sample_rate": recs[-1]["sample_rate"], "total_steps": recs[-1]["total_steps"],
                           "epsilon_by_epoch": [e["epsilon"] for e in mgr.epoch_records]}
    finals = [c["final_epsilon"] for c in per_client.values() if "final_epsilon" in c]
    return _res(all_ok, f"{len(finals)} clients accounted; final epsilon in [{min(finals, default=float('nan')):.3f}, "
                        f"{max(finals, default=float('nan')):.3f}]" + (f"; budget {epsilon_budget}" if epsilon_budget else ""),
                per_client=per_client, max_epsilon=max(finals, default=None), epsilon_budget=epsilon_budget)


# --------------------------------------------------------------------------- #
# Orchestration + report
# --------------------------------------------------------------------------- #
def run_audit(result: Mapping[str, Any], *, model_shapes: Sequence[tuple], certs_dir: Optional[Path] = None,
              dp_params: Optional[Mapping[str, float]] = None) -> Dict[str, Any]:
    dp_params = dict(dp_params or {})
    checks = {
        "payload_leakage": check_payload_leakage(result, model_shapes),
        "tls": check_tls(certs_dir),
        "secure_aggregation": check_secure_aggregation(result),
        "dp_mechanics": check_dp_mechanics(**dp_params),
        "dp_accounting": check_dp_accounting(result),
    }
    h = result["history"]
    return {"generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "run": {"strategy": h["strategy"], "rounds": len(h["rounds"]), "config": h["config"],
                    "final_global_val_mse": h["rounds"][-1]["evaluate"].get("loss")},
            "checks": checks, "all_passed": all(c["passed"] for c in checks.values()),
            "caveats": ["Opacus noise uses torch's non-cryptographic PRNG (secure_mode needs torchcsprng).",
                        "Client-level DP is applied on each client's local DP-SGD steps (sample-level guarantee per client, "
                        "Poisson-sampled mini-batches); it is not a user-level guarantee over the whole federation.",
                        "TLS uses a private CA and authenticates the server only (no client certificates / mTLS).",
                        "SecAgg+ hides individual updates from an honest-but-curious server; num_examples and scalar metrics stay visible."]}


def _mark(ok: bool) -> str:
    return "PASS" if ok else "**FAIL**"


def render_report(doc: Mapping[str, Any]) -> str:
    c, run = doc["checks"], doc["run"]
    sa, dp = c["secure_aggregation"], c["dp_accounting"]
    rec = sa["audit_record"]
    md = ["# Phase 5 - Privacy & security evaluation", "",
          f"Generated {doc['generated_at']} | data: **{run.get('data_source', 'n/a')}** | strategy **{run['strategy']}**, {run['rounds']} rounds | "
          f"overall: **{'ALL CHECKS PASSED' if doc['all_passed'] else 'FAILURES PRESENT'}**", "",
          "| Check | Result | Evidence |", "|---|---|---|"]
    for k, v in c.items():
        md.append(f"| {k} | {_mark(v['passed'])} | {v['detail'].replace('|', '/')} |")
    md += ["", "## Transport security (TLS)", "", f"Certificate checks: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in c["tls"]["certificate"]["checks"].items()),
           "", f"Live gRPC handshake: {c['tls']['handshake']}", "",
           "## Secure aggregation", "", f"Protocol **{rec['protocol']}** via `{rec['mode']}` (active: **{rec['active']}**), Flower {rec['flwr_version']}.", "",
           "| Parameter | Value |", "|---|---|"]
    md += [f"| {k} | {v} |" for k, v in rec["parameters"].items()]
    md += ["", "Server observes: " + "; ".join(rec["server_observes"]) + ".", "",
           "Server does NOT observe: " + ("; ".join(rec["server_does_not_observe"]) or "n/a") + ".", "",
           "Masking evidence (server-visible masked upload vs the client's true update):", "",
           "| Round | Client node | corr(masked, true) | mean/modulus | std/modulus |", "|---:|---:|---:|---:|---:|"]
    md += [f"| {s['round']} | {s['node']} | {s['corr_with_true_update']:+.4f} | {s['mean_over_modulus']:.4f} | {s['std_over_modulus']:.4f} |"
           for s in sa["masking"]]
    md += ["", "(Uniform over the modulus => mean 0.5, std 0.2887; correlation ~ 0.)", "",
           "## Differential privacy (Opacus, RDP accountant)", "",
           "| Client | N_train | sigma | C | q | steps | delta | final epsilon | independent epsilon | delta adjusted |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for cid, v in dp["per_client"].items():
        if "final_epsilon" in v:
            md.append(f"| {cid} | {v['n_train']} | {v['noise_multiplier']} | {v['max_grad_norm']} | {v['sample_rate']:.4f} | {v['total_steps']} | "
                      f"{v['delta']:.2e} | {v['final_epsilon']:.3f} | {v['independent_epsilon']:.3f} | {v['delta_adjusted']} |")
    nr = max((len(v.get("epsilon_by_round", [])) for v in dp["per_client"].values()), default=0)
    md += ["", "Cumulative epsilon by round:", "", "| Round | " + " | ".join(dp["per_client"]) + " |", "|---:|" + "---:|" * len(dp["per_client"])]
    for r in range(nr):
        md.append(f"| {r + 1} | " + " | ".join(f"{v['epsilon_by_round'][r]:.3f}" if r < len(v.get("epsilon_by_round", [])) else "-"
                                              for v in dp["per_client"].values()) + " |")
    md += ["", "## Payload leakage audit", "", "| Payload | Arrays | Elements | Raw rows found | Verdict |", "|---|---:|---:|---:|---|"]
    md += [f"| {p['label']} | {p['arrays']} | {p['elements']} | {p['raw_row_matches']} | {_mark(p['passed'])} |" for p in c["payload_leakage"]["payloads"]]
    md += ["", "## Caveats", ""] + [f"- {x}" for x in doc["caveats"]] + [""]
    return "\n".join(md)


def write_outputs(doc: Mapping[str, Any], eval_dir: Optional[Path] = None) -> Dict[str, Path]:
    eval_dir = Path(eval_dir or config.EVALUATION_DIR)
    eval_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = eval_dir / "privacy_metrics.json", eval_dir / "privacy_evaluation_report.md"
    jp.write_text(json.dumps(doc, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    mp.write_text(render_report(doc))
    return {"metrics": jp, "report": mp}
