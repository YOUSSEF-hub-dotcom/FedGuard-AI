"""Executive security dashboard for FedGuard AI.

The module is deliberately import-safe without Streamlit installed. Streamlit is imported
inside ``main`` so API and CI test environments can validate the dashboard helpers.
"""
from __future__ import annotations

import functools
import json
import os
from typing import Any

import pandas as pd

CLIENT_OPTIONS = {
    "Organization 1 (DoS)": "client_1",
    "Organization 2 (DDoS)": "client_2",
    "Organization 3 (PortScan)": "client_3",
    "Organization 4 (Brute Force)": "client_4",
    "Organization 5 (Web Attacks)": "client_5",
}
API_DEFAULT = os.getenv("FEDGUARD_API_URL", "http://127.0.0.1:8000")


@functools.lru_cache(maxsize=1)
def _local_service():
    from backend.services.inference_service import InferenceService
    return InferenceService()


def normalize_predictions(payload: dict[str, Any]) -> pd.DataFrame:
    """Normalize the prediction response to a display-friendly DataFrame."""
    rows = payload.get("predictions", [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["flow_index", "reconstruction_error", "cluster_anomaly_score",
                                     "combined_score", "severity", "is_anomaly"])
    return frame


def normalize_alerts(payload: dict[str, Any]) -> pd.DataFrame:
    """Normalize alert response and preserve stable columns for an empty ring buffer."""
    columns = ["timestamp", "client_id", "flow_index", "severity", "is_anomaly",
               "reconstruction_error", "combined_score", "model_version"]
    frame = pd.DataFrame(payload.get("alerts", []))
    return frame.reindex(columns=columns)


def convergence_frame(progress: dict[str, Any], metric: str) -> pd.DataFrame:
    """Build a long-form round trajectory table for loss or PR-AUC."""
    rows = []
    for strategy, data in progress.get("strategies", {}).items():
        if not data.get("available"):
            continue
        for round_row in data.get("rounds", []):
            evaluate = round_row.get("evaluate", {}) or {}
            metrics = evaluate.get("metrics", {}) or {}
            value = evaluate.get("loss") if metric == "loss" else metrics.get("val_pr_auc", metrics.get("pr_auc"))
            if value is None:
                continue
            try:
                rows.append({"round": int(round_row.get("round", len(rows) + 1)),
                             "strategy": strategy.upper(), "value": float(value)})
            except (TypeError, ValueError):
                continue
    return pd.DataFrame(rows, columns=["round", "strategy", "value"])


def comparison_frame(comparisons: dict[str, Any], section: str, rows_key: str = "rows") -> pd.DataFrame:
    """Flatten a comparison's keyed result rows without assuming all artifacts exist."""
    block = comparisons.get(section, {}) or {}
    rows = block.get(rows_key, {}) or {}
    output = []
    for label, metrics in rows.items():
        output.append({"comparison": label, **(metrics if isinstance(metrics, dict) else {"value": metrics})})
    return pd.DataFrame(output)


def _local_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    service = _local_service()
    params = params or {}
    if path == "/health":
        return service.health()
    if path == "/api/v1/clients/status":
        rows = service.get_client_statuses()
        return {"num_clients": len(rows), "clients": rows}
    if path == "/api/v1/federated/progress":
        return service.get_federated_progress()
    if path == "/api/v1/privacy/status":
        return service.get_privacy_summary()
    if path == "/api/v1/evaluation/summary":
        return service.get_evaluation_summary()
    if path == "/api/v1/alerts":
        rows = service.alerts.list(limit=params.get("limit", 100), client_id=params.get("client_id"),
                                   anomalies_only=params.get("anomalies_only", False))
        return {"count": len(rows), "alerts": rows}
    raise ValueError(f"unsupported local endpoint: {path}")


def _local_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    if path != "/api/v1/predict":
        raise ValueError(f"unsupported local endpoint: {path}")
    service = _local_service()
    if payload.get("use_test_sample"):
        cid, matrix, source = service.load_test_sample(payload["client_id"], payload.get("sample_size", 64))
        result = service.predict(cid, matrix, already_scaled=True)
        result["traffic_source"] = source
        return result
    result = service.predict(payload["client_id"], payload["flows"], already_scaled=False)
    result["traffic_source"] = "request_flows"
    return result


def api_get(base_url: str, path: str, *, local_fallback: bool = False,
            params: dict[str, Any] | None = None) -> dict[str, Any]:
    if local_fallback:
        return _local_get(path, params)
    import httpx
    response = httpx.get(base_url.rstrip("/") + path, params=params, timeout=20.0)
    response.raise_for_status()
    return response.json()


def api_post(base_url: str, path: str, payload: dict[str, Any], *, local_fallback: bool = False) -> dict[str, Any]:
    if local_fallback:
        return _local_post(path, payload)
    import httpx
    response = httpx.post(base_url.rstrip("/") + path, json=payload, timeout=60.0)
    response.raise_for_status()
    return response.json()


def _metric(row: dict[str, Any], key: str, default: str = "—") -> str:
    value = row.get(key)
    if value is None:
        return default
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def main() -> None:  # pragma: no cover - exercised through Streamlit runtime/manual demo
    try:
        import streamlit as st
        import plotly.express as px
        import plotly.graph_objects as go
    except ImportError as exc:
        raise RuntimeError("Install the dashboard dependencies with `pip install -r requirements.txt`.") from exc

    st.set_page_config(page_title="FedGuard AI | Security Operations", page_icon="🛡️",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown("""
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {background: rgba(120,130,150,.08); padding: 12px 14px; border-radius: 12px;}
    .fg-subtitle {color: #7c8798; font-size: .92rem; margin-top: -12px;}
    </style>
    """, unsafe_allow_html=True)
    st.title("🛡️ FedGuard AI — Federated Security Operations")
    st.markdown('<div class="fg-subtitle">Privacy-preserving network intrusion detection across five heterogeneous organizations</div>',
                unsafe_allow_html=True)

    with st.sidebar:
        st.header("Connection")
        local_fallback = st.toggle("Use direct local service fallback", value=False,
                                   help="Use the backend inference/read services in-process when the API server is not running.")
        api_url = st.text_input("FastAPI base URL", value=API_DEFAULT, disabled=local_fallback)
        st.caption("Production/dashboard mode calls FastAPI. Local fallback is intended for standalone demos.")

    tabs = st.tabs(["Live Detection", "Federated Learning", "Privacy & Security", "Scientific Benchmarks"])

    # Tab 1 — live detection
    with tabs[0]:
        col_a, col_b = st.columns([2, 1])
        with col_a:
            client_label = st.selectbox("Organization", list(CLIENT_OPTIONS))
            client_id = CLIENT_OPTIONS[client_label]
        with col_b:
            batch_size = st.slider("Traffic batch size", min_value=16, max_value=512, value=128, step=16)
        if st.button("Analyze Live Traffic Batch", type="primary", use_container_width=True):
            try:
                result = api_post(api_url, "/api/v1/predict", {
                    "client_id": int(client_id.split("_")[-1]), "use_test_sample": True,
                    "sample_size": batch_size,
                }, local_fallback=local_fallback)
                st.session_state["fedguard_last_prediction"] = result
                st.session_state["fedguard_last_client"] = client_id
            except Exception as exc:
                st.error(f"Inference request failed: {exc}")

        result = st.session_state.get("fedguard_last_prediction")
        if result:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Analyzed Flows", f"{result.get('total_flows', 0):,}")
            k2.metric("Suspicious Flows", f"{result.get('suspicious_flows', 0):,}")
            k3.metric("High-Severity Alerts", f"{result.get('high_severity_alerts', 0):,}")
            k4.metric("Inference Latency", f"{result.get('latency_ms', 0):.2f} ms")
            st.caption(f"Model: {result.get('model_version')} · Artifact mode: {result.get('artifact_mode')} · Source: {result.get('traffic_source', 'unknown')}")
            frame = normalize_predictions(result)
            chart1, chart2 = st.columns(2)
            with chart1:
                fig = px.histogram(frame, x="reconstruction_error", nbins=35,
                                   title="Reconstruction Error vs. Calibration Threshold")
                threshold = result.get("reconstruction_threshold")
                if threshold is not None:
                    fig.add_vline(x=float(threshold), line_dash="dash", annotation_text="τ_rec")
                fig.update_layout(xaxis_title="Reconstruction MSE", yaxis_title="Flows")
                st.plotly_chart(fig, use_container_width=True)
            with chart2:
                sev = result.get("severity_counts", {})
                sev_frame = pd.DataFrame([{"Severity": key, "Flows": int(sev.get(key, 0))}
                                          for key in ("NORMAL", "MEDIUM", "HIGH")])
                fig = px.pie(sev_frame, names="Severity", values="Flows", hole=0.58,
                             title="Severity Breakdown")
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Security Alerts")
            try:
                alerts_payload = api_get(api_url, "/api/v1/alerts", local_fallback=local_fallback,
                                         params={"limit": 250, "client_id": client_id})
                alert_frame = normalize_alerts(alerts_payload)
                severities = st.multiselect("Filter severity", ["NORMAL", "MEDIUM", "HIGH"],
                                            default=["MEDIUM", "HIGH"])
                if not alert_frame.empty:
                    alert_frame = alert_frame[alert_frame["severity"].isin(severities)]
                st.dataframe(alert_frame, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.info(f"Alert history is currently unavailable: {exc}")
        else:
            st.info("Choose an organization and analyze a batch to populate live detection metrics.")

    # Tab 2 — FL status and convergence
    with tabs[1]:
        try:
            status = api_get(api_url, "/api/v1/clients/status", local_fallback=local_fallback)
            clients = status.get("clients", [])
            st.subheader("Organization Health")
            columns = st.columns(5)
            for index, client in enumerate(clients[:5]):
                with columns[index]:
                    st.metric(client.get("client_id", f"client_{index + 1}"), client.get("status", "unknown"))
                    st.caption(f"{client.get('attack_profile', '—')} · train rows: {client.get('training_rows') or '—'}")
                    st.caption(f"FL participation: {client.get('participation_status', 'not_recorded')}")
                    st.caption(f"Detector: {client.get('winning_clustering_algorithm') or 'not available'}")
        except Exception as exc:
            st.warning(f"Client status unavailable: {exc}")
        try:
            progress = api_get(api_url, "/api/v1/federated/progress", local_fallback=local_fallback)
            left, right = st.columns(2)
            with left:
                loss_frame = convergence_frame(progress, "loss")
                if not loss_frame.empty:
                    st.plotly_chart(px.line(loss_frame, x="round", y="value", color="strategy",
                                            markers=True, title="Global Validation Loss by Round"), use_container_width=True)
                else:
                    st.info("No FedAvg/FedProx convergence histories are available yet.")
            with right:
                auc_frame = convergence_frame(progress, "pr_auc")
                if not auc_frame.empty:
                    st.plotly_chart(px.line(auc_frame, x="round", y="value", color="strategy",
                                            markers=True, title="Validation PR-AUC by Round"), use_container_width=True)
                else:
                    st.info("Validation PR-AUC histories are not present in the saved FL artifacts.")
            st.subheader("Communication Cost")
            comm_rows = []
            for name, row in progress.get("strategies", {}).items():
                if not row.get("available"):
                    continue
                comm = row.get("communication_bytes", {})
                comm_rows.append({"Strategy": name.upper(), "Upload MB": comm.get("up_fit", 0) / 1e6,
                                  "Download MB": (comm.get("down_fit", 0) + comm.get("down_eval", 0)) / 1e6,
                                  "Total MB": comm.get("total", 0) / 1e6})
            if not comm_rows:
                eval_summary = api_get(api_url, "/api/v1/evaluation/summary", local_fallback=local_fallback)
                comm = eval_summary.get("summary", {}).get("system", {}).get("communication", {})
                if comm:
                    comm_rows.append({"Strategy": "PHASE 6 AGGREGATE",
                                      "Upload MB": comm.get("upload_mb", comm.get("upload_bytes", 0) / 1e6),
                                      "Download MB": comm.get("download_mb", comm.get("download_bytes", 0) / 1e6),
                                      "Total MB": comm.get("total_mb", comm.get("total_bytes", 0) / 1e6)})
            if comm_rows:
                st.dataframe(pd.DataFrame(comm_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Communication-cost artifacts are not available yet.")
        except Exception as exc:
            st.warning(f"Federated progress unavailable: {exc}")

    # Tab 3 — privacy posture
    with tabs[2]:
        try:
            privacy = api_get(api_url, "/api/v1/privacy/status", local_fallback=local_fallback)
            tls, secagg, dp = privacy.get("tls", {}), privacy.get("secure_aggregation", {}), privacy.get("differential_privacy", {})
            a, b, c = st.columns(3)
            tls_audit_passed = bool((tls.get("audit") or {}).get("passed"))
            tls_label = ("FILES PRESENT" if tls.get("configured") else
                         "AUDIT PASSED · FILES ABSENT" if tls_audit_passed else "NOT CONFIGURED")
            a.metric("TLS Transport Encryption", tls_label)
            b.metric("Secure Aggregation (SecAgg+)", "AUDIT: ACTIVE" if secagg.get("enabled") else "NOT AUDITED ACTIVE")
            b.caption("SecAgg+ hides individual model updates from the aggregation server in a run where the protocol was active.")
            dp_cfg = dp.get("config", {}) or {}
            accounting = dp.get("accounting", {}) or {}
            c.metric("Opacus Differential Privacy", "AUDIT: ENABLED" if dp.get("enabled") else "NOT AUDITED ENABLED")
            st.write({"ε (max)": accounting.get("max_epsilon"), "δ (max)": accounting.get("max_delta"),
                      "Clipping norm C": dp_cfg.get("max_grad_norm"), "Noise multiplier σ": dp_cfg.get("noise_multiplier")})
            st.subheader("Privacy–Utility Trade-off")
            summary = api_get(api_url, "/api/v1/evaluation/summary", local_fallback=local_fallback)
            rows = summary.get("comparisons", {}).get("privacy_utility", {}).get("rows", {})
            tradeoff = []
            labels = {"no_dp": "No DP", "dp_sigma_0_8": "Moderate DP (σ=.8)", "dp_sigma_1_5": "Strict DP (σ=1.5)"}
            for key, label in labels.items():
                row = rows.get(key, {})
                if row:
                    tradeoff.append({"Setting": label, "Epsilon": row.get("epsilon"),
                                     "F1": row.get("f1"), "FPR": row.get("fpr"), "Status": row.get("status")})
            if tradeoff:
                frame = pd.DataFrame(tradeoff)
                st.plotly_chart(px.scatter(frame, x="Epsilon", y="F1", color="Setting", size_max=16,
                                           hover_data=["FPR", "Status"], title="Privacy Budget vs Detection Utility"),
                                use_container_width=True)
                st.dataframe(frame, use_container_width=True, hide_index=True)
            else:
                st.info("Privacy–utility comparison rows are not available in the saved evaluation artifact.")
        except Exception as exc:
            st.warning(f"Privacy posture unavailable: {exc}")

    # Tab 4 — benchmark results
    with tabs[3]:
        try:
            summary = api_get(api_url, "/api/v1/evaluation/summary", local_fallback=local_fallback)
            comparisons = summary.get("comparisons", {})
            st.subheader("Clustering Detector Comparison")
            clustering = comparisons.get("clustering", {})
            detector_rows = clustering.get("detectors", {})
            detector_frame = pd.DataFrame([{"Detector": name.upper(), **row}
                                           for name, row in detector_rows.items()])
            if not detector_frame.empty:
                st.dataframe(detector_frame, use_container_width=True, hide_index=True)
                metrics = [m for m in ("f1", "pr_auc", "fpr") if m in detector_frame.columns]
                if metrics:
                    long = detector_frame.melt(id_vars="Detector", value_vars=metrics,
                                               var_name="Metric", value_name="Score")
                    st.plotly_chart(px.bar(long, x="Detector", y="Score", color="Metric", barmode="group",
                                            title="K-Means vs DBSCAN vs HDBSCAN"), use_container_width=True)
            else:
                st.info("Clustering benchmark results are not available yet.")

            st.subheader("Training Paradigm Comparison")
            paradigm = comparison_frame(comparisons, "training_paradigm")
            if not paradigm.empty:
                st.dataframe(paradigm, use_container_width=True, hide_index=True)
                paradigm_metrics = [metric for metric in ("f1", "pr_auc", "fpr") if metric in paradigm.columns]
                if paradigm_metrics:
                    paradigm_long = paradigm.melt(id_vars="comparison", value_vars=paradigm_metrics,
                                                  var_name="Metric", value_name="Score")
                    st.plotly_chart(px.bar(paradigm_long, x="comparison", y="Score", color="Metric",
                                            barmode="group", title="Local vs Centralized vs Federated"),
                                    use_container_width=True)
            else:
                st.info("Local/Centralized/Federated comparison is unavailable.")

            st.subheader("Per-Attack-Family Recall and F1")
            family = summary.get("summary", {}).get("per_attack_family", {})
            family_frame = pd.DataFrame([{"Attack Family": name, **metrics}
                                         for name, metrics in family.items()])
            if not family_frame.empty:
                st.dataframe(family_frame, use_container_width=True, hide_index=True)
                metrics = [m for m in ("recall", "f1") if m in family_frame.columns]
                if metrics:
                    long = family_frame.melt(id_vars="Attack Family", value_vars=metrics,
                                             var_name="Metric", value_name="Score")
                    st.plotly_chart(px.bar(long, x="Attack Family", y="Score", color="Metric", barmode="group",
                                            title="Recall / F1 by Attack Family"), use_container_width=True)
            else:
                st.info("Per-attack-family metrics are not available yet.")
            st.caption(f"Data source: {summary.get('data_source') or 'not recorded'}")
        except Exception as exc:
            st.warning(f"Benchmark report unavailable: {exc}")


if __name__ == "__main__":  # pragma: no cover
    main()
