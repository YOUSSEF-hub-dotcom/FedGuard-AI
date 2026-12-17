"""Pydantic v2 request/response contracts for the FedGuard API."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import config


def _n_features() -> int:
    schema_path = config.PROCESSED_DIR / config.FEATURE_SCHEMA_NAME
    try:
        return int(json.loads(schema_path.read_text(encoding="utf-8"))["n_features"])
    except (OSError, ValueError, KeyError, TypeError):
        # The project contract fixes the current CICIDS2017 feature schema at 63.
        return 63


N_FEATURES = _n_features()
ClientId = str
Severity = Literal["NORMAL", "MEDIUM", "HIGH"]


class FlowBatchRequest(BaseModel):
    """Array-based inference request. Array flows are raw values and are client-scaled by the backend."""

    model_config = ConfigDict(extra="forbid")

    client_id: int | str = Field(description="1..5 or client_1..client_5")
    flows: list[list[float]] | None = Field(default=None, min_length=1, max_length=10_000)
    use_test_sample: bool = False
    sample_size: int = Field(default=64, ge=1, le=10_000)

    @field_validator("client_id")
    @classmethod
    def validate_client_id(cls, value: int | str) -> int | str:
        try:
            number = int(str(value).replace("client_", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError("client_id must be 1..5 or client_1..client_5") from exc
        if number not in range(1, config.NUM_CLIENTS + 1):
            raise ValueError(f"client_id must be between 1 and {config.NUM_CLIENTS}")
        return number

    @field_validator("flows")
    @classmethod
    def validate_flows(cls, flows: list[list[float]] | None) -> list[list[float]] | None:
        if flows is None:
            return flows
        for index, row in enumerate(flows):
            if len(row) != N_FEATURES:
                raise ValueError(f"flow {index} must contain exactly {N_FEATURES} features; got {len(row)}")
            if not all(math.isfinite(float(value)) for value in row):
                raise ValueError(f"flow {index} contains a non-finite feature")
        return flows

    @model_validator(mode="after")
    def validate_source(self) -> "FlowBatchRequest":
        if self.use_test_sample:
            if self.flows:
                raise ValueError("provide either flows or use_test_sample=true, not both")
        elif not self.flows:
            raise ValueError("flows are required unless use_test_sample=true")
        return self


class FlowScoreRequest(BaseModel):
    """Feature-name keyed request retained for the original docs/CONTRACTS.md `/score` API."""

    model_config = ConfigDict(extra="forbid")
    flows: list[dict[str, float]] = Field(min_length=1, max_length=10_000)
    client_id: str = Field(pattern=r"^client_[1-5]$")


class FlowPredictionItem(BaseModel):
    flow_index: int
    reconstruction_error: float
    cluster_label: int
    cluster_anomaly_score: float
    combined_score: float
    is_anomaly: bool
    severity: Severity


class FlowPredictionResponse(BaseModel):
    client_id: str
    model_version: str
    artifact_mode: Literal["trained", "global_fallback", "seeded_demo", "partial_fallback"]
    traffic_source: str = "request_flows"
    predictions: list[FlowPredictionItem]
    total_flows: int
    suspicious_flows: int
    high_severity_alerts: int
    severity_counts: dict[str, int]
    reconstruction_threshold: float
    reconstruction_error_mean: float
    reconstruction_error_p95: float
    latency_ms: float
    latency_ms_per_flow: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    loaded_clients: list[str] = Field(default_factory=list)
    artifact_modes: dict[str, str] = Field(default_factory=dict)


class ClientStatus(BaseModel):
    client_id: str
    attack_profile: str
    status: str
    participation_status: str = "not_recorded"
    last_seen_strategy: str | None = None
    artifact_mode: str
    training_rows: int | None = None
    validation_rows: int | None = None
    test_rows: int | None = None
    winning_clustering_algorithm: str | None = None
    local_detection_metrics: dict[str, Any] = Field(default_factory=dict)


class FederatedStatusResponse(BaseModel):
    available: bool
    strategies: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PrivacySummaryResponse(BaseModel):
    tls: dict[str, Any] = Field(default_factory=dict)
    secure_aggregation: dict[str, Any] = Field(default_factory=dict)
    differential_privacy: dict[str, Any] = Field(default_factory=dict)
    audit_available: bool = False


class BenchmarkComparisonResponse(BaseModel):
    available: bool
    data_source: str | None = None
    num_clients: int = 0
    comparisons: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)


class AlertRecord(BaseModel):
    timestamp: str
    client_id: str
    flow_index: int
    is_anomaly: bool
    severity: Severity
    reconstruction_error: float
    combined_score: float
    model_version: str


class AlertListResponse(BaseModel):
    count: int
    alerts: list[AlertRecord]
