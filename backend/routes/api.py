"""Versioned API routes for predictions, federated progress, privacy and reports."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from backend.schemas import (
    AlertListResponse,
    BenchmarkComparisonResponse,
    FederatedStatusResponse,
    FlowBatchRequest,
    FlowPredictionResponse,
    FlowScoreRequest,
    HealthResponse,
    PrivacySummaryResponse,
)

router = APIRouter()


def _service(request: Request):
    return request.app.state.inference_service


def _count_error(request: Request, kind: str) -> None:
    monitor = getattr(request.app.state, "monitor", None)
    if monitor is not None:
        monitor.record_error(kind)


@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    return await run_in_threadpool(_service(request).health)


@router.post("/api/v1/predict", response_model=FlowPredictionResponse)
async def predict(payload: FlowBatchRequest, request: Request):
    service = _service(request)
    try:
        if payload.use_test_sample:
            client_id, matrix, _source = await run_in_threadpool(
                service.load_test_sample, payload.client_id, payload.sample_size)
            result = await run_in_threadpool(service.predict, client_id, matrix, already_scaled=True)
            result["traffic_source"] = _source
        else:
            result = await run_in_threadpool(service.predict, payload.client_id, payload.flows,
                                             already_scaled=False)
            result["traffic_source"] = "request_flows"
        return result
    except (ValueError, FileNotFoundError) as exc:
        _count_error(request, "client")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # fail closed; never return partial inference payloads
        _count_error(request, "server")
        raise HTTPException(status_code=500, detail=f"inference failed: {type(exc).__name__}") from exc


@router.post("/score")
async def score(payload: FlowScoreRequest, request: Request):
    """Original feature-name keyed contract documented in docs/CONTRACTS.md section 5."""
    try:
        return await run_in_threadpool(_service(request).score_named_flows,
                                       payload.client_id, payload.flows)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/v1/clients/status")
async def clients_status(request: Request) -> dict[str, Any]:
    rows = await run_in_threadpool(_service(request).get_client_statuses)
    return {"num_clients": len(rows), "clients": rows}


@router.get("/api/v1/federated/progress", response_model=FederatedStatusResponse)
async def federated_progress(request: Request):
    return await run_in_threadpool(_service(request).get_federated_progress)


@router.get("/api/v1/privacy/status", response_model=PrivacySummaryResponse)
async def privacy_status(request: Request):
    return await run_in_threadpool(_service(request).get_privacy_summary)


@router.get("/api/v1/evaluation/summary", response_model=BenchmarkComparisonResponse)
async def evaluation_summary(request: Request):
    return await run_in_threadpool(_service(request).get_evaluation_summary)


@router.get("/api/v1/alerts", response_model=AlertListResponse)
async def alerts(request: Request, limit: int = Query(default=100, ge=1, le=1_000),
                 client_id: str | None = Query(default=None, pattern=r"^client_[1-5]$"),
                 anomalies_only: bool = False):
    rows = await run_in_threadpool(_service(request).alerts.list, limit=limit,
                                   client_id=client_id, anomalies_only=anomalies_only)
    return {"count": len(rows), "alerts": rows}
