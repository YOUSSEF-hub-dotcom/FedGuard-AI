"""FedGuard AI FastAPI application factory and ASGI entry point.

Run with ``uvicorn backend.main:app --reload`` from the repository root.

Environment (all optional; used by the Docker image): ``FEDGUARD_CLIENTS_DIR``, ``FEDGUARD_ARTIFACTS_DIR``,
``FEDGUARD_FED_ARTIFACTS_DIR``, ``FEDGUARD_EVALUATION_DIR``, ``FEDGUARD_SCHEMA_PATH``, ``FEDGUARD_DEVICE``,
``FEDGUARD_ALERT_LOG`` and ``FEDGUARD_MONITORING=0`` to disable the Prometheus ``/metrics`` endpoint.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from backend.routes.api import router
from backend.services.inference_service import InferenceService

logger = logging.getLogger("fedguard.api")


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    return Path(value) if value else None


def _build_monitor(service: InferenceService):
    if os.getenv("FEDGUARD_MONITORING", "1").lower() in {"0", "false", "no"}:
        return None
    try:
        from monitoring.runtime import RuntimeMonitor
        return RuntimeMonitor(service.features, service.artifacts_dir)
    except ImportError as exc:            # prometheus_client not installed: serve without metrics
        logger.warning("monitoring disabled (%s)", exc)
        return None


def create_app(inference_service: InferenceService | None = None) -> FastAPI:
    app = FastAPI(
        title="FedGuard AI API",
        description="Client-isolated federated network intrusion detection inference and monitoring API.",
        version="1.0.0",
    )
    service = inference_service or InferenceService(
        clients_dir=_env_path("FEDGUARD_CLIENTS_DIR"), artifacts_dir=_env_path("FEDGUARD_ARTIFACTS_DIR"),
        fed_artifacts_dir=_env_path("FEDGUARD_FED_ARTIFACTS_DIR"), evaluation_dir=_env_path("FEDGUARD_EVALUATION_DIR"),
        schema_path=_env_path("FEDGUARD_SCHEMA_PATH"))
    monitor = _build_monitor(service)
    service.monitor = monitor
    app.state.inference_service = service
    app.state.monitor = monitor
    app.include_router(router)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        if monitor is None:
            raise HTTPException(status_code=404, detail="monitoring disabled")
        return Response(monitor.render(), media_type=monitor.content_type)

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
