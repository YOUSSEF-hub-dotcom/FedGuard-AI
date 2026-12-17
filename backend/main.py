"""FedGuard AI FastAPI application factory and ASGI entry point.

Run with ``uvicorn backend.main:app --reload`` from the repository root.
"""
from __future__ import annotations

from fastapi import FastAPI

from backend.routes.api import router
from backend.services.inference_service import InferenceService


def create_app(inference_service: InferenceService | None = None) -> FastAPI:
    app = FastAPI(
        title="FedGuard AI API",
        description="Client-isolated federated network intrusion detection inference and monitoring API.",
        version="1.0.0",
    )
    app.state.inference_service = inference_service or InferenceService()
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
