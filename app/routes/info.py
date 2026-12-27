from datetime import datetime, timezone

from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.db.session import get_db
from app.schemas.info import HealthResponse, InfoResponse
from app.service import CLASSES, ml_service

router = APIRouter(tags=["System"])


@router.get(
    "/info",
    response_model=InfoResponse,
    summary="Service and model information",
    description="Provides metadata about the service purpose, clinical scope, and underlying ML model.",
)
def get_info() -> InfoResponse:
    """Return service description and ML model details."""
    return InfoResponse(
        title=settings.PROJECT_NAME,
        description=settings.PROJECT_DESCRIPTION,
        version=settings.VERSION,
        model_name="ISIC 2024 (Classification) + ISIC 2018 (Segmentation & Boundary)",
        framework="ONNX Runtime 1.23+ (CPUExecutionProvider)",
        pipeline="Hybrid ISIC 2024 binary malignancy classification + ISIC 2018 U-Net lesion contouring",
        supported_classes=CLASSES,
        docs_url="/docs",
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Readiness health check",
    description="Validates database connectivity and ML inference engine readiness.",
    responses={
        200: {"description": "Service is healthy and ready to serve requests"},
        503: {"description": "Service dependencies are unavailable"},
    },
)
def get_health(db: Session = Depends(get_db)) -> HealthResponse | JSONResponse:
    """Perform health checks on database and ML inference service."""
    now = datetime.now(timezone.utc)
    db_status = "connected"
    is_healthy = True

    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "disconnected"
        is_healthy = False

    model_status = "ready" if ml_service is not None else "fallback"

    response_data = HealthResponse(
        status="ok" if is_healthy else "unhealthy",
        database=db_status,
        model_status=model_status,
        timestamp=now,
    )

    if not is_healthy:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=response_data.model_dump(mode="json"),
        )
    return response_data
