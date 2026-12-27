from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class InfoResponse(BaseModel):
    """Schema for GET /info endpoint describing service purpose and ML models."""

    model_config = ConfigDict(from_attributes=True)

    title: str = Field(..., description="Service title")
    description: str = Field(..., description="Service purpose and clinical scope")
    version: str = Field(..., description="API version")
    model_name: str = Field(..., description="ML model architecture name")
    framework: str = Field(..., description="Inference runtime engine")
    pipeline: str = Field(..., description="Details on combined ISIC 2024 & ISIC 2018 pipeline")
    supported_classes: list[str] = Field(..., description="List of predicted classes")
    docs_url: str = Field(..., description="URL path to OpenAPI documentation")


class HealthResponse(BaseModel):
    """Schema for GET /health readiness check."""

    model_config = ConfigDict(from_attributes=True)

    status: str = Field(..., description="Service operational status ('ok' or 'unhealthy')")
    database: str = Field(..., description="Database connectivity status ('connected' or 'disconnected')")
    model_status: str = Field(..., description="ML inference engine status ('ready' or 'fallback')")
    timestamp: datetime = Field(..., description="Current server UTC timestamp")
