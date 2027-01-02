from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PredictionLogItem(BaseModel):
    """Schema for individual item in prediction history."""

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Log ID")
    user_id: int | None = Field(None, description="User ID who executed inference (if authenticated)")
    input_filename: str = Field(..., description="Uploaded image filename")
    predicted_class: str = Field(..., description="Predicted class ('benign' or 'malignant')")
    confidence: float = Field(..., description="Confidence score")
    latency_ms: float = Field(..., description="Latency in milliseconds")
    status: str = Field(..., description="Prediction status")
    lesion_detected: bool = Field(False, description="Whether lesion boundary was detected")
    lesion_area_percentage: float = Field(0.0, description="Percentage of lesion area")
    created_at: datetime = Field(..., description="Record creation timestamp")


class HistoryResponse(BaseModel):
    """Schema for GET /history paginated response."""

    total: int = Field(..., ge=0, description="Total number of prediction logs")
    items: list[PredictionLogItem] = Field(..., description="List of prediction log entries")


class HistoryDeleteResponse(BaseModel):
    """Schema for DELETE /history response."""

    message: str = Field(..., description="Status message")
    deleted_count: int = Field(..., ge=0, description="Number of deleted records")
