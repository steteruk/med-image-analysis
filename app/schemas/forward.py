from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class PredictionResponse(BaseModel):
    """Schema for POST /forward ML prediction output."""

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique ID of the prediction log record")
    input_filename: str = Field(..., description="Uploaded image filename")
    predicted_class: str = Field(..., description="Predicted diagnosis class ('benign' or 'malignant')")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated confidence score")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    status: str = Field("success", description="Prediction status")
    created_at: datetime = Field(..., description="Inference timestamp")
