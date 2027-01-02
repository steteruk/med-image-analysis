from pydantic import BaseModel, Field


class LatencyQuantiles(BaseModel):
    """Latency distribution percentiles in milliseconds."""

    p50_ms: float = Field(..., description="50th percentile (median) response time in ms")
    p95_ms: float = Field(..., description="95th percentile response time in ms")
    p99_ms: float = Field(..., description="99th percentile response time in ms")


class StatsResponse(BaseModel):
    """Schema for GET /stats service performance statistics."""

    total_requests: int = Field(..., ge=0, description="Total number of prediction requests processed")
    successful_predictions: int = Field(..., ge=0, description="Count of successful predictions")
    failed_requests: int = Field(..., ge=0, description="Count of failed requests")
    error_rate: float = Field(..., ge=0.0, le=1.0, description="Error rate fraction")
    latency_quantiles: LatencyQuantiles = Field(..., description="Response latency percentiles")
