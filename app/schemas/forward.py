from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class LesionMetadata(BaseModel):
    """Clinical and raw tabular metadata matching ISIC 2024 feature definitions."""

    model_config = ConfigDict(extra="allow", from_attributes=True)

    # Core clinical features
    age_approx: int | None = Field(None, ge=0, le=120, description="Approximate patient age")
    sex: str | None = Field(None, description="Patient sex ('male' or 'female')")
    anatom_site_general: str | None = Field(None, description="General anatomical site")
    clin_size_long_diam_mm: float | None = Field(None, ge=0.0, le=100.0, description="Longest lesion diameter in mm")
    tbp_lv_location: str | None = Field(None, description="Detailed 3D body location")

    # Key raw TBP morphometry and color features (from 39 ISIC 2024 features)
    tbp_lv_minorAxisMM: float | None = Field(None, description="Minor axis in mm")
    tbp_lv_areaMM2: float | None = Field(None, description="Lesion area in mm²")
    tbp_lv_perimeterMM: float | None = Field(None, description="Lesion perimeter in mm")
    tbp_lv_H: float | None = Field(None, description="Hue angle of lesion")
    tbp_lv_B: float | None = Field(None, description="B* coordinate (blue-yellow)")
    tbp_lv_deltaB: float | None = Field(None, description="Delta B* contrast relative to skin")
    tbp_lv_nevi_confidence: float | None = Field(None, description="Scanner nevi confidence score")
    tbp_lv_norm_color: float | None = Field(None, description="Color variance within lesion")


class PredictionResponse(BaseModel):
    """Schema for POST /forward ML prediction output combining ISIC 2024 & ISIC 2018."""

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique ID of the prediction log record")
    input_filename: str = Field(..., description="Uploaded image filename")
    predicted_class: str = Field(..., description="Predicted diagnosis class ('benign' or 'malignant') from ISIC 2024")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated confidence score")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    status: str = Field("success", description="Prediction status")
    lesion_detected: bool = Field(..., description="Whether a lesion boundary was detected by ISIC 2018")
    lesion_area_percentage: float = Field(..., description="Percentage of image area covered by lesion contour")
    annotated_image_base64: str = Field(
        ..., description="Data URI of the original image with outlined lesion boundary from ISIC 2018"
    )
    metadata: LesionMetadata | None = Field(None, description="Submitted ISIC 2024 clinical metadata")
    created_at: datetime = Field(..., description="Inference timestamp")
