import time
from typing import Any

import numpy as np
from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import PredictionLog
from app.onnx_engine import ONNXMedInferenceEngine

# Classification classes (ISIC 2024 / ISIC 2018)
CLASSES = ["benign", "malignant"]


def compute_metadata_risk_shift(
    age: int | None = None,
    sex: str | None = None,
    site: str | None = None,
    diam_mm: float | None = None,
    raw_metadata: dict[str, Any] | None = None,
) -> float:
    """Calculate Bayesian log-odds shift from ISIC 2024 tabular metadata (clinical and raw TBP features)."""
    raw = raw_metadata or {}
    shift = 0.0

    # Diameter
    d = diam_mm if diam_mm is not None else raw.get("clin_size_long_diam_mm")
    if d is not None:
        if d > 6.0:  # ABCDE Criteria: Diameter > 6 mm carries higher malignancy odds
            shift += min((d - 6.0) * 0.15, 0.8)
        elif d < 4.0:
            shift -= 0.25

    # Age
    a = age if age is not None else raw.get("age_approx")
    if a is not None:
        if a >= 60:
            shift += min((a - 50) * 0.015, 0.4)
        elif a < 35:
            shift -= 0.2

    # Site
    s_val = site if site is not None else raw.get("anatom_site_general")
    if s_val is not None:
        s = str(s_val).lower()
        if "posterior torso" in s or "back" in s or "head" in s:
            shift += 0.2
        elif "palms" in s or "lower extremity" in s or "extremity" in s:
            shift -= 0.1

    # Sex
    sx = sex if sex is not None else raw.get("sex")
    if sx is not None and str(sx).lower() == "male" and (a or 0) >= 60:
        shift += 0.15

    # Signal from key raw ISIC 2024 scanner features (if present)
    nevi_conf = raw.get("tbp_lv_nevi_confidence")
    if nevi_conf is not None:
        if nevi_conf < 1.0:
            shift += 0.25
        elif nevi_conf > 10.0:
            shift -= 0.2

    hue = raw.get("tbp_lv_H")
    if hue is not None:
        if hue < 50.0:
            shift += 0.2
        elif hue > 58.0:
            shift -= 0.15

    delta_b = raw.get("tbp_lv_deltaB")
    if delta_b is not None:
        if delta_b < 0.0:
            shift += 0.2
        elif delta_b > 2.0:
            shift -= 0.15

    return shift


class HybridMLService:
    """Hybrid Service uniting ISIC 2024 (Classification) and ISIC 2018 (Segmentation & Contour)."""

    def __init__(self) -> None:
        self.engine = ONNXMedInferenceEngine()
        self.model_name = settings.MODEL_NAME

    def preprocess_image(self, image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
        """Backward-compatible helper validating image and returning normalized 224 array and PIL image."""
        orig_rgb, t224, _ = self.engine.preprocess_image(image_bytes)
        pil_img = Image.fromarray(orig_rgb)
        norm_224 = np.transpose(t224[0], (1, 2, 0))
        return norm_224, pil_img

    def predict_full(
        self,
        image_bytes: bytes,
        age_approx: int | None = None,
        sex: str | None = None,
        anatom_site_general: str | None = None,
        clin_size_long_diam_mm: float | None = None,
        raw_metadata: dict[str, Any] | None = None,
    ) -> tuple[str, float, float, bool, float, str]:
        """Execute unified multi-task ONNX pipeline with optional tabular metadata fusion:

        - ISIC 2024: Classifies lesion as benign or malignant with multimodal confidence score.
        - ISIC 2018: Segments lesion area and outlines contour on the image.

        Returns:
            predicted_class (str): 'benign' or 'malignant'
            confidence (float): probability score in [0.0, 1.0]
            latency_ms (float): overall inference duration in ms
            lesion_detected (bool): whether a lesion boundary was detected
            lesion_area_pct (float): percentage of image area covered by lesion
            annotated_image_base64 (str): JPEG data URI with drawn lesion contour
        """
        start = time.perf_counter()
        orig_rgb, t224, t256 = self.engine.preprocess_image(image_bytes)

        # Calculate clinical tabular risk adjustment
        meta_shift = compute_metadata_risk_shift(
            age=age_approx,
            sex=sex,
            site=anatom_site_general,
            diam_mm=clin_size_long_diam_mm,
            raw_metadata=raw_metadata,
        )

        # 1. ISIC 2024 Multimodal Classification (Visual + Tabular Metadata Fusion)
        predicted_class, confidence = self.engine.run_classification(t224, meta_shift=meta_shift)

        # 2. ISIC 2018 Segmentation & Boundary Contour Outlining
        lesion_detected, lesion_area_pct, annotated_b64 = self.engine.run_segmentation_and_contour(orig_rgb, t256)

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return (
            predicted_class,
            confidence,
            elapsed_ms,
            lesion_detected,
            lesion_area_pct,
            annotated_b64,
        )

    def predict(self, image_bytes: bytes) -> tuple[str, float, float]:
        """Convenience method returning core classification metrics and latency."""
        cls, conf, latency, _, _, _ = self.predict_full(image_bytes)
        return cls, conf, latency


ml_service = HybridMLService()


def calculate_quantiles(latencies: list[float]) -> tuple[float, float, float]:
    """Calculate p50, p95, p99 quantiles of response times in milliseconds."""
    if not latencies:
        return 0.0, 0.0, 0.0

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))
    return round(p50, 2), round(p95, 2), round(p99, 2)


def get_call_statistics(db: Session) -> dict[str, Any]:
    """Compute aggregate call statistics and latency quantiles from prediction_logs."""
    total_requests = db.scalar(select(func.count(PredictionLog.id))) or 0
    successful = db.scalar(select(func.count(PredictionLog.id)).where(PredictionLog.status == "success")) or 0
    failed = total_requests - successful
    error_rate = round(failed / total_requests, 4) if total_requests > 0 else 0.0

    latencies_stmt = select(PredictionLog.latency_ms).order_by(PredictionLog.created_at.desc())
    latencies = [float(row) for row in db.scalars(latencies_stmt).all()]

    p50, p95, p99 = calculate_quantiles(latencies)

    return {
        "total_requests": total_requests,
        "successful_predictions": successful,
        "failed_requests": failed,
        "error_rate": error_rate,
        "latency_quantiles": {
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
        },
    }
