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


class HybridMLService:
    """Hybrid Service uniting trained ISIC 2024 (Swin-T Classification) and ISIC 2018 (U-Net Segmentation)."""

    def __init__(self) -> None:
        self.engine = ONNXMedInferenceEngine()
        self.model_name = settings.MODEL_NAME

    def preprocess_image(self, image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
        """Backward-compatible helper validating image and returning normalized 224 array and PIL image."""
        orig_rgb, t224, _ = self.engine.preprocess_image(image_bytes)
        pil_img = Image.fromarray(orig_rgb)
        norm_224 = np.transpose(t224[0], (1, 2, 0))
        return norm_224, pil_img

    def predict_full(self, image_bytes: bytes) -> tuple[str, float, float, bool, float, str]:
        """Execute unified multi-task ONNX pipeline using trained project models:

        - ISIC 2024 (swin_t_224_lr05_fold0): Classifies lesion as benign or malignant directly from the image.
        - ISIC 2018 (unet_256_ep40): Segments lesion area and outlines contour on the image.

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

        # 1. ISIC 2024 Image Classification (Swin-T, no heuristic overrides)
        predicted_class, confidence = self.engine.run_classification(t224)

        # 2. ISIC 2018 Segmentation & Boundary Contour Outlining (U-Net)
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
