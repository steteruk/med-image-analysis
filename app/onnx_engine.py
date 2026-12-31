import base64
import io
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from app.config import settings
from yp_med_image_analysis.common.cnn import MEAN as CLF_MEAN_TENSOR
from yp_med_image_analysis.common.cnn import STD as CLF_STD_TENSOR
from yp_med_image_analysis.export import (
    CLF_INPUT_SIZE,
    SEG_INPUT_SIZE,
    ensure_onnx_models_exported,
)
from yp_med_image_analysis.isic2018.dataset import MEAN as SEG_MEAN
from yp_med_image_analysis.isic2018.dataset import STD as SEG_STD
from yp_med_image_analysis.isic2018.train import THRESHOLD as SEG_THRESHOLD

# ImageNet normalization constants in 0..255 scale matching src/yp_med_image_analysis training pipelines
CLF_MEAN = CLF_MEAN_TENSOR.numpy().reshape(1, 1, 3).astype(np.float32)
CLF_STD = CLF_STD_TENSOR.numpy().reshape(1, 1, 3).astype(np.float32)
SEG_MEAN_HWC = SEG_MEAN.reshape(1, 1, 3).astype(np.float32)
SEG_STD_HWC = SEG_STD.reshape(1, 1, 3).astype(np.float32)


class ONNXMedInferenceEngine:
    """Unified ONNX Runtime inference engine executing the team's trained models:

    1. ISIC 2024 Classification: swin_t_224_lr05 (fold 0, exp2_seed7) via yp_med_image_analysis.common.cnn.
    2. ISIC 2018 Segmentation: unet_256_ep40 (exp1_seed42) via yp_med_image_analysis.isic2018.models.
    """

    def __init__(
        self,
        clf_onnx_path: Path | None = None,
        seg_onnx_path: Path | None = None,
        clf_ckpt_path: Path | None = None,
        seg_ckpt_path: Path | None = None,
    ) -> None:
        self.clf_onnx_path = clf_onnx_path or Path(settings.CLASSIFIER_ONNX_PATH)
        self.seg_onnx_path = seg_onnx_path or Path(settings.SEGMENTER_ONNX_PATH)
        self.clf_ckpt_path = clf_ckpt_path or Path(settings.CLASSIFIER_CHECKPOINT_PATH)
        self.seg_ckpt_path = seg_ckpt_path or Path(settings.SEGMENTER_CHECKPOINT_PATH)

        # Reproducibly export ONNX graphs from real trained .pt checkpoints if not already present.
        # Raises FileNotFoundError if checkpoints are missing (never falls back to random weights).
        ensure_onnx_models_exported(
            clf_ckpt=self.clf_ckpt_path,
            seg_ckpt=self.seg_ckpt_path,
            clf_onnx=self.clf_onnx_path,
            seg_onnx=self.seg_onnx_path,
            force=False,
            verify=False,
        )

        opts = ort.SessionOptions()
        opts.enable_mem_pattern = True
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers = ["CPUExecutionProvider"]
        self.clf_session = ort.InferenceSession(str(self.clf_onnx_path), sess_options=opts, providers=providers)
        self.seg_session = ort.InferenceSession(str(self.seg_onnx_path), sess_options=opts, providers=providers)

    def preprocess_image(self, image_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate raw bytes and produce training-consistent inputs:

        - original_rgb (H, W, 3) uint8
        - tensor_224 (1, 3, 224, 224) float32 normalized identically to isic2024.cnn / common.cnn.to_input
        - tensor_256 (1, 3, 256, 256) float32 normalized identically to isic2018.dataset.ISICSegmentationDataset
        """
        try:
            raw_img = Image.open(io.BytesIO(image_bytes))
            raw_img.verify()
            pil_img: Image.Image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image format: {exc}") from exc

        original_rgb = np.asarray(pil_img, dtype=np.uint8)

        # 1. Resize and normalize for ISIC 2024 Swin-T classifier (224x224, INTER_AREA)
        img_224 = cv2.resize(original_rgb, (CLF_INPUT_SIZE, CLF_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        norm_224 = (img_224.astype(np.float32) - CLF_MEAN) / CLF_STD
        tensor_224 = np.transpose(norm_224, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        # 2. Resize and normalize for ISIC 2018 U-Net segmenter (256x256, INTER_AREA)
        img_256 = cv2.resize(original_rgb, (SEG_INPUT_SIZE, SEG_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        norm_256 = (img_256.astype(np.float32) - SEG_MEAN_HWC) / SEG_STD_HWC
        tensor_256 = np.transpose(norm_256, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        return original_rgb, tensor_224, tensor_256

    def run_classification(self, tensor_224: np.ndarray) -> tuple[str, float]:
        """Execute trained ISIC 2024 Swin-T ONNX model and return predicted class and confidence."""
        outputs = self.clf_session.run(None, {"input": tensor_224})
        logit = float(outputs[0][0, 0])
        prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))

        if prob >= settings.CLASSIFICATION_THRESHOLD:
            return "malignant", round(prob, 4)
        return "benign", round(1.0 - prob, 4)

    def run_segmentation_and_contour(self, original_rgb: np.ndarray, tensor_256: np.ndarray) -> tuple[bool, float, str]:
        """Execute trained ISIC 2018 U-Net ONNX model and draw lesion contour from predicted mask."""
        h, w, _ = original_rgb.shape
        outputs = self.seg_session.run(None, {"input": tensor_256})
        mask_logits = outputs[0][0, 0]  # shape (256, 256)
        prob_mask = 1.0 / (1.0 + np.exp(-np.clip(mask_logits, -60.0, 60.0)))

        # Binary thresholding matching isic2018/train.py (THRESHOLD = 0.5)
        bin_mask_256 = (prob_mask > SEG_THRESHOLD).astype(np.uint8) * 255

        # Resize predicted mask back to original image dimensions
        mask = cv2.resize(bin_mask_256, (w, h), interpolation=cv2.INTER_NEAREST)

        total_pixels = h * w
        lesion_pixels = int(np.count_nonzero(mask))
        lesion_area_pct = round((lesion_pixels / total_pixels) * 100, 2)

        # Extract external contours directly from the U-Net segmentation mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lesion_detected = len(contours) > 0 and lesion_area_pct > 0.05

        # Render contour outline and semi-transparent overlay on original image
        annotated_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)

        if lesion_detected:
            overlay = annotated_bgr.copy()
            overlay[mask > 0] = (overlay[mask > 0] * 0.7 + np.array([212, 182, 6], dtype=np.float32) * 0.3).astype(
                np.uint8
            )
            annotated_bgr = cv2.addWeighted(overlay, 0.75, annotated_bgr, 0.25, 0)
            contour_thickness = max(2, min(h, w) // 120)
            cv2.drawContours(annotated_bgr, contours, -1, (0, 235, 120), contour_thickness)

        encode_success, jpeg_buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encode_success:
            raise RuntimeError("Failed to encode annotated image to JPEG")

        b64_str = base64.b64encode(jpeg_buffer.tobytes()).decode("utf-8")
        annotated_data_uri = f"data:image/jpeg;base64,{b64_str}"

        return lesion_detected, lesion_area_pct, annotated_data_uri
