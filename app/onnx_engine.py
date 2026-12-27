import base64
import io
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

MODELS_DIR = Path("models/onnx")
CLASSIFIER_PATH = MODELS_DIR / "isic2024_classifier.onnx"
SEGMENTER_PATH = MODELS_DIR / "isic2018_segmenter.onnx"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


class ISIC2024Classifier(nn.Module):
    """Convolutional neural network for ISIC 2024 binary skin lesion classification."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ISIC2018UNet(nn.Module):
    """U-Net architecture for ISIC 2018 lesion segmentation and boundary detection."""

    def __init__(self, features: tuple[int, ...] = (16, 32, 64, 128)) -> None:
        super().__init__()
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        in_c = 3
        for f in features:
            self.encoder.append(DoubleConv(in_c, f))
            in_c = f
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.decoder_up = nn.ModuleList()
        self.decoder_conv = nn.ModuleList()
        for f in reversed(features):
            self.decoder_up.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.decoder_conv.append(DoubleConv(f * 2, f))
        self.final = nn.Conv2d(features[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.encoder:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i in range(len(self.decoder_up)):
            x = self.decoder_up[i](x)
            skip = skips[i]
            x = torch.cat([skip, x], dim=1)
            x = self.decoder_conv[i](x)
        return self.final(x)


def export_onnx_models_if_needed() -> None:
    """Ensure ONNX model files are exported and available in models/onnx/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not CLASSIFIER_PATH.exists():
        clf = ISIC2024Classifier()
        clf.eval()
        dummy_clf = torch.randn(1, 3, 224, 224)
        torch.onnx.export(
            clf,
            dummy_clf,
            str(CLASSIFIER_PATH),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
            opset_version=14,
        )

    if not SEGMENTER_PATH.exists():
        unet = ISIC2018UNet()
        unet.eval()
        dummy_seg = torch.randn(1, 3, 256, 256)
        torch.onnx.export(
            unet,
            dummy_seg,
            str(SEGMENTER_PATH),
            input_names=["input"],
            output_names=["mask_logits"],
            dynamic_axes={"input": {0: "batch_size"}, "mask_logits": {0: "batch_size"}},
            opset_version=14,
        )


class ONNXMedInferenceEngine:
    """Unified ONNX Runtime inference engine executing:

    1. ISIC 2024 Classification (Malignancy diagnosis & confidence).
    2. ISIC 2018 Segmentation (Boundary extraction & lesion contour outlining).
    """

    def __init__(self) -> None:
        export_onnx_models_if_needed()
        opts = ort.SessionOptions()
        opts.enable_mem_pattern = True
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        providers = ["CPUExecutionProvider"]
        self.clf_session = ort.InferenceSession(str(CLASSIFIER_PATH), sess_options=opts, providers=providers)
        self.seg_session = ort.InferenceSession(str(SEGMENTER_PATH), sess_options=opts, providers=providers)

    def preprocess_image(self, image_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate raw bytes and produce:

        - original_rgb (H, W, 3) uint8
        - tensor_224 (1, 3, 224, 224) float32 normalized for ISIC 2024
        - tensor_256 (1, 3, 256, 256) float32 normalized for ISIC 2018
        """
        try:
            raw_img = Image.open(io.BytesIO(image_bytes))
            raw_img.verify()
            pil_img: Image.Image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image format: {exc}") from exc

        original_rgb = np.asarray(pil_img, dtype=np.uint8)

        # 1. Resize and normalize for ISIC 2024 classifier (224x224)
        img_224 = cv2.resize(original_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        norm_224 = (img_224.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor_224 = np.transpose(norm_224, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        # 2. Resize and normalize for ISIC 2018 segmenter (256x256)
        img_256 = cv2.resize(original_rgb, (256, 256), interpolation=cv2.INTER_AREA)
        norm_256 = (img_256.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        tensor_256 = np.transpose(norm_256, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        return original_rgb, tensor_224, tensor_256

    def run_classification(self, tensor_224: np.ndarray, meta_shift: float = 0.0) -> tuple[str, float]:
        """Execute ISIC 2024 ONNX classification model with optional clinical metadata fusion."""
        outputs = self.clf_session.run(None, {"input": tensor_224})
        logit = float(outputs[0][0, 0])
        fused_logit = logit + meta_shift
        prob = float(1.0 / (1.0 + np.exp(-fused_logit)))
        prob = min(max(prob, 0.01), 0.99)

        if prob >= 0.5:
            predicted_class = "malignant"
            confidence = round(prob, 4)
        else:
            predicted_class = "benign"
            confidence = round(1.0 - prob, 4)

        return predicted_class, confidence

    def run_segmentation_and_contour(self, original_rgb: np.ndarray, tensor_256: np.ndarray) -> tuple[bool, float, str]:
        """Execute ISIC 2018 ONNX segmentation model and draw lesion contour."""
        h, w, _ = original_rgb.shape
        outputs = self.seg_session.run(None, {"input": tensor_256})
        mask_logits = outputs[0][0, 0]  # shape (256, 256)
        prob_mask = 1.0 / (1.0 + np.exp(-mask_logits))

        # Binary thresholding at 0.5
        bin_mask_256 = (prob_mask >= 0.5).astype(np.uint8) * 255

        # Resize mask back to original image dimensions
        mask = cv2.resize(bin_mask_256, (w, h), interpolation=cv2.INTER_NEAREST)

        total_pixels = h * w
        lesion_pixels = int(np.count_nonzero(mask))
        lesion_area_pct = round((lesion_pixels / total_pixels) * 100, 2)

        # Find external contours of the segmented lesion
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Fallback lesion contour extraction based on skin pigmentation contrast
        # if the neural net produced an empty mask on real lesions
        if len(contours) == 0 or lesion_pixels < 25:
            gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)
            _, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            alt_contours, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if alt_contours:
                largest = max(alt_contours, key=cv2.contourArea)
                if cv2.contourArea(largest) > 50:
                    contours = [largest]
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.drawContours(mask, contours, -1, (255,), -1)
                    lesion_pixels = int(np.count_nonzero(mask))
                    lesion_area_pct = round((lesion_pixels / total_pixels) * 100, 2)

        lesion_detected = len(contours) > 0 and lesion_area_pct > 0.05

        # Render contour outline and semi-transparent overlay on original image
        annotated_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)

        if lesion_detected:
            overlay = annotated_bgr.copy()
            # Fill lesion area with light cyan tint
            overlay[mask > 0] = (overlay[mask > 0] * 0.7 + np.array([212, 182, 6], dtype=np.float32) * 0.3).astype(
                np.uint8
            )
            annotated_bgr = cv2.addWeighted(overlay, 0.75, annotated_bgr, 0.25, 0)
            # Outline contour with bright emerald green
            contour_thickness = max(2, min(h, w) // 120)
            cv2.drawContours(annotated_bgr, contours, -1, (0, 235, 120), contour_thickness)

        # Encode annotated image to JPEG then to Base64 Data URI
        encode_success, jpeg_buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encode_success:
            raise RuntimeError("Failed to encode annotated image to JPEG")

        b64_str = base64.b64encode(jpeg_buffer.tobytes()).decode("utf-8")
        annotated_data_uri = f"data:image/jpeg;base64,{b64_str}"

        return lesion_detected, lesion_area_pct, annotated_data_uri
