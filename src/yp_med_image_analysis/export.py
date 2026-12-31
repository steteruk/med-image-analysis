"""Reproducible ONNX export for the trained project models (ISIC 2024 Swin-T & ISIC 2018 U-Net)."""

import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from yp_med_image_analysis.common.cnn import build_model as build_isic2024_model
from yp_med_image_analysis.common.paths import MODELS_ROOT
from yp_med_image_analysis.isic2018.models import build_model as build_isic2018_model


def _default_models_root() -> Path:
    """Resolve models/ directory from CWD (works in non-editable Docker installs) or package repo root."""
    cwd_models = Path("models")
    return cwd_models if cwd_models.exists() else MODELS_ROOT


_MODELS_BASE = _default_models_root()
DEFAULT_CLF_CKPT = _MODELS_BASE / "isic2024" / "baseline" / "image_swin_t_224_lr05_fold0_fp16.pt"
DEFAULT_SEG_CKPT = _MODELS_BASE / "isic2018" / "baseline" / "segmenter_unet_256_ep40_fp16.pt"

ONNX_DIR = _MODELS_BASE / "onnx"
DEFAULT_CLF_ONNX = ONNX_DIR / "isic2024_swin_t_224_lr05.onnx"
DEFAULT_SEG_ONNX = ONNX_DIR / "isic2018_unet_256_ep40.onnx"

CLF_ARCH = "swin_t"
CLF_INPUT_SIZE = 224
SEG_ARCH = "unet"
SEG_INPUT_SIZE = 256
ONNX_OPSET = 14


def _load_fp32_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    """Load a PyTorch checkpoint state_dict and upcast fp16 tensors to fp32."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found: {ckpt_path}. "
            "Export requires real trained weights and never falls back to random initialization."
        )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected state_dict mapping in {ckpt_path}, got {type(raw).__name__}")
    return {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in raw.items()}


def load_isic2024_classifier(ckpt_path: Path = DEFAULT_CLF_CKPT) -> torch.nn.Module:
    """Instantiate ISIC 2024 Swin-T classifier and strictly load trained fold weights."""
    model, _ = build_isic2024_model(CLF_ARCH, CLF_INPUT_SIZE, pretrained=False)
    model.load_state_dict(_load_fp32_state_dict(ckpt_path), strict=True)
    model.eval()
    return model


def load_isic2018_segmenter(ckpt_path: Path = DEFAULT_SEG_CKPT) -> torch.nn.Module:
    """Instantiate ISIC 2018 U-Net segmenter and strictly load trained best weights."""
    model, _ = build_isic2018_model(SEG_ARCH, SEG_INPUT_SIZE)
    model.load_state_dict(_load_fp32_state_dict(ckpt_path), strict=True)
    model.eval()
    return model


def _verify_onnx_parity(
    model: torch.nn.Module,
    onnx_path: Path,
    dummy_input: torch.Tensor,
    input_name: str,
    atol: float = 1e-3,
) -> float:
    """Validate ONNX graph and numerical equivalence against PyTorch output."""
    onnx.checker.check_model(str(onnx_path))
    with torch.no_grad():
        torch_out = model(dummy_input).cpu().numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {input_name: dummy_input.cpu().numpy()})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_abs_diff > atol:
        raise RuntimeError(f"ONNX parity check failed for {onnx_path.name}: max_abs_diff={max_abs_diff:.6f} > {atol}")
    return max_abs_diff


def _export_atomic(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    input_name: str,
    output_name: str,
) -> None:
    """Export model to ONNX atomically via a temporary file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".onnx.tmp")
    try:
        torch.onnx.export(
            model,
            (dummy_input,),
            str(tmp_path),
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={input_name: {0: "batch_size"}, output_name: {0: "batch_size"}},
            do_constant_folding=True,
            opset_version=ONNX_OPSET,
        )
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def export_classifier_to_onnx(
    ckpt_path: Path = DEFAULT_CLF_CKPT,
    output_path: Path = DEFAULT_CLF_ONNX,
    verify: bool = True,
) -> dict[str, float | int | str]:
    """Export trained ISIC 2024 Swin-T classifier checkpoint to ONNX."""
    model = load_isic2024_classifier(ckpt_path)
    dummy = torch.randn(1, 3, CLF_INPUT_SIZE, CLF_INPUT_SIZE, generator=torch.Generator().manual_seed(42))
    _export_atomic(model, dummy, output_path, input_name="input", output_name="logits")
    max_abs_diff = _verify_onnx_parity(model, output_path, dummy, input_name="input") if verify else -1.0
    return {
        "model": f"{CLF_ARCH}_{CLF_INPUT_SIZE}_lr05_fold0",
        "checkpoint": str(ckpt_path),
        "onnx_path": str(output_path),
        "params": sum(p.numel() for p in model.parameters()),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "max_abs_diff": max_abs_diff,
    }


def export_segmenter_to_onnx(
    ckpt_path: Path = DEFAULT_SEG_CKPT,
    output_path: Path = DEFAULT_SEG_ONNX,
    verify: bool = True,
) -> dict[str, float | int | str]:
    """Export trained ISIC 2018 U-Net segmenter checkpoint to ONNX."""
    model = load_isic2018_segmenter(ckpt_path)
    dummy = torch.randn(1, 3, SEG_INPUT_SIZE, SEG_INPUT_SIZE, generator=torch.Generator().manual_seed(42))
    _export_atomic(model, dummy, output_path, input_name="input", output_name="mask_logits")
    max_abs_diff = _verify_onnx_parity(model, output_path, dummy, input_name="input") if verify else -1.0
    return {
        "model": f"{SEG_ARCH}_{SEG_INPUT_SIZE}_ep40",
        "checkpoint": str(ckpt_path),
        "onnx_path": str(output_path),
        "params": sum(p.numel() for p in model.parameters()),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "max_abs_diff": max_abs_diff,
    }


def ensure_onnx_models_exported(
    clf_ckpt: Path = DEFAULT_CLF_CKPT,
    seg_ckpt: Path = DEFAULT_SEG_CKPT,
    clf_onnx: Path = DEFAULT_CLF_ONNX,
    seg_onnx: Path = DEFAULT_SEG_ONNX,
    force: bool = False,
    verify: bool = True,
) -> dict[str, dict[str, float | int | str]]:
    """Export real trained checkpoints to ONNX if artifacts do not exist or force=True."""
    results: dict[str, dict[str, float | int | str]] = {}
    if force or not clf_onnx.exists():
        results["classifier"] = export_classifier_to_onnx(clf_ckpt, clf_onnx, verify=verify)
    if force or not seg_onnx.exists():
        results["segmenter"] = export_segmenter_to_onnx(seg_ckpt, seg_onnx, verify=verify)
    return results
