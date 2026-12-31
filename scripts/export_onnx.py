"""Reproducible CLI to export trained ISIC 2024 (Swin-T) and ISIC 2018 (U-Net) checkpoints to ONNX.

Usage:
    uv run python scripts/export_onnx.py [--force] [--no-verify]
"""

import argparse
import json
from pathlib import Path

from yp_med_image_analysis.export import (
    DEFAULT_CLF_CKPT,
    DEFAULT_CLF_ONNX,
    DEFAULT_SEG_CKPT,
    DEFAULT_SEG_ONNX,
    ensure_onnx_models_exported,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained ISIC models to ONNX Runtime format.")
    parser.add_argument("--clf-ckpt", type=Path, default=DEFAULT_CLF_CKPT, help="ISIC 2024 Swin-T .pt checkpoint")
    parser.add_argument("--seg-ckpt", type=Path, default=DEFAULT_SEG_CKPT, help="ISIC 2018 U-Net .pt checkpoint")
    parser.add_argument("--clf-onnx", type=Path, default=DEFAULT_CLF_ONNX, help="Output ONNX path for classifier")
    parser.add_argument("--seg-onnx", type=Path, default=DEFAULT_SEG_ONNX, help="Output ONNX path for segmenter")
    parser.add_argument("--force", action="store_true", help="Re-export even if ONNX files already exist")
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX checker and PyTorch parity check")
    args = parser.parse_args()

    results = ensure_onnx_models_exported(
        clf_ckpt=args.clf_ckpt,
        seg_ckpt=args.seg_ckpt,
        clf_onnx=args.clf_onnx,
        seg_onnx=args.seg_onnx,
        force=args.force,
        verify=not args.no_verify,
    )
    if results:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        print("ONNX artifacts already exist. Pass --force to re-export.")


if __name__ == "__main__":
    main()
