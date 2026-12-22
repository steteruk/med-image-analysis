"""Архитектуры сегментации ISIC 2018. Реестр MODELS: имя -> (класс, lr по умолчанию)."""
import torch

from .swin_unet import SwinUNet
from .transunet import SimpleTransUNet
from .unet import AttentionUNet, UNet

MODELS = {  # имя -> (класс, lr по умолчанию; как в исходном ML.ipynb)
    "unet": (UNet, 1e-4),
    "attention_unet": (AttentionUNet, 1e-4),
    "transunet": (SimpleTransUNet, 5e-5),
    "swin_unet": (SwinUNet, 1e-4),
}


def build_model(name: str, size: int = 256) -> tuple[torch.nn.Module, float]:
    cls, lr = MODELS[name]
    return (cls(img_size=size) if name in ("transunet", "swin_unet") else cls()), lr


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
