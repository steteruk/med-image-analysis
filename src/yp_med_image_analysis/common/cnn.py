"""Утилиты картиночных бейзлайнов (ResNet-50 / EfficientNetV2-S|B4 / Swin-T): модели, аугментации на GPU, инференс.

Бинарная классификация (1 логит). Формат данных и цикл обучения — в модуле конкретного исследования.
"""
import numpy as np
import timm
import torch
import torch.nn.functional as F

MODELS = {  # имя -> (timm-имя с предобученными весами, доп. kwargs, lr)
    "resnet50": ("resnet50.a1_in1k", {}, 3e-4),
    "effnetv2s": ("tf_efficientnetv2_s.in21k_ft_in1k", {}, 3e-4),
    "effnetb4": ("efficientnet_b4.ra2_in1k", {}, 3e-4),
    "swin_t": ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", {}, 1e-4),
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def build_model(name: str, size: int, pretrained: bool = True) -> tuple[torch.nn.Module, float]:
    tname, kw, lr = MODELS[name]
    if name.startswith("swin"):
        # на родном 224 окно по умолчанию (7); на меньших входах окно 7 не делит карты признаков -> 4
        kw = {**kw, "img_size": size} if size == 224 else {**kw, "img_size": size, "window_size": 4}
        if size == 224:
            kw.pop("window_size", None)
    return timm.create_model(tname, pretrained=pretrained, num_classes=1, **kw), lr


def to_input(xb: torch.Tensor, dev) -> torch.Tensor:
    x = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
    return ((x - MEAN.to(dev)) / STD.to(dev)).contiguous(memory_format=torch.channels_last)


def augment_strong(x: torch.Tensor) -> torch.Tensor:
    """Сильнее базовой: поворот на любой угол, масштаб ±15 %, сдвиг ±6 %, отражения, цветовой баланс ±8 % по каналам,
    яркость/контраст. Всё на GPU, свой набор параметров у каждого снимка батча."""
    b, dev = x.shape[0], x.device
    th = torch.rand(b, device=dev) * 2 * torch.pi
    sc = 1 + (torch.rand(b, device=dev) - 0.5) * 0.3
    flip = torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(th) / sc, torch.sin(th) / sc
    t = (torch.rand(b, 2, device=dev) - 0.5) * 0.12 * 2
    theta = torch.stack([torch.stack([cos * flip, -sin, t[:, 0]], 1), torch.stack([sin * flip, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    x = x * (1 + (torch.rand(b, 3, 1, 1, device=dev) - 0.5) * 0.16)
    c = 1 + (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.3
    d = (torch.rand(b, 1, 1, 1, device=dev) - 0.5) * 0.3
    return (x * c + d).contiguous(memory_format=torch.channels_last)


def augment(x: torch.Tensor, strong: bool = False) -> torch.Tensor:
    """x: нормированный батч на GPU. Flip/rot90 (поражения без ориентации), яркость/контраст, небольшой сдвиг."""
    if strong:
        return augment_strong(x)
    b = x.shape[0]
    m = torch.rand(b, device=x.device) < 0.5
    x = torch.where(m.view(-1, 1, 1, 1), x.flip(3), x)
    m = torch.rand(b, device=x.device) < 0.5
    x = torch.where(m.view(-1, 1, 1, 1), x.flip(2), x)
    x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (2, 3))
    c = 1 + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3   # контраст ±15%
    d = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.3       # яркость ±0.15σ
    x = x * c + d
    s = max(1, x.shape[-1] // 16)                                   # сдвиг до 1/16 кадра (без сильного crop)
    dx, dy = (int(v) for v in torch.randint(-s, s + 1, (2,)))
    return torch.roll(x, (dy, dx), (2, 3))


@torch.no_grad()
def predict_loader(model, loader, dev) -> np.ndarray:
    """Логиты для всех батчей загрузчика (порядок сохраняется). Батч: uint8 [B,H,W,3] или (uint8, ...)."""
    model.eval()
    out = []
    for batch in loader:
        x = to_input(batch[0] if isinstance(batch, (list, tuple)) else batch, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            o = model(x).float().squeeze(1)
        if not torch.isfinite(o).all():  # fp16 может переполниться (замечено у EfficientNet-B4) -> считаем батч в fp32
            o = model(x).float().squeeze(1)
        out.append(o.cpu())
    return torch.cat(out).numpy()
