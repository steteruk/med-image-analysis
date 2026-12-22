import pytest
import torch

from yp_med_image_analysis.isic2018.models import MODELS, build_model, count_params
from yp_med_image_analysis.isic2018.models.transunet import SimpleTransUNet


@pytest.mark.parametrize("name", [m for m in MODELS if m != "transunet"])
def test_output_matches_input_size(name):
    model, lr = build_model(name, 64)
    x = torch.randn(2, 3, 64, 64)
    assert model.eval()(x).shape == (2, 1, 64, 64)
    assert lr > 0 and count_params(model) > 1e6


def test_transunet_output_matches_input_size():
    # уменьшенная версия: полная (138 M параметров) в тесте не нужна; регрессия — раньше выход был в 4 раза меньше входа
    for size in (64, 96):
        m = SimpleTransUNet(embed_dim=64, depth=1, num_heads=4).eval()
        assert m(torch.randn(1, 3, size, size)).shape == (1, 1, size, size)


def test_registry_has_four_architectures():
    assert set(MODELS) == {"unet", "attention_unet", "transunet", "swin_unet"}


def test_attention_unet_differs_from_unet_and_backprops():
    unet, att = build_model("unet", 64)[0], build_model("attention_unet", 64)[0]
    assert count_params(att) > count_params(unet)
    x = torch.randn(2, 3, 64, 64)
    att(x).mean().backward()
    assert all(g.grad is not None for g in att.attention_gates.parameters())
