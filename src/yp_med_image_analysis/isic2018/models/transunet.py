"""Упрощённая TransUNet (идея Chen et al., 2021, https://arxiv.org/abs/2102.04306): CNN-энкодер -> трансформер -> свёрточный декодер.

Это учебная версия «для демонстрации концепции», а не полная реализация статьи (нет skip-связей и ResNet-энкодера).
При patch_size=16 и входе 256 трансформер видит 4×4 токена, и маска строится с разрешения 16×16 (потом билинейно растягивается).
"""
import torch.nn as nn
import torch.nn.functional as F

from .unet import DoubleConv


class TransformerBlock(nn.Module):
    """Pre-norm блок: Multi-Head Self-Attention + MLP."""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)), nn.GELU(), nn.Linear(int(embed_dim * mlp_ratio), embed_dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h)[0]
        return x + self.mlp(self.norm2(x))


class SimpleTransUNet(nn.Module):
    def __init__(self, img_size: int = 256, in_channels: int = 3, out_channels: int = 1, embed_dim: int = 768,
                 depth: int = 12, num_heads: int = 12, patch_size: int = 16):
        super().__init__()  # img_size не используется: размер входа берётся из тензора
        self.cnn_encoder = nn.Sequential(  # H/4
            DoubleConv(in_channels, 64), nn.MaxPool2d(2), DoubleConv(64, 128), nn.MaxPool2d(2), DoubleConv(128, 256))
        self.patch_embed = nn.Conv2d(256, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.transformer_blocks = nn.ModuleList(TransformerBlock(embed_dim, num_heads) for _ in range(depth))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=2, stride=2), DoubleConv(256, 128),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), DoubleConv(64, 64),
            nn.Conv2d(64, out_channels, kernel_size=1))

    def forward(self, x):
        size = x.shape[2:]
        x = self.patch_embed(self.cnn_encoder(x))          # B, embed_dim, H', W'
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)                   # B, N, embed_dim
        for block in self.transformer_blocks:
            x = block(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return F.interpolate(self.decoder(x), size=size, mode="bilinear", align_corners=True)
