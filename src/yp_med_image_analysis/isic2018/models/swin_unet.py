"""Swin-UNet-подобная сеть (идея Cao et al., 2021, https://arxiv.org/abs/2105.05537): Swin-энкодер, симметричный декодер с PatchExpanding.

Упрощения относительно статьи: внимание глобальное (окна и сдвиг окон не реализованы, `window_size` хранится, но не используется),
нет позиционных кодировок и relative position bias, на последнем (самом высоком) разрешении skip-связи нет.
Глобальное внимание на 64×64 токенах первой стадии (вход 256) дорого по памяти: на видеокарте на 6 ГБ берите малый батч и --amp.
"""
import torch
import torch.nn as nn


class WindowAttention(nn.Module):
    """Multi-head self-attention (в этой версии — по всем токенам; `window_size` не используется)."""

    def __init__(self, dim: int, window_size, num_heads: int):
        super().__init__()
        self.dim, self.window_size, self.num_heads = dim, window_size, num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = self.attn_drop(((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B, N, C)))


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int | None = None, out_features: int | None = None, drop: float = 0.0):
        super().__init__()
        out_features, hidden_features = out_features or in_features, hidden_features or in_features
        self.fc1, self.act, self.fc2, self.drop = nn.Linear(in_features, hidden_features), nn.GELU(), nn.Linear(hidden_features, out_features), nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 7, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=(window_size, window_size), num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x, H, W):
        assert x.shape[1] == H * W
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    """Downsampling: 2×2 соседних токена -> 1 токен с удвоенным числом каналов."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1).view(B, -1, 4 * C)
        return self.reduction(self.norm(x))


class PatchExpanding(nn.Module):
    """Upsampling ×2: каналы C -> C/2, разрешение ×2."""

    def __init__(self, dim: int, dim_scale: int = 2):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = nn.LayerNorm(dim // dim_scale)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W
        x = self.expand(x).view(B, H, W, 2, 2, C // 2).permute(0, 1, 3, 2, 4, 5).contiguous()
        return self.norm(x.view(B, H * 2 * W * 2, C // 2))


class FinalPatchExpanding4x(nn.Module):
    """Финальный upsampling ×4: каналы сохраняются, разрешение ×4 (возвращает токены B, 16*H*W, C)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert L == H * W
        x = self.expand(x).view(B, H, W, 4, 4, C).permute(0, 1, 3, 2, 4, 5).contiguous()
        return self.norm(x.view(B, H * 4 * W * 4, C))


class BasicLayer(nn.Module):
    """Стадия энкодера: depth блоков и (опционально) PatchMerging."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 7, downsample=None):
        super().__init__()
        self.blocks = nn.ModuleList(SwinTransformerBlock(dim, num_heads, window_size) for _ in range(depth))
        self.downsample = downsample(dim=dim) if downsample is not None else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        if self.downsample is not None:
            x, H, W = self.downsample(x, H, W), H // 2, W // 2
        return x, H, W


class BasicLayerUp(nn.Module):
    """Стадия декодера: depth блоков и (опционально) PatchExpanding."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 7, upsample=None):
        super().__init__()
        self.blocks = nn.ModuleList(SwinTransformerBlock(dim, num_heads, window_size) for _ in range(depth))
        self.upsample = PatchExpanding(dim=dim, dim_scale=2) if upsample is not None else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        if self.upsample is not None:
            x, H, W = self.upsample(x, H, W), H * 2, W * 2
        return x, H, W


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 256, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 96):
        super().__init__()
        self.img_size, self.patch_size = img_size, patch_size
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))  # B, num_patches, embed_dim


class SwinUNet(nn.Module):
    """Вход [B,3,S,S] (S кратно 32) -> логиты [B,1,S,S]."""

    def __init__(self, img_size: int = 256, in_channels: int = 3, out_channels: int = 1,
                 embed_dim: int = 96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24)):
        super().__init__()
        self.num_layers = n = len(depths)
        self.num_features = embed_dim * 2 ** (n - 1)
        self.patch_embed = PatchEmbed(img_size, 4, in_channels, embed_dim)
        self.layers = nn.ModuleList(
            BasicLayer(embed_dim * 2 ** i, depths[i], num_heads[i], 7, PatchMerging if i < n - 1 else None) for i in range(n))
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        for i in range(n - 1):
            dim = embed_dim * 2 ** (n - 1 - i)
            self.concat_back_dim.append(nn.Linear(dim * 2, dim))
            self.layers_up.append(BasicLayerUp(dim, depths[n - 1 - i], num_heads[n - 1 - i], 7, PatchExpanding))
        self.norm = nn.LayerNorm(self.num_features)
        self.norm_up = nn.LayerNorm(embed_dim)
        self.up = FinalPatchExpanding4x(embed_dim)
        self.output = nn.Conv2d(embed_dim, out_channels, 1)

    def forward(self, x):
        x = self.patch_embed(x)
        H, W = self.patch_embed.patches_resolution
        skips = []
        for layer in self.layers:
            skips.append(x)
            x, H, W = layer(x, H, W)
        x = self.norm(x)
        for i, layer_up in enumerate(self.layers_up):
            if i > 0:
                x = self.concat_back_dim[i](torch.cat([x, skips[self.num_layers - 1 - i]], -1))
            x, H, W = layer_up(x, H, W)
        x = self.up(self.norm_up(x), H, W)
        B = x.shape[0]
        x = x.view(B, H * 4, W * 4, -1).permute(0, 3, 1, 2).contiguous()
        return self.output(x)
