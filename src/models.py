import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.act(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ViewPyramidEncoder(nn.Module):
    """Domain-agnostic 4-scale CNN spatial encoder for any C-channel 2D view."""

    def __init__(self, in_ch: int, base_ch: int = 32, dropout: float = 0.1):
        super().__init__()
        self.enc1 = ResConvBlock(in_ch, base_ch)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), ResConvBlock(base_ch, base_ch * 2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), ResConvBlock(base_ch * 2, base_ch * 4, dropout=dropout))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), ResConvBlock(base_ch * 4, base_ch * 8, dropout=dropout))

    def forward(self, x):
        f1 = self.enc1(x)
        f2 = self.enc2(f1)
        f3 = self.enc3(f2)
        f4 = self.enc4(f3)
        return [f1, f2, f3, f4]


class SpatialReductionAttention(nn.Module):
    """Memory-efficient SegFormer/PVT-style Multi-Head Self-Attention for 2D feature maps."""

    def __init__(self, dim: int, num_heads: int = 4, sr_ratio: int = 1, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sr_ratio = sr_ratio

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.kv = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio, bias=False)
            self.sr_norm = nn.GroupNorm(1, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q = self.q(x).reshape(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)  # (B, heads, HW, hd)

        if self.sr_ratio > 1:
            x_kv = self.sr_norm(self.sr(x))
        else:
            x_kv = x
        _, _, Hk, Wk = x_kv.shape
        kv = self.kv(x_kv).reshape(B, 2, self.num_heads, self.head_dim, Hk * Wk)
        k = kv[:, 0].transpose(2, 3)  # (B, heads, HkWk, hd)
        v = kv[:, 1].transpose(2, 3)

        attn = F.scaled_dot_product_attention(q, k, v)  # (B, heads, HW, hd)
        out = attn.transpose(2, 3).reshape(B, C, H, W)
        return self.drop(self.proj(out))


class MixTransformerBlock(nn.Module):
    """Hierarchical Vision Transformer block: PreNorm + SR-MHSA + Depthwise Conv Mix-FFN."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = SpatialReductionAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio, dropout=dropout)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False),
            nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=False),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerPyramidEncoder(nn.Module):
    """Domain-agnostic 4-scale Hierarchical Vision Transformer encoder (SegFormer-style)."""

    def __init__(self, in_ch: int, base_ch: int = 32, dropout: float = 0.1):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8
        self.patch1 = nn.Sequential(nn.Conv2d(in_ch, c1, 3, stride=1, padding=1, bias=False), nn.GroupNorm(1, c1))
        self.block1 = MixTransformerBlock(c1, num_heads=2, sr_ratio=8, dropout=0.0)

        self.patch2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.GroupNorm(1, c2))
        self.block2 = MixTransformerBlock(c2, num_heads=4, sr_ratio=4, dropout=0.0)

        self.patch3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False), nn.GroupNorm(1, c3))
        self.block3 = MixTransformerBlock(c3, num_heads=8, sr_ratio=2, dropout=dropout)

        self.patch4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False), nn.GroupNorm(1, c4))
        self.block4 = MixTransformerBlock(c4, num_heads=8, sr_ratio=1, dropout=dropout)

    def forward(self, x):
        f1 = self.block1(self.patch1(x))
        f2 = self.block2(self.patch2(f1))
        f3 = self.block3(self.patch3(f2))
        f4 = self.block4(self.patch4(f3))
        return [f1, f2, f3, f4]


class PyramidDecoder(nn.Module):
    """Shared U-Net decoder producing 1-channel segmentation logits."""

    def __init__(self, base_ch: int = 32):
        super().__init__()
        self.up3 = ResConvBlock(base_ch * 8 + base_ch * 4, base_ch * 4)
        self.up2 = ResConvBlock(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.up1 = ResConvBlock(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, feats):
        f1, f2, f3, f4 = feats
        d3 = self.up3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False), f3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        return self.head(d1).squeeze(1)


class AgnosticKViewSegmenter(nn.Module):
    """
    Domain-agnostic K-view segmentation model supporting pluggable backbones ('cnn' | 'transformer')
    and fusion modes ('single' | 'early' | 'late').
    """

    def __init__(
        self,
        view_channels: list[int],
        fusion_mode: str = "late",
        base_ch: int = 32,
        dropout: float = 0.1,
        backbone: str = "cnn",
    ):
        super().__init__()
        self.view_channels = list(view_channels)
        self.num_views = len(self.view_channels)
        self.fusion_mode = fusion_mode
        self.base_ch = base_ch
        self.backbone = backbone

        enc_cls = ViewPyramidEncoder if backbone == "cnn" else TransformerPyramidEncoder

        if fusion_mode == "single":
            assert self.num_views == 1, "fusion_mode='single' requires len(view_channels) == 1"
            self.encoder = enc_cls(self.view_channels[0], base_ch=base_ch, dropout=dropout)
        elif fusion_mode == "early":
            self.encoder = enc_cls(sum(self.view_channels), base_ch=base_ch, dropout=dropout)
        elif fusion_mode == "late":
            self.encoders = nn.ModuleList([
                enc_cls(c, base_ch=base_ch, dropout=dropout) for c in self.view_channels
            ])
            scales = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
            self.fuse_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(s * self.num_views, s, kernel_size=1, bias=False),
                    nn.BatchNorm2d(s),
                    nn.GELU(),
                )
                for s in scales
            ])
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.decoder = PyramidDecoder(base_ch=base_ch)

    def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
        if self.fusion_mode == "single":
            feats = self.encoder(views[0])
        elif self.fusion_mode == "early":
            feats = self.encoder(torch.cat(views, dim=1))
        else:
            per_view_feats = [enc(v) for enc, v in zip(self.encoders, views)]
            feats = [
                proj(torch.cat([vf[s] for vf in per_view_feats], dim=1))
                for s, proj in enumerate(self.fuse_projs)
            ]
        return self.decoder(feats)
