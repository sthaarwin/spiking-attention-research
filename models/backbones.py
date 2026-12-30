"""
Spiking Vision Transformer backbones built from adaptive-threshold spiking
neurons and pluggable attention mechanisms (Vanilla Softmax, SSA, Linear, and Proposed).
"""

from typing import Any, Dict, Optional
import torch
import torch.nn as nn

from .neurons import AdaptiveThresholdLIFNode
from .attention_proposed import ThresholdGatedSpikingAttention
from .attention_ssa import SpikingSelfAttention
from .attention_linear import AssociativeLinearAttention
from .attention_vanilla import VanillaSoftmaxAttention


def create_attention_layer(
    attn_type: str,
    dim: int,
    num_heads: int = 4,
    tau: float = 2.0,
    adaptive: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Factory creating an attention module by name."""
    attn_type = attn_type.lower()
    if attn_type in ("proposed", "tgsa"):
        return ThresholdGatedSpikingAttention(
            dim=dim, num_heads=num_heads, tau=tau, adaptive=adaptive, **kwargs
        )
    elif attn_type in ("ssa", "spikformer"):
        ssa_kwargs = {k: v for k, v in kwargs.items() if k in ("qkv_bias", "proj_drop", "initial_alpha", "initial_beta")}
        return SpikingSelfAttention(
            dim=dim, num_heads=num_heads, tau=tau, adaptive=adaptive, **ssa_kwargs
        )
    elif attn_type in ("linear", "associative"):
        linear_kwargs = {k: v for k, v in kwargs.items() if k in ("qkv_bias", "proj_drop", "scale_by_length")}
        return AssociativeLinearAttention(
            dim=dim, num_heads=num_heads, **linear_kwargs
        )
    elif attn_type in ("vanilla", "softmax"):
        vanilla_kwargs = {k: v for k, v in kwargs.items() if k in ("qkv_bias", "proj_drop")}
        return VanillaSoftmaxAttention(
            dim=dim, num_heads=num_heads, **vanilla_kwargs
        )
    else:
        raise ValueError(
            f"Unknown attention type '{attn_type}'. Supported: 'proposed', 'ssa', 'linear', 'vanilla'."
        )


class SpikingTransformerBlock(nn.Module):
    """Normalization-free transformer block with configurable attention and spiking MLP.
    
    Uses power-of-two residual scaling (default gamma=0.25) instead of LayerNorm/BatchNorm
    to stabilize variance across deep layers. On integer microcontrollers (e.g. ESP32),
    gamma=0.25 is a single 2-bit right-shift (>> 2).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        tau: float = 2.0,
        attn_type: str = "proposed",
        adaptive: bool = True,
        residual_scale: float = 0.25,
        **attn_kwargs: Any,
    ):
        super().__init__()
        self.residual_scale = residual_scale

        self.attn = create_attention_layer(
            attn_type=attn_type,
            dim=dim,
            num_heads=num_heads,
            tau=tau,
            adaptive=adaptive,
            **attn_kwargs,
        )

        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.lif1 = AdaptiveThresholdLIFNode(tau=tau)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.lif2 = AdaptiveThresholdLIFNode(tau=tau)

    def reset(self, reset_stats: bool = True) -> None:
        if hasattr(self.attn, "reset"):
            self.attn.reset(reset_stats=reset_stats)
        self.lif1.reset(reset_stats=reset_stats)
        self.lif2.reset(reset_stats=reset_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [T, B, N, D]
        x = x + self.residual_scale * self.attn(x)
        x = x + self.residual_scale * self.lif2(self.fc2(self.lif1(self.fc1(x))))
        return x


class SpikingVisionTransformer(nn.Module):
    """
    Spiking Vision Transformer for static image classification.
    Supports controlled comparison across 4 attention mechanisms.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        T: int = 4,
        attn_type: str = "proposed",
        tau: float = 2.0,
        adaptive: bool = True,
        mlp_ratio: float = 4.0,
        use_conv_stem: bool = False,
        **attn_kwargs: Any,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.T = T
        self.attn_type = attn_type
        self.use_conv_stem = use_conv_stem and patch_size == 4

        self.num_patches = (img_size // patch_size) ** 2

        if self.use_conv_stem:
            # Normalization-free 2-layer spiking conv stem (stride 2 + stride 2 = stride 4).
            # Layer 2 receives binary spikes from stem_lif (pure ACs, no BatchNorm/ReLU).
            stem_dim = embed_dim // 2
            self.stem_conv1 = nn.Conv2d(in_channels, stem_dim, kernel_size=3, stride=2, padding=1)
            self.stem_lif = AdaptiveThresholdLIFNode(tau=tau)
            self.stem_conv2 = nn.Conv2d(stem_dim, embed_dim, kernel_size=3, stride=2, padding=1)
            # Compensate variance shrinkage from sparse ~25% binary spike inputs (0 runtime cost).
            with torch.no_grad():
                self.stem_conv2.weight.mul_(2.0)
            self.patch_embed = None
        else:
            self.patch_embed = nn.Conv2d(
                in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
            )
            self.stem_conv1 = None
            self.stem_lif = None
            self.stem_conv2 = None
        # Learnable positional embedding (pure addition, 0 MACs)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.patch_lif = AdaptiveThresholdLIFNode(tau=tau)

        self.blocks = nn.ModuleList(
            [
                SpikingTransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    tau=tau,
                    attn_type=attn_type,
                    adaptive=adaptive,
                    **attn_kwargs,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(embed_dim, num_classes)

    def reset(self, reset_stats: bool = True) -> None:
        if self.stem_lif is not None:
            self.stem_lif.reset(reset_stats=reset_stats)
        self.patch_lif.reset(reset_stats=reset_stats)
        for block in self.blocks:
            block.reset(reset_stats=reset_stats)

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_conv_stem:
            # Static input [B, C, H, W]: run conv1 once, spike across T, then spike-driven conv2.
            if x.ndim == 5:
                b, t = x.shape[0], x.shape[1]
                x1 = self.stem_conv1(x.transpose(0, 1).flatten(0, 1))
                x1 = x1.reshape(t, b, *x1.shape[1:])
            else:
                b = x.shape[0]
                t = self.T
                x1 = self.stem_conv1(x).unsqueeze(0).repeat(t, 1, 1, 1, 1)
            s1 = self.stem_lif(x1)                     # [T, B, D/2, H/2, W/2]
            x2 = self.stem_conv2(s1.flatten(0, 1))     # [T*B, D, H/4, W/4]
            x2 = x2.flatten(2).transpose(1, 2).reshape(t, b, self.num_patches, self.embed_dim)
            return x2 + self.pos_embed.unsqueeze(0)
        if x.ndim == 5:
            b, t = x.shape[0], x.shape[1]
            x = self.patch_embed(x.transpose(0, 1).flatten(0, 1))
            x = x.flatten(2).transpose(1, 2).reshape(t, b, self.num_patches, self.embed_dim)
            return x + self.pos_embed.unsqueeze(0)
        x = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        return x.unsqueeze(0).repeat(self.T, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._embed(x)
        x = self.patch_lif(x)

        for block in self.blocks:
            x = block(x)

        # Global temporal and token average pooling
        x = x.mean(dim=(0, 2))                          # [B, D]
        return self.head(x)


class StandardTransformerBlock(nn.Module):
    """
    Conventional Pre-LN Vision Transformer block:
    LayerNorm -> Multi-Head Softmax Attention -> LayerNorm -> GELU MLP
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = VanillaSoftmaxAttention(dim=dim, num_heads=num_heads, proj_drop=proj_drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(proj_drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(proj_drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        x_norm = self.norm1(x).unsqueeze(0)  # [1, B, N, D]
        attn_out = self.attn(x_norm).squeeze(0)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class StandardVisionTransformer(nn.Module):
    """
    Conventional floating-point Vision Transformer (ANN ViT).
    Serves as the dense non-spiking reference for accuracy, FLOPs, and energy benchmarks.
    """

    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        proj_drop: float = 0.0,
        use_conv_stem: bool = False,
        **kwargs: Any,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.use_conv_stem = use_conv_stem and patch_size == 4
        self.num_patches = (img_size // patch_size) ** 2
        self.T = 1

        if self.use_conv_stem:
            stem_dim = embed_dim // 2
            self.patch_embed = nn.Sequential(
                nn.Conv2d(in_channels, stem_dim, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(stem_dim, embed_dim, kernel_size=3, stride=2, padding=1),
            )
        else:
            self.patch_embed = nn.Conv2d(
                in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
            )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.norm = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList(
            [
                StandardTransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    proj_drop=proj_drop,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(embed_dim, num_classes)

    def reset(self, reset_stats: bool = True) -> None:
        """Compatibility method for standard ViT."""
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        x = self.patch_embed(x)               # [B, D, h, w]
        x = x.flatten(2).transpose(1, 2) + self.pos_embed  # [B, N, D]
        x = self.norm(x)

        for block in self.blocks:
            x = block(x)

        x = x.mean(dim=1)                     # [B, D]
        return self.head(x)

    def count_operations(self, B: int = 1) -> Dict[str, int]:
        """Calculate total theoretical MACs and ACs for standard ViT."""
        N = self.num_patches
        D = self.embed_dim
        if self.use_conv_stem:
            stem_dim = D // 2
            h1 = self.img_size // 2
            h2 = self.img_size // 4
            patch_macs = B * (
                h1 * h1 * (9 * self.in_channels * stem_dim)
                + h2 * h2 * (9 * stem_dim * D)
            )
        else:
            patch_macs = B * N * (self.patch_size * self.patch_size * self.in_channels * D)
        total_attn_macs = 0
        total_mlp_macs = 0
        for block in self.blocks:
            attn_ops = block.attn.count_operations(T=1, B=B, N=N)
            total_attn_macs += attn_ops["projection_macs"] + attn_ops["attention_macs"]
            total_mlp_macs += B * N * (2 * D * int(D * self.mlp_ratio))

        classifier_macs = B * D * self.num_classes
        total_macs = patch_macs + total_attn_macs + total_mlp_macs + classifier_macs
        return {
            "total_macs": total_macs,
            "total_acs": 0,
            "attention_macs": total_attn_macs,
            "attention_acs": 0,
        }

