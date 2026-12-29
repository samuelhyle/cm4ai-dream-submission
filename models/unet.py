"""Conditional UNet for pixel-space diffusion.

Inputs:
  x: noisy image + references + mask, shape (batch, 5, 512, 512)
     channels = [noisy_target, nucleus, microtubules, er, mask]
  t: timestep (batch,)
  seq_emb: ESM-2 sequence embedding (batch, 1280)

Output: predicted noise (batch, 1, 512, 512)

Sequence conditioning is injected via FiLM modulation on every residual
block (fast, parameter-efficient, strong conditioning). Architecture
follows standard DDPM/ADM UNet patterns with residual blocks, group norm,
attention at the bottleneck, and skip connections.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=device).float()
            / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch * 2)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(
        self, x: torch.Tensor, time_emb: torch.Tensor
    ) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        t_scale, t_shift = self.time_proj(F.silu(time_emb)).chunk(2, dim=1)
        h = h * (1 + t_scale[:, :, None, None]) + t_shift[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention over spatial positions at lower resolutions."""

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.num_heads = num_heads
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(
            b, 3, self.num_heads, c // self.num_heads, h * w
        )
        q, k, v = qkv.unbind(dim=1)  # each (b, heads, dim, hw)
        scale = (c // self.num_heads) ** -0.5
        attn = torch.softmax(
            torch.einsum("bhdi,bhdj->bhij", q, k) * scale, dim=-1
        )
        out = torch.einsum("bhij,bhdj->bhdi", attn, v)
        out = out.reshape(b, c, h, w)
        return x + self.proj(out)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 1,
        time_dim: int = 256,
        seq_dim: int = 1280,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4, 8),
        attention_resolutions: tuple[int, ...] = (32, 16, 8),
        num_heads: int = 8,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )
        self.seq_mlp = nn.Sequential(
            nn.Linear(seq_dim, seq_dim),
            nn.SiLU(),
            nn.Linear(seq_dim, time_dim),
        )
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # Encoder
        self.downs = nn.ModuleList()
        ch = base_channels
        resolution = 512
        for mult in channel_mults:
            out_ch = base_channels * mult
            blocks = nn.ModuleList(
                [
                    ResidualBlock(ch, out_ch, time_dim),
                    ResidualBlock(out_ch, out_ch, time_dim),
                ]
            )
            use_attn = resolution in attention_resolutions
            attn = (
                AttentionBlock(out_ch, num_heads=num_heads)
                if use_attn
                else nn.Identity()
            )
            down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
            self.downs.append(nn.ModuleList([blocks, attn, down]))
            ch = out_ch
            resolution //= 2

        # Middle
        self.mid_block1 = ResidualBlock(ch, ch, time_dim)
        self.mid_attn = AttentionBlock(ch, num_heads=num_heads)
        self.mid_block2 = ResidualBlock(ch, ch, time_dim)

        # Decoder
        self.ups = nn.ModuleList()
        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            # After upsample we have out_ch channels; skip has out_ch channels
            # (it was stored at the matching encoder level).
            blocks = nn.ModuleList(
                [
                    ResidualBlock(2 * out_ch, out_ch, time_dim),
                    ResidualBlock(out_ch, out_ch, time_dim),
                ]
            )
            upsample = nn.ConvTranspose2d(
                ch, out_ch, 4, stride=2, padding=1
            )
            self.ups.append(nn.ModuleList([blocks, upsample]))
            ch = out_ch

        self.final = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        seq_emb: torch.Tensor,
    ) -> torch.Tensor:
        # Combine time and sequence into a single conditioning vector
        cond = self.time_mlp(t) + self.seq_mlp(seq_emb)

        h = self.init_conv(x)

        # Encoder
        skips = []
        for blocks, attn, down in self.downs:
            for block in blocks:
                h = block(h, cond)
            h = attn(h)
            skips.append(h)
            h = down(h)

        # Middle
        h = self.mid_block1(h, cond)
        h = self.mid_attn(h)
        h = self.mid_block2(h, cond)

        # Decoder
        for blocks, upsample in self.ups:
            h = upsample(h)
            skip = skips.pop()
            h = torch.cat([h, skip], dim=1)
            for block in blocks:
                h = block(h, cond)

        return self.final(h)
