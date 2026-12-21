"""The Bhole block — the one building block every Bhole model is made of.

    x ─► norm ─► split-dilation conv ─► + ─► norm ─► windowed attention ─► + ─► norm ─► SwiGLU ─► + ─►
    └──────────────────────────────────┘    └───────────────────────────────┘   └──────────────────┘

* Split-dilation conv: one depthwise conv whose channels are split into groups with dilations
  1, 2, 4, 8 — each group "spreads" out to a different time range for the price of one conv.
* Windowed attention: every frame attends only to frames within ±window, with rotary positions,
  so cost grows linearly with length (cheap on CPU for long audio).
* SwiGLU feed-forward.
* Every norm is an RMSNorm that can be conditioned on a vector c (speaker identity in TTS).

Shapes: x (B, T, d); mask (B, T) bool, True = real frame; c (B, cond_dim) or None.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, cond_dim: int = 0, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps
        self.cond = None
        if cond_dim:
            self.cond = nn.Linear(cond_dim, 2 * d)  # predicts (scale, shift) from c
            nn.init.zeros_(self.cond.weight)
            nn.init.zeros_(self.cond.bias)

    def forward(self, x, c=None):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        if self.cond is not None and c is not None:
            scale, shift = self.cond(c).unsqueeze(1).chunk(2, dim=-1)
            y = y * (1 + scale) + shift
        return y


def rotary(x: torch.Tensor) -> torch.Tensor:
    """Rotary position encoding on (B, H, T, Dh)."""
    T, dh = x.shape[-2], x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * inv[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SplitDilationConv(nn.Module):
    def __init__(self, d, kernel=5, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        self.expand = nn.Linear(d, 2 * d)
        n = len(dilations)
        self.sizes = [d // n] * (n - 1) + [d - (d // n) * (n - 1)]
        self.convs = nn.ModuleList(
            nn.Conv1d(g, g, kernel, dilation=r, padding=r * (kernel - 1) // 2, groups=g)
            for g, r in zip(self.sizes, dilations))
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = F.glu(self.expand(x), dim=-1).masked_fill(~mask[..., None], 0.0)
        x = x.transpose(1, 2)
        parts = x.split(self.sizes, dim=1)
        x = torch.cat([conv(p) for conv, p in zip(self.convs, parts)], dim=1).transpose(1, 2)
        return self.drop(self.out(F.silu(x)))


class WindowedAttention(nn.Module):
    def __init__(self, d, heads=4, window=32, dropout=0.1):
        super().__init__()
        assert d % heads == 0 and (d // heads) % 2 == 0, "head dim must be even for rotary"
        self.h, self.window, self.p = heads, window, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = rotary(q), rotary(k)
        idx = torch.arange(T, device=x.device)
        band = (idx[:, None] - idx[None]).abs() <= self.window
        allowed = band[None] & mask[:, None, :]  # (B, T, T)
        allowed = allowed | (idx[:, None] == idx[None])[None]  # never an empty row (same as eye; exports to ONNX)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None],
                                           dropout_p=self.p if self.training else 0.0)
        return self.drop(self.out(y.transpose(1, 2).reshape(B, T, d)))


class SwiGLU(nn.Module):
    def __init__(self, d, mult=2.5, dropout=0.1):
        super().__init__()
        h = int(d * mult)
        self.w1, self.w2, self.w3 = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


class BholeBlock(nn.Module):
    def __init__(self, d, heads=4, window=32, kernel=5, dilations=(1, 2, 4, 8),
                 ff_mult=2.5, dropout=0.1, cond_dim=0):
        super().__init__()
        self.n1, self.n2, self.n3 = (RMSNorm(d, cond_dim) for _ in range(3))
        self.conv = SplitDilationConv(d, kernel, dilations, dropout)
        self.attn = WindowedAttention(d, heads, window, dropout)
        self.ff = SwiGLU(d, ff_mult, dropout)

    def forward(self, x, mask, c=None):
        x = x + self.conv(self.n1(x, c), mask)
        x = x + self.attn(self.n2(x, c), mask)
        x = x + self.ff(self.n3(x, c))
        return x.masked_fill(~mask[..., None], 0.0)


class BholeStack(nn.Module):
    """n Bhole blocks, run `loops` times with the same weights: more depth (compute) for zero extra parameters."""

    def __init__(self, n, d, loops: int = 1, **kw):
        super().__init__()
        self.loops = loops
        self.blocks = nn.ModuleList(BholeBlock(d, **kw) for _ in range(n))
        self.norm = RMSNorm(d, kw.get("cond_dim", 0))

    def forward(self, x, mask, c=None):
        for _ in range(self.loops):
            for b in self.blocks:
                x = b(x, mask, c)
        return self.norm(x, c)
