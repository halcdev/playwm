"""The critic: how many steps from a state's feature map to a goal's feature map.

Two independent twins read [M_s, M_g] (early fusion). Each map is first put on a fixed per-channel uint8 grid
(the grid the critic was trained on), then standardized per channel; two coordinate planes are appended:

    z      = [q(M_s), q(M_g), x, y]                                 66 x 16 x 16
    V_i    = MLP(avgpool_4x4(conv stack(z)))                         4 convs (one stride 2), GELU; MLP with LayerNorm
    V      = (V_1 + V_2) / 2                                         a goal-conditioned value, reward -1 per step
    steps  = log(clamp(1 + (1 - gamma) V, 1e-6, 1)) / log(gamma)

On CUDA the twins run under bf16 autocast; elsewhere in float32.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .encoder import bf16_on_cuda

C, HW = 32, 16
D = C * HW * HW


class Twin(nn.Module):
    def __init__(self, channels=64, hidden=512, pool=4):
        super().__init__()
        c2 = 2 * channels
        self.conv = nn.Sequential(
            nn.Conv2d(2 * C + 2, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, c2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(c2, c2, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(pool))
        layers, d = [], c2 * pool * pool
        for _ in range(2):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden, eps=1e-6)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, z):
        return self.mlp(self.conv(z).flatten(1).float())


class Critic(nn.Module):
    def __init__(self, channels=64, hidden=512, pool=4, gamma=0.99):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("mean", torch.zeros(C))
        self.register_buffer("sd", torch.ones(C))
        self.register_buffer("qscale", torch.ones(C))  # the uint8 grid's per-channel step
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, HW), torch.linspace(-1, 1, HW), indexing="ij")
        self.register_buffer("coord", torch.stack([xs, ys])[None])
        self.t1, self.t2 = Twin(channels, hidden, pool), Twin(channels, hidden, pool)

    def prep(self, s, g):
        """s, g [B, 8192] or [B, 32, 16, 16] raw maps -> z [B, 66, 16, 16]."""
        x = torch.cat([s.reshape(-1, D), g.reshape(-1, D)], -1)
        B = x.shape[0]
        m = x.view(B, 2, C, HW, HW)
        q = self.qscale.view(1, 1, C, 1, 1)
        m = (m.float() / q).round().clamp(0, 255) * q
        m = (m.float() - self.mean.view(1, 1, C, 1, 1)) / self.sd.view(1, 1, C, 1, 1)
        dt = torch.bfloat16 if x.is_cuda else torch.float32
        z = torch.cat([m.view(B, 2 * C, HW, HW).to(dt), self.coord.to(dt).expand(B, 2, HW, HW)], 1)
        return z.contiguous(memory_format=torch.channels_last) if x.is_cuda else z

    def value(self, s, g):
        """-> V(s, g) [B] float32, the mean of the twins."""
        z = self.prep(s, g)
        with bf16_on_cuda(z):
            v1 = self.t1(z).float().squeeze(-1)
            v2 = self.t2(z).float().squeeze(-1)
        return 0.5 * (v1 + v2)

    def forward(self, s, g):
        """-> the predicted number of steps from s to g [B] float32 (0 when V >= 0)."""
        x = (1.0 + (1.0 - self.gamma) * self.value(s, g)).clamp(1e-6, 1.0)
        return torch.log(x) / math.log(self.gamma) + 0.0  # + 0.0 turns -0.0 into 0.0
