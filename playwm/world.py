"""The world model: predicts the next feature map from the last two and an action.

    z      = [(M_prev - mean) / sd, (M_cur - mean) / sd, action planes (2), coordinate planes x, y in [-1, 1]]   68 x 16 x 16
    dM     = conv1x1 -> 4 residual blocks (two 3x3 convs, GELU) -> GELU -> conv1x1 to 32 channels
    M_next = relu(M_cur + dM * dsd)

mean / sd are the per-channel moments of the encoder's maps on play data; dsd is the per-channel sd of one-step map
changes, so the network predicts changes in units of a typical step. On CUDA the network runs under bf16 autocast.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .encoder import bf16_on_cuda

C, HW = 32, 16


class WorldModel(nn.Module):
    def __init__(self, channels=48, blocks=4):
        super().__init__()
        self.inp = nn.Conv2d(2 * C + 2 + 2, channels, 1)
        self.c1 = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(blocks)])
        self.c2 = nn.ModuleList([nn.Conv2d(channels, channels, 3, padding=1) for _ in range(blocks)])
        self.out = nn.Conv2d(channels, C, 1)
        self.register_buffer("mean", torch.zeros(1, C, 1, 1))
        self.register_buffer("sd", torch.ones(1, C, 1, 1))
        self.register_buffer("dsd", torch.ones(1, C, 1, 1))
        lin = torch.linspace(-1, 1, HW)
        self.register_buffer("coords", torch.stack(torch.meshgrid(lin, lin, indexing="xy"))[None])  # [1, 2, 16, 16]

    def delta(self, prev, cur, action):
        """prev, cur [B, 32, 16, 16]; action [B, 2] -> the standardized change dM [B, 32, 16, 16] float32."""
        B = cur.shape[0]
        parts = [(prev - self.mean) / self.sd, (cur - self.mean) / self.sd,
                 action[:, :, None, None].expand(B, 2, HW, HW), self.coords.expand(B, 2, HW, HW)]
        z = torch.cat([p.float() for p in parts], 1)
        with bf16_on_cuda(z):
            if z.is_cuda:
                z = z.contiguous(memory_format=torch.channels_last)
            h = self.inp(z)
            for a, b in zip(self.c1, self.c2):
                h = h + b(F.gelu(a(F.gelu(h))))
            y = self.out(F.gelu(h))
        return y.float().contiguous()

    def forward(self, prev, cur, action):
        """-> the next map M_next [B, 32, 16, 16] float32."""
        return torch.relu(cur.float() + self.delta(prev, cur, action) * self.dsd)

    @torch.no_grad()
    def step_chunked(self, prev, cur, action, chunk=8192):
        n = cur.shape[0]
        if n <= chunk:
            return self(prev, cur, action)
        return torch.cat([self(prev[i:i + chunk], cur[i:i + chunk], action[i:i + chunk]) for i in range(0, n, chunk)])
