"""The image encoder: a 128 px frame -> a spatial feature map M [32, 16, 16] -> a 512-D vector phi.

    M   = relu(stages(x / 255 - mean_frame))     an Impala CNN (3 stages of 16 / 32 / 32 channels)
    phi = LayerNorm(Linear(flatten(M)))

The world model and the critic work on M; the proposer reads phi. On CUDA the convolutions and the linear layer run
under bf16 autocast (M comes out in bf16); on any other device everything is float32.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch import nn

SIZE = 128


def shrink(images, size=SIZE):
    """uint8 [B, H, W, 3] -> uint8 [B, size, size, 3]: bilinear, align_corners=False, no antialias, rounded."""
    x = images.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=False)
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def bf16_on_cuda(x):
    return torch.autocast("cuda", dtype=torch.bfloat16) if x.is_cuda else contextlib.nullcontext()


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return x + self.c2(torch.relu(self.c1(torch.relu(x))))


class Encoder(nn.Module):
    def __init__(self, channels=(16, 32, 32), blocks=2, dim=512, size=SIZE):
        super().__init__()
        self.register_buffer("mean_frame", torch.zeros(1, 3, size, size))  # the mean play frame, subtracted first
        layers, c = [], 3
        for ch in channels:
            layers += [nn.Conv2d(c, ch, 3, padding=1), nn.MaxPool2d(3, 2, padding=1)]
            layers += [ResBlock(ch) for _ in range(blocks)]
            c = ch
        self.stages = nn.Sequential(*layers)
        s = size
        for _ in channels:
            s = (s + 1) // 2
        self.fc = nn.Linear(c * s * s, dim)
        self.ln = nn.LayerNorm(dim)

    def map(self, images):
        """uint8 [B, 128, 128, 3] -> M [B, 32, 16, 16] (bf16 on CUDA, float32 elsewhere)."""
        x = images.permute(0, 3, 1, 2).float() / 255.0 - self.mean_frame
        with bf16_on_cuda(x):
            if x.is_cuda:
                x = x.contiguous(memory_format=torch.channels_last)
            return torch.relu(self.stages(x))

    def phi(self, m):
        """M [B, 32, 16, 16] or [B, 8192] -> phi [B, 512] float32."""
        x = m.flatten(1)
        if not x.is_cuda:
            x = x.float()
        with bf16_on_cuda(x):
            y = self.fc(x)
        return self.ln(y.float())

    def forward(self, images):
        """uint8 [B, 128, 128, 3] -> phi [B, 512]."""
        return self.phi(self.map(images))
