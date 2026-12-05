"""The proposer: a goal-conditioned policy on phi that suggests the next action.

    action = tanh(MLP([phi_prev, phi_cur, phi_goal]))     3 x 512 -> 512 -> 512 -> 512 -> 2, GELU

The planner adds noise to its proposals to make a pool of candidate action sequences.
"""
from __future__ import annotations

import torch
from torch import nn


class Proposer(nn.Module):
    def __init__(self, hidden=512, layers=3, dim=512):
        super().__init__()
        mods, x = [], 3 * dim
        for _ in range(layers):
            mods += [nn.Linear(x, hidden), nn.GELU()]
            x = hidden
        mods += [nn.Linear(x, 2)]
        self.net = nn.Sequential(*mods)

    def forward(self, prev_phi, cur_phi, goal_phi):
        """phi [B, 512] each -> action [B, 2] in [-1, 1]."""
        return torch.tanh(self.net(torch.cat([prev_phi, cur_phi, goal_phi], -1)))
