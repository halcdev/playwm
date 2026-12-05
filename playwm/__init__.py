"""PlayWM: a JEPA-style world model for Push-T Pro that plans with a learned critic.

    import playwm
    model = playwm.load("cuda")                       # encoder, world model, critic, proposer (float32 weights)
    M, phi = model.encode(images)                     # uint8 [B, 224, 224, 3] -> maps [B, 32, 16, 16], phi [B, 512]
    M_next = model.predict(M_prev, M, action)         # action [B, 2] in [-1, 1]
    steps = model.cost(M_next, M_goal)                # predicted steps from M_next to M_goal
    planner = model.planner(n_envs=B)                 # reset(goal_images) / act(images), as jepa_dojo's grader calls it
"""
from __future__ import annotations

import os

import torch
from torch import nn

from .critic import Critic
from .encoder import Encoder, shrink
from .planner import Planner
from .proposer import Proposer
from .world import WorldModel

__version__ = "0.1.0"
__all__ = ["PlayWM", "Planner", "load", "Encoder", "WorldModel", "Critic", "Proposer", "shrink", "__version__"]

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
PARTS = {"encoder": Encoder, "world": WorldModel, "critic": Critic, "proposer": Proposer}


class PlayWM(nn.Module):
    def __init__(self, encoder, world, critic, proposer):
        super().__init__()
        self.encoder, self.world, self.critic, self.proposer = encoder, world, critic, proposer

    @torch.no_grad()
    def encode(self, images):
        """uint8 [B, H, W, 3] (224 px from the grader, or 128 px) -> (map [B, 32, 16, 16], phi [B, 512])."""
        images = images.to(self.encoder.mean_frame.device)
        if images.shape[1] != 128:
            images = shrink(images)
        M = self.encoder.map(images)
        return M, self.encoder.phi(M)

    @torch.no_grad()
    def predict(self, prev_map, cur_map, action):
        return self.world(prev_map, cur_map, action)

    @torch.no_grad()
    def cost(self, state_map, goal_map):
        return self.critic(state_map, goal_map)

    @torch.no_grad()
    def propose(self, prev_phi, cur_phi, goal_phi):
        return self.proposer(prev_phi, cur_phi, goal_phi)

    def planner(self, n_envs, **kw):
        """kw: N (1024), sigma (0.3), horizon (10), exec_steps (10), seed ("bed2"), task_chunk (50)."""
        return Planner(self, n_envs, **kw)


def load(device="cuda", weights_dir=None) -> PlayWM:
    weights_dir = weights_dir or WEIGHTS
    parts = {}
    for name, cls in PARTS.items():
        blob = torch.load(os.path.join(weights_dir, f"{name}.pt"), map_location="cpu", weights_only=True)
        m = cls(**blob["config"])
        m.load_state_dict(blob["state"])
        parts[name] = m
    model = PlayWM(**parts).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
