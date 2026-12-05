"""Training data: the play data set, frames rendered on the fly from states, and the feature tables built from them.

Play is jepa_dojo's Push-T Pro play set (2,000 episodes x 200 steps, 201 frames each), made with
    python -m jepa_dojo.pusht_pro.play --out play.pt
Episodes 0-1899 train every stage; 1900-1999 are held out.

Two render paths:
  - the training path (encoder, phi table): 128 px frames rendered straight from 6-D state features
    (pusher xy / 512, block xy / 512, cos theta, sin theta), decoded on the device;
  - the planner path (practice, world model, critic): 224 px frames, as the grader gives them, shrunk to 128 px.
On CUDA frames come from jepa_dojo's Warp renderer; elsewhere from its torch renderer (the same images up to a rare
1-level rounding difference), which is only meant for tests.
"""
from __future__ import annotations

import os

import torch

from playwm.encoder import shrink

TABLE = 512.0
FRAMES = 201
N_PLAY = 2000

_RENDERERS = {}


def load_play(path, n_episodes=None):
    """-> {"pusher_pos" [E, 201, 2], "pusher_vel", "block_pose" [E, 201, 3], "action" [E, 200, 2]} float32 (CPU)."""
    a = torch.load(path, map_location="cpu", weights_only=False)["arrays"]
    n = n_episodes or a["action"].shape[0]
    return {k: a[k][:n].float() for k in ("pusher_pos", "pusher_vel", "block_pose", "action")}


def renderer(size, device):
    key = (int(size), str(device))
    if key not in _RENDERERS:
        if torch.device(device).type == "cuda":
            from jepa_dojo.pusht_pro.render_fast import FastRenderer
            _RENDERERS[key] = FastRenderer(int(size), device=str(device))
        else:
            from jepa_dojo.pusht_pro.render import Renderer
            _RENDERERS[key] = Renderer(int(size), device=str(device))
    return _RENDERERS[key]


def state_feat(pusher, block):
    """[..., 2], [..., 3] -> [..., 6]: pusher xy / 512, block xy / 512, cos theta, sin theta."""
    th = block[..., 2]
    return torch.cat([pusher / TABLE, block[..., :2] / TABLE, th.cos()[..., None], th.sin()[..., None]], -1)


def render_feat(sf, size, device):
    """State features [M, 6] -> uint8 frames [M, size, size, 3] on device (the training path)."""
    sf = sf.reshape(-1, 6).to(device).float()
    th = torch.atan2(sf[:, 5], sf[:, 4])
    return renderer(size, device).render(sf[:, :2] * TABLE, torch.cat([sf[:, 2:4] * TABLE, th[:, None]], -1))


def render_planner(pusher, block, device):
    """States [M, 2], [M, 3] -> uint8 [M, 128, 128, 3]: rendered at 224 px (the grader's size), then shrunk."""
    return shrink(renderer(224, device).render(pusher.to(device).float(), block.to(device).float()))


@torch.no_grad()
def phi_table(encoder, feat, device, chunk=256):
    """phi of every frame through the training path: state features [E, T, 6] -> [E, T, 512] float32 (CPU)."""
    flat = feat.reshape(-1, 6)
    out = [encoder(render_feat(flat[i:i + chunk], 128, device)).float().cpu() for i in range(0, flat.shape[0], chunk)]
    return torch.cat(out).view(*feat.shape[:2], -1)


def play_phi(encoder, play, device, path=None):
    """The play phi table (training path), loaded from `path` if it is there, else computed (and saved to `path`)."""
    if path and os.path.isfile(path):
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)["phi"]
    phi = phi_table(encoder, state_feat(play["pusher_pos"], play["block_pose"]), device)
    if path:
        tmp = path + f".tmp{os.getpid()}"
        torch.save({"phi": phi}, tmp)
        os.replace(tmp, path)
    return phi


@torch.no_grad()
def planner_encode(encoder, pusher, block, device, chunk=2048, want="phi"):
    """Frames through the planner path. pusher [M, 2], block [M, 3] -> phi [M, 512] float32, or with want="map" the
    maps [M, 32, 16, 16] (bf16 on CUDA), on device."""
    out = []
    for i in range(0, pusher.shape[0], chunk):
        M = encoder.map(render_planner(pusher[i:i + chunk], block[i:i + chunk], device))
        out.append(encoder.phi(M).float() if want == "phi" else M)
    return torch.cat(out)


def episode_maps(encoder, pusher, block, device, per=40, chunk=2048):
    """Yields (e0, e1, maps [(e1 - e0) * 201, 32, 16, 16]) through the planner path, `per` episodes at a time."""
    for e0 in range(0, pusher.shape[0], per):
        e1 = min(pusher.shape[0], e0 + per)
        yield e0, e1, planner_encode(encoder, pusher[e0:e1].flatten(0, 1), block[e0:e1].flatten(0, 1), device, chunk,
                                     want="map")


def map_episodes(play, practice_dir, att_n=850, n_play=N_PLAY, with_phi=True):
    """The world model's and the critic's episodes: play 0..n_play-1, then practice rounds 1-9 episodes 0..att_n-1.
    -> (pusher [E, 201, 2], block [E, 201, 3], attempts dict from attempt_rows)."""
    keys = ("pusher_pos", "block_pose", "action") + (("phi",) if with_phi else ())
    att = attempt_rows(practice_dir, n=att_n, keys=keys)
    P = torch.cat([play["pusher_pos"][:n_play], att["pusher_pos"]])
    Q = torch.cat([play["block_pose"][:n_play], att["block_pose"]])
    return P, Q, att


def load_encoder(path, device):
    from playwm.encoder import Encoder
    blob = torch.load(path, map_location="cpu", weights_only=True)
    enc = Encoder(**blob["config"])
    enc.load_state_dict(blob["state"])
    enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def save_part(path, config, state, **extra):
    """The shipped weights' format: {"config": constructor kwargs, "state": state_dict}, float32 CPU tensors."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    blob = {"config": config, "state": {k: v.detach().float().cpu().clone() if v.is_floating_point() else v.cpu().clone()
                                        for k, v in state.items()}, **extra}
    tmp = path + f".tmp{os.getpid()}"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def attempt_rows(practice_dir, rounds=range(1, 10), n=850, keys=("pusher_pos", "block_pose", "action", "phi")):
    """Episodes 0..n-1 of each practice round, concatenated in round order. -> dict of float32 CPU tensors:
    pusher_pos [R n, 201, 2], block_pose [R n, 201, 3], action [R n, 200, 2], phi [R n, 201, 512]."""
    out = {k: [] for k in keys}
    for r in rounds:
        a = torch.load(os.path.join(practice_dir, f"attempts_r{r}.pt"), map_location="cpu", weights_only=False,
                       mmap=True)
        for k in out:
            out[k].append(a[k][:n].float())
    return {k: torch.cat(v) for k, v in out.items()}
