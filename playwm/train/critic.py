"""Stage 6: the critic, a steps-to-goal value on [map(s), map(g)].

Maps of every frame of play 0-1999 and practice rounds 1-9 (episodes 0-849), through the planner path, are put on a
per-channel uint8 grid (step = the channel's max over all frames / 255) and held in GPU memory (15.9 GB at full size);
the critic applies the same grid to any map it reads. Per-channel mean / sd for its input standardization come from
play episodes 0-1899. Training is playwm.train.value's TD recipe: hindsight goals only (20 / 50 / 30), half of every
batch from play episodes 0-1899 and half from the practice episodes, tau 0.5, clipped targets, gamma 0.99, batch 1024,
300k steps, seed 77.

    python -m playwm.train.critic --play play.pt --out runs/ --device cuda
"""
from __future__ import annotations

import argparse
import os

import torch

from playwm.critic import Critic
from playwm.train import data as D
from playwm.train.value import N_TRAIN, GoalSampler, critic_twins, train_td

STEPS, BATCH, SEED = 300_000, 1024, 77
ATT_N = 850


@torch.no_grad()
def map_grid(enc, P, Q, n_train, device):
    """One pass over the maps -> play's per-channel mean / sd (episodes 0..n_train-1) and the uint8 step qscale."""
    s1 = torch.zeros(32, dtype=torch.float64, device=device)
    s2, mx, n = s1.clone(), torch.zeros(32, device=device), 0
    for e0, e1, M in D.episode_maps(enc, P, Q, device):
        x = M.float().view(-1, 32, 256)
        mx = torch.maximum(mx, x.amax((0, 2)))
        pe = min(e1, n_train)
        if pe > e0:
            xp = x[:(pe - e0) * D.FRAMES]
            s1 += xp.sum((0, 2)).double()
            s2 += xp.pow(2).sum((0, 2)).double()
            n += xp.shape[0] * 256
    mean = (s1 / n).float()
    sd = ((s2 / n).float() - mean ** 2).clamp_min(0).sqrt() + 1e-6
    return mean, sd, (mx / 255.0).clamp_min(1e-8)


@torch.no_grad()
def uint8_maps(enc, P, Q, qscale, device):
    u = torch.empty(P.shape[0] * D.FRAMES, 8192, dtype=torch.uint8, device=device)
    sc = qscale.to(device).repeat_interleave(256)
    for e0, e1, M in D.episode_maps(enc, P, Q, device):
        u[e0 * D.FRAMES:e1 * D.FRAMES] = (M.flatten(1).float() / sc).round().clamp(0, 255).to(torch.uint8)
    return u


def train(u8, mean, sd, qscale, n_play, out_dir, steps=STEPS, batch=BATCH, seed=SEED, device="cuda"):
    """u8: uint8 maps [E * 201, 8192] on device, play episodes first (n_play), then practice. Writes critic.pt."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    E = u8.shape[0] // D.FRAMES
    feat = u8.view(E, D.FRAMES, -1)
    sc = qscale.float().to(dev).repeat_interleave(256)
    sampler = GoalSampler(min(N_TRAIN, n_play), D.FRAMES, dev, seed).add_source(E - n_play, n_play, 0.5)
    net = Critic(64, 512, 4, 0.99)
    net.mean.copy_(mean)
    net.sd.copy_(sd)
    net.qscale.copy_(qscale)
    net.to(dev)
    cfg = {"channels": 64, "hidden": 512, "pool": 4, "gamma": 0.99}
    path = os.path.join(out_dir, "critic.pt")

    def save(n, step):
        D.save_part(path if step == steps else os.path.join(out_dir, f"critic_{step // 1000}k.pt"), cfg,
                    n.state_dict(), step=step)

    train_td(net, critic_twins, lambda e, f: feat[e, f].float() * sc, sampler, steps, batch, dev, out_dir, "critic",
             ckpts=(100_000, 200_000), save=save)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True)
    ap.add_argument("--out", required=True, help="the run directory (reads encoder.pt, practice/)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--att-n", type=int, default=ATT_N, help="practice episodes per round (tests: fewer)")
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    play = D.load_play(a.play, a.n_episodes or None)
    enc = D.load_encoder(os.path.join(a.out, "encoder.pt"), a.device)
    P, Q, _ = D.map_episodes(play, os.path.join(a.out, "practice"), a.att_n, with_phi=False)
    n_play = min(D.N_PLAY, play["action"].shape[0])
    mean, sd, qscale = map_grid(enc, P, Q, min(N_TRAIN, n_play), a.device)
    u8 = uint8_maps(enc, P, Q, qscale, a.device)
    train(u8, mean, sd, qscale, n_play, a.out, a.steps, a.batch, a.seed, a.device)


if __name__ == "__main__":
    main()
