"""Stage 2: a steps-to-goal value on the frozen encoder's phi.

phi of every play frame is computed once with the stage-1 encoder (training path; cached as <out>/phi_play.pt and
reused by later stages), then fresh twin MLPs on [phi(s), phi(g)] are TD-trained on it (playwm.train.value): 1M steps,
batch 1024, seed 1. Stage 1's own value is not used. The result prices the proposer's training (stage 3) and the
practice collectors (stage 4); it is not part of the shipped model.

Output <out>/value_phi.pt: {"config", "state", "target"} (the target too: practice starts a value from both).

    python -m playwm.train.phi_value --play play.pt --out runs/ --device cuda
"""
from __future__ import annotations

import argparse
import os

import torch

from playwm.train import data as D
from playwm.train.value import N_TRAIN, GoalSampler, MLPValue, train_td

STEPS, BATCH = 1_000_000, 1024


def save_value(path, net, target, step):
    D.save_part(path, net.config(), net.state_dict(), target={k: v.detach().cpu().clone()
                                                               for k, v in target.state_dict().items()}, step=step)


def load_value(path, device):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    net = MLPValue(**blob["config"])
    net.load_state_dict(blob["state"])
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, blob


def train(phi, out_dir, steps=STEPS, batch=BATCH, seed=1, device="cuda", n_train=N_TRAIN):
    """phi [E, 201, 512] (CPU or device). Writes <out_dir>/value_phi.pt."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    feat = phi.float().to(dev)
    n_train = min(n_train, feat.shape[0])
    sampler = GoalSampler(n_train, feat.shape[1], dev, seed)
    net = MLPValue(feat.shape[-1]).to(dev)
    path = os.path.join(out_dir, "value_phi.pt")
    net, target = train_td(net, MLPValue.twins, lambda e, f: feat[e, f], sampler, steps, batch, dev, out_dir,
                           "value_phi")
    save_value(path, net, target, steps)
    return net, target


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True)
    ap.add_argument("--out", required=True, help="the run directory (reads encoder.pt)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    enc = D.load_encoder(os.path.join(a.out, "encoder.pt"), a.device)
    phi = D.play_phi(enc, D.load_play(a.play, a.n_episodes or None), a.device, os.path.join(a.out, "phi_play.pt"))
    train(phi, a.out, a.steps, a.batch, a.seed, a.device)


if __name__ == "__main__":
    main()
