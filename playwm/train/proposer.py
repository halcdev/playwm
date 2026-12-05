"""Stage 3: the proposer, a goal-conditioned policy on phi trained by advantage-weighted regression on play.

Each sample is a play transition (e, t) with a hindsight goal k ~ U{1..min(50, 200 - t)} steps ahead. The input is
[phi_{t-1}, phi_t, phi_{t+k}] (phi_{-1} = phi_0), the target the played action a_t. The weight is
w = min(exp(beta * adv), 100) / batch mean, with adv = d(phi_t, g) - d(phi_{t+1}, g) the stage-2 value's step count
(progress toward the goal). Loss = mean_i w_i * mean((pi(x_i) - a_i)^2). 100k steps, batch 1024, beta 10, seed 0.

    python -m playwm.train.proposer --play play.pt --out runs/ --device cuda
"""
from __future__ import annotations

import argparse
import math
import os

import torch

from playwm.proposer import Proposer
from playwm.train import data as D
from playwm.train.phi_value import load_value

K_MAX, W_CLIP = 50, 100.0
STEPS, BATCH, BETA = 100_000, 1024, 10.0


def sample(phi, A, ep_lo, ep_hi, B, g):
    dev = phi.device
    L = A.shape[1]
    e = torch.randint(ep_lo, ep_hi, (B,), generator=g, device=dev)
    t = torch.randint(0, L, (B,), generator=g, device=dev)
    kmax = torch.clamp(L - t, max=K_MAX)
    k = (torch.rand(B, generator=g, device=dev) * kmax).long().clamp(max=kmax - 1) + 1
    goal = phi[e, t + k]
    return {"prev": phi[e, (t - 1).clamp(min=0)], "cur": phi[e, t], "nxt": phi[e, t + 1], "goal": goal, "a": A[e, t]}


def awr_weights(adv, beta):
    x = beta * adv
    raw = torch.exp(x.clamp(max=math.log(W_CLIP)))
    return raw / raw.mean()


def train(phi, actions, value, out_dir, steps=STEPS, batch=BATCH, beta=BETA, seed=0, device="cuda", n_train=1900,
          on_step=None):
    """phi [E, 201, 512], actions [E, 200, 2], value: the stage-2 MLPValue. Writes <out_dir>/proposer.pt."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    phi = phi.float().to(dev)
    A = actions.float()[:phi.shape[0]].to(dev)
    n_train = min(n_train, phi.shape[0] - 1)
    torch.manual_seed(seed)
    net = Proposer().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    g = torch.Generator(device=dev).manual_seed(seed)
    for step in range(1, steps + 1):
        b = sample(phi, A, 0, n_train, batch, g)
        with torch.no_grad():
            d = value.distance(torch.cat([b["cur"], b["nxt"]]), torch.cat([b["goal"], b["goal"]]))
            w = awr_weights(d[:batch] - d[batch:], beta)
        loss = (w * (net(b["prev"], b["cur"], b["goal"]) - b["a"]).pow(2).mean(-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if on_step is not None:
            on_step(step, loss)
        if step % 1000 == 0 or step == steps:
            if not math.isfinite(float(loss.detach())):
                raise SystemExit(f"proposer: non-finite loss at step {step}")
            print(f"proposer: step {step} loss {float(loss.detach()):.5f}", flush=True)
    D.save_part(os.path.join(out_dir, "proposer.pt"), {"hidden": 512, "layers": 3, "dim": 512}, net.state_dict(),
                step=steps)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True)
    ap.add_argument("--out", required=True, help="the run directory (reads encoder.pt, value_phi.pt)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    play = D.load_play(a.play, a.n_episodes or None)
    enc = D.load_encoder(os.path.join(a.out, "encoder.pt"), a.device)
    phi = D.play_phi(enc, play, a.device, os.path.join(a.out, "phi_play.pt"))
    value, _ = load_value(os.path.join(a.out, "value_phi.pt"), a.device)
    train(phi, play["action"], value, a.out, a.steps, a.batch, a.beta, a.seed, a.device)


if __name__ == "__main__":
    main()
