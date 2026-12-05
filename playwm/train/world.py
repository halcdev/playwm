"""Stage 5: the world model, which predicts the encoder's next feature map from the last two and the action.

State M = relu(encoder stages) [32, 16, 16] of every frame of play 0-1999 and of practice rounds 1-9 (episodes 0-849),
through the planner path, held in GPU memory as bf16 (31.8 GB at full size). Each batch row is a 10-step window
(t <= 190): half from play episodes 0-1899, a quarter from all practice rounds, a quarter from rounds 8-9 (the latest
practice); each row's window is unrolled 10 steps from (M_{t-1}, M_t) (M_{-1} = M_0) on the played actions.

Loss per step: mean ((M_hat - M) / sd_M)^2 + w mean ((phi_hat - phi) / sd_phi)^2, phi_hat = encoder.phi(M_hat) (the
frozen encoder's fc + LayerNorm, gradients through it). sd_M: play's per-channel map sd; sd_phi: play's per-dim one-step
phi change sd; w = the ratio of the two terms on the first batch. phi targets: play's training-path phi table (stage 2)
and the practice attempts' own phi rounded to fp16, as the original run stored them. The network starts as an exact copy
(last conv zero). Adam 3e-4, batch 1024, 48 channels, seed 0.

The shipped world model is step 54,000 of a run planned for 80,000 that was stopped by hand (the learning rate is
constant, so --steps 54000 reproduces that schedule; it ran in three resumed legs on A40s).

    python -m playwm.train.world --play play.pt --out runs/ --device cuda
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch

from playwm.train import data as D
from playwm.world import WorldModel

K = 10
STEPS, BATCH, CHANNELS = 54_000, 1024, 48
ATT_N = 850  # practice episodes per round in the world model's data


def delta_sd(phi, n):
    d = (phi[:n, 1:] - phi[:n, :-1]).reshape(-1, phi.shape[-1])
    return d.double().std(0).float() + 1e-6


@torch.no_grad()
def map_stats(cache, n_play_eps, step=7):
    """Per-channel mean / sd of M and sd of the one-step change over play episodes 0..n-1 (every 7th frame pair)."""
    C = cache.shape[1] // 256
    s = torch.zeros(C, dtype=torch.float64, device=cache.device)
    s2, d2, n, nd = s.clone(), s.clone(), 0, 0
    for e0 in range(0, n_play_eps, 100):
        e1 = min(n_play_eps, e0 + 100)
        fr = (torch.arange(e0, e1, device=cache.device)[:, None] * D.FRAMES
              + torch.arange(0, D.FRAMES - 1, step, device=cache.device)[None]).flatten()
        a = cache[fr].float().view(-1, C, 256)
        b = cache[fr + 1].float().view(-1, C, 256)
        s += a.sum((0, 2)).double()
        s2 += a.pow(2).sum((0, 2)).double()
        d2 += (b - a).pow(2).sum((0, 2)).double()
        n += a.shape[0] * a.shape[2]
        nd += a.shape[0] * a.shape[2]
    mean = s / n
    sd = (s2 / n - mean ** 2).clamp_min(0).sqrt()
    return mean.float(), sd.float() + 1e-6, (d2 / nd).sqrt().float() + 1e-6


def build_cache(enc, P, Q, device):
    """bf16 maps [E * 201, 8192] on device."""
    cache = torch.empty(P.shape[0] * D.FRAMES, 8192, dtype=torch.bfloat16, device=device)
    for e0, e1, M in D.episode_maps(enc, P, Q, device):
        cache[e0 * D.FRAMES:e1 * D.FRAMES] = M.flatten(1).to(torch.bfloat16)
    return cache


def train(enc, cache, sources, out_dir, steps=STEPS, batch=BATCH, seed=0, device="cuda", channels=CHANNELS,
          save_every=500, on_step=None):
    """cache: bf16 maps [E * 201, 8192] on device. sources: [(phi [n, 201, 512], actions [n, 200, 2], first cache
    episode, n_episodes to draw from)] for play, all practice, latest practice. Writes <out_dir>/world.pt."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    srcs = [(phi.to(dev), A.float().to(dev), int(off), int(hi)) for phi, A, off, hi in sources]
    play_phi = srcs[0][0]
    n_stat = min(1900, play_phi.shape[0])
    s3 = int(round(batch * 0.25))
    rows = [batch - 2 * s3, s3, s3]
    sd_phi = delta_sd(play_phi, n_stat).to(dev)
    mean, sd, dsd = map_stats(cache, n_stat)
    torch.manual_seed(seed)
    model = WorldModel(channels, 4)
    torch.nn.init.zeros_(model.out.weight)  # starts as an exact copy: M_next = M_cur
    torch.nn.init.zeros_(model.out.bias)
    model.mean.copy_(mean.view(1, -1, 1, 1))
    model.sd.copy_(sd.view(1, -1, 1, 1))
    model.dsd.copy_(dsd.view(1, -1, 1, 1))
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rpath = os.path.join(out_dir, "world_resume.pt")
    w, start = None, 0
    if os.path.isfile(rpath):
        rb = torch.load(rpath, map_location=dev, weights_only=False)
        model.load_state_dict(rb["model"])
        opt.load_state_dict(rb["opt"])
        gen.set_state(rb["gen"].cpu())
        start, w = int(rb["step"]), float(rb["w"])
        print(f"world: resumed at step {start}", flush=True)
    ar = torch.arange(-1, K + 1, device=dev)
    model.train()
    t0 = time.perf_counter()
    for it in range(start, steps):
        Ms, acs, phs = [], [], []
        for (phi, A, off, hi), n in zip(srcs, rows):
            e = torch.randint(0, hi, (n,), generator=gen, device=dev)
            t = torch.randint(0, A.shape[1] - K + 1, (n,), generator=gen, device=dev)
            idx = t[:, None] + torch.arange(K, device=dev)[None]
            acs.append(A[e[:, None], idx])
            phs.append(phi[e[:, None], idx + 1].float())
            Ms.append(cache[(off + e)[:, None] * D.FRAMES + (t[:, None] + ar[None]).clamp(min=0)])  # t-1 .. t+10
        M = torch.cat(Ms).view(-1, K + 2, 32, 16, 16)
        Mt, ac, ph = M[:, 2:], torch.cat(acs), torch.cat(phs)
        prev, cur, out = M[:, 0], M[:, 1], []
        for k in range(K):
            nxt = model(prev, cur, ac[:, k])
            out.append(nxt)
            prev, cur = cur, nxt
        pr = torch.stack(out, 1)
        l_map = ((pr - Mt.float()) / model.sd[:, None]).pow(2).mean()
        phat = enc.phi(pr.flatten(0, 1)).view(*pr.shape[:2], -1)
        l_phi = ((phat - ph) / sd_phi).pow(2).mean()
        if w is None:  # step 0 of a fresh run: both terms start equal
            w = float(l_map.detach() / l_phi.detach())
        loss = l_map + w * l_phi
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        s1 = it + 1
        if on_step is not None:
            on_step(s1, loss)
        if s1 % save_every == 0 or s1 == steps:
            lm, lp = float(l_map.detach()), float(l_phi.detach())
            if not (math.isfinite(lm) and math.isfinite(lp)):
                raise SystemExit(f"world: non-finite loss at step {s1}")
            print(f"world: step {s1} l_map {lm:.5f} l_phi {lp:.5f} {time.perf_counter() - t0:.0f} s", flush=True)
            tmp = rpath + f".tmp{os.getpid()}"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": gen.get_state(), "step": s1,
                        "w": w}, tmp)
            os.replace(tmp, rpath)
    D.save_part(os.path.join(out_dir, "world.pt"), {"channels": channels, "blocks": 4}, model.state_dict(), step=steps)
    return model


def prepare(play, out_dir, device, att_n=ATT_N):
    """-> (encoder, cache, sources) for train(), from the play data and the run directory's earlier stages."""
    enc = D.load_encoder(os.path.join(out_dir, "encoder.pt"), device)
    P, Q, att = D.map_episodes(play, os.path.join(out_dir, "practice"), att_n)
    n_play = min(D.N_PLAY, play["action"].shape[0])
    cache = build_cache(enc, P, Q, device)
    play_phi = D.play_phi(enc, play, device, os.path.join(out_dir, "phi_play.pt")).float()
    att_phi = att["phi"].half()  # the original run stored the attempts' phi in fp16
    n_att = att_phi.shape[0]
    latest = slice(7 * att_n, 9 * att_n)  # rounds 8 and 9
    sources = [(play_phi[:n_play], play["action"][:n_play], 0, min(1900, n_play)),
               (att_phi, att["action"], n_play, n_att),
               (att_phi[latest], att["action"][latest], n_play + 7 * att_n, 2 * att_n)]
    return enc, cache, sources


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True)
    ap.add_argument("--out", required=True, help="the run directory (reads encoder.pt, practice/)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--att-n", type=int, default=ATT_N, help="practice episodes per round (tests: fewer)")
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    play = D.load_play(a.play, a.n_episodes or None)
    enc, cache, sources = prepare(play, a.out, a.device, a.att_n)
    train(enc, cache, sources, a.out, a.steps, a.batch, a.seed, a.device)


if __name__ == "__main__":
    main()
