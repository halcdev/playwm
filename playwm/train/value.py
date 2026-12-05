"""Goal-conditioned value learning shared by the stages (GCIVL, OGBench's monolithic expectile goal critic).

A value V(s, g) counts steps to the goal: reward -1 per step, 0 once g is reached, gamma 0.99, so
V = -(1 - gamma^d) / (1 - gamma) and d = log(1 + (1 - gamma) V) / log(gamma). Two independent twins V_1, V_2 are trained
with expectile TD against an EMA target (rate 0.005); the TD target is clipped to the value's range [-1 / (1 - gamma), 0].

Goals are hindsight only: for each transition (s, s') of an episode, 20% g = s, 50% a geometric future frame of the
same episode (p = 1 - gamma), 30% a uniform frame of a training episode. With a second source (practice attempts), a
fixed share of every batch comes from it, with the same goal mix inside it. The task's commanded goal and its success
flag are never read.
"""
from __future__ import annotations

import copy
import math
import os

import torch
from torch import nn

GAMMA = 0.99
TAU = 0.5
LR = 3e-4
EMA = 0.005
N_TRAIN = 1900  # play episodes 0-1899 train; 1900-1999 are held out
P_CUR, P_TRAJ = 0.2, 0.5  # goal mix: 20% g = s, 50% future frame, 30% random frame


def make_mlp(in_dim, hidden=512):
    layers, d = [], in_dim
    for _ in range(3):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.LayerNorm(hidden, eps=1e-6)]
        d = hidden
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def steps_to_goal(v, gamma=GAMMA):
    x = (1.0 + (1.0 - gamma) * v).clamp(1e-6, 1.0)
    return torch.log(x) / math.log(gamma) + 0.0  # + 0.0 turns -0.0 into 0.0


class MLPValue(nn.Module):
    """Twin MLPs on [s, g]. Used on phi by every stage but the critic."""

    def __init__(self, dim=512, hidden=512, gamma=GAMMA):
        super().__init__()
        self.dim, self.hidden, self.gamma = int(dim), int(hidden), float(gamma)
        self.v1 = make_mlp(2 * self.dim, hidden)
        self.v2 = make_mlp(2 * self.dim, hidden)

    def config(self):
        return {"dim": self.dim, "hidden": self.hidden, "gamma": self.gamma}

    def twins(self, s, g):
        x = torch.cat([s, g], -1)
        return self.v1(x).squeeze(-1), self.v2(x).squeeze(-1)

    def distance(self, s, g):
        s, g = torch.broadcast_tensors(s, g)
        v1, v2 = self.twins(s, g)
        return steps_to_goal(0.5 * (v1 + v2), self.gamma)


def critic_twins(critic, s, g):
    """playwm.critic.Critic's two twins on raw maps -> (V_1, V_2) [B] float32."""
    from playwm.encoder import bf16_on_cuda
    z = critic.prep(s, g)
    with bf16_on_cuda(z):
        return critic.t1(z).float().squeeze(-1), critic.t2(z).float().squeeze(-1)


def value_loss(v1, v2, nv1, nv2, v1_t, v2_t, r, m, gamma=GAMMA, tau=TAU):
    """Double-V expectile TD. q_i = r + gamma m V_i'(s', g); adv = r + gamma m min_i V_i'(s', g) - mean_i V_i'(s, g);
    loss = sum_i mean[w (q_i - V_i(s, g))^2], w = tau if adv >= 0 else 1 - tau (V' = the EMA target)."""
    q1 = r + gamma * m * nv1
    q2 = r + gamma * m * nv2
    adv = r + gamma * m * torch.min(nv1, nv2) - 0.5 * (v1_t + v2_t)
    w = torch.where(adv >= 0, tau, 1.0 - tau)
    return (w * (q1 - v1).pow(2)).mean() + (w * (q2 - v2).pow(2)).mean()


def ema_copy(net):
    target = copy.deepcopy(net)
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    return target


@torch.no_grad()
def ema_update(net, target, rate=EMA):
    for p, t in zip(net.parameters(), target.parameters()):
        t.lerp_(p, rate)


def transitions(n_ep, n_frames, device):
    """Every consecutive pair (s, s') of episodes 0..n_ep-1 -> episode, frame_s, frame_s' (long, on device)."""
    ep = torch.arange(n_ep).repeat_interleave(n_frames - 1)
    fs = torch.arange(n_frames - 1).repeat(n_ep)
    return ep.to(device), fs.to(device), (fs + 1).to(device)


class GoalSampler:
    """Batches of (s, s', g) indices into an [episodes, frames] table, all on `device` with its own generator.

    Episodes 0..n_train-1 are the main source. add_source() adds a second source (rows offset..offset+n_ep-1 of the
    same table) that takes the last round(batch * share) rows of every batch."""

    def __init__(self, n_train, n_frames, device, seed, gamma=GAMMA):
        self.n_train, self.n_frames, self.device = int(n_train), int(n_frames), device
        self.ep, self.fs, self.fsp = transitions(self.n_train, self.n_frames, device)
        self.n = int(self.ep.numel())
        self.g = torch.Generator(device=device).manual_seed(int(seed))
        self.log_gamma = math.log(gamma)
        self.src2 = None

    def add_source(self, n_ep, offset, share):
        ep, fs, fsp = transitions(int(n_ep), self.n_frames, self.device)
        self.src2 = {"n_ep": int(n_ep), "off": int(offset), "share": float(share), "ep": ep + int(offset), "fs": fs,
                     "fsp": fsp, "n": int(ep.numel())}
        return self

    def _future(self, batch):
        """k >= 1 with P(k) = gamma^(k-1) (1 - gamma)."""
        u = torch.rand(batch, generator=self.g, device=self.device).clamp_min(1e-12)
        return (torch.log(u) / self.log_gamma).floor().long() + 1

    def sample(self, batch):
        dev, g = self.device, self.g
        if self.src2 is None:
            i = torch.randint(0, self.n, (batch,), generator=g, device=dev)
            ep_s, f_s, f_sp = self.ep[i], self.fs[i], self.fsp[i]
            u = torch.rand(batch, generator=g, device=dev)
            kind = torch.where(u < P_CUR, 0, torch.where(u < P_CUR + P_TRAJ, 1, 2))
            f_traj = (f_s + self._future(batch)).clamp(max=self.n_frames - 1)
            ep_r = torch.randint(0, self.n_train, (batch,), generator=g, device=dev)
        else:
            S = self.src2
            b2 = int(round(batch * S["share"]))
            i1 = torch.randint(0, self.n, (batch - b2,), generator=g, device=dev)
            i2 = torch.randint(0, S["n"], (b2,), generator=g, device=dev)
            ep_s = torch.cat([self.ep[i1], S["ep"][i2]])
            f_s = torch.cat([self.fs[i1], S["fs"][i2]])
            f_sp = torch.cat([self.fsp[i1], S["fsp"][i2]])
            second = torch.arange(batch, device=dev) >= batch - b2
            u = torch.rand(batch, generator=g, device=dev)
            kind = torch.where(u < P_CUR, 0, torch.where(u < P_CUR + P_TRAJ, 1, 2))
            f_traj = (f_s + self._future(batch)).clamp(max=self.n_frames - 1)
            ep_r = torch.where(second, S["off"] + torch.randint(0, S["n_ep"], (batch,), generator=g, device=dev),
                               torch.randint(0, self.n_train, (batch,), generator=g, device=dev))
        f_r = torch.randint(0, self.n_frames, (batch,), generator=g, device=dev)
        if self.src2 is not None:
            # The original sampler also drew commanded-goal rows here (share 0 in every run behind the shipped
            # weights); the three draws are kept, unused, so the random stream and therefore every batch match it.
            torch.rand(batch, generator=g, device=dev)
            torch.randint(0, self.src2["n_ep"], (batch,), generator=g, device=dev)
            torch.rand(batch, generator=g, device=dev)
        ep_g = torch.where(kind == 2, ep_r, ep_s)
        f_g = torch.where(kind == 0, f_s, torch.where(kind == 1, f_traj, f_r))
        reached = (ep_g == ep_s) & (f_g == f_s)
        return {"ep_s": ep_s, "f_s": f_s, "f_sp": f_sp, "ep_g": ep_g, "f_g": f_g,
                "r": torch.where(reached, 0.0, -1.0), "m": (~reached).float()}


def train_td(net, twins, gather, sampler, steps, batch, device, out_dir, name, ckpts=(), save=None, init=None,
             tau=TAU, gamma=GAMMA, lr=LR, log_every=50_000, resume=True, graph=True):
    """TD-train `net` (twins(net, s, g) -> (V_1, V_2)) on batches gather(ep, frame) -> features, drawn by `sampler`.

    init: {"net": state, "target": state} to start from (fresh Adam). ckpts: steps at which save(net, step) is called
    (and at the end). A resume file <out_dir>/<name>_resume.pt is written every log_every steps. On CUDA the step is
    captured once as a CUDA graph and replayed (after 3 eager warm-up steps). Returns (net, target)."""
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    target = ema_copy(net)
    if init is not None:
        net.load_state_dict(init["net"])
        target.load_state_dict(init["target"])
    opt = torch.optim.Adam(net.parameters(), lr=lr, capturable=cuda)
    rpath = os.path.join(out_dir, f"{name}_resume.pt")
    step = 0
    if resume and os.path.isfile(rpath):
        rb = torch.load(rpath, map_location=dev, weights_only=False)
        net.load_state_dict(rb["net"])
        target.load_state_dict(rb["target"])
        opt.load_state_dict(rb["opt"])
        sampler.g.set_state(rb["gen"].cpu())
        step = int(rb["step"])
        print(f"{name}: resumed at step {step}", flush=True)
    lo = -1.0 / (1.0 - gamma)

    b0 = sampler.sample(batch)  # static buffers for the CUDA graph (this draw is part of the original random stream too)
    st = {"s": gather(b0["ep_s"], b0["f_s"]).clone(), "sp": gather(b0["ep_s"], b0["f_sp"]).clone(),
          "g": gather(b0["ep_g"], b0["f_g"]).clone(), "r": b0["r"].clone(), "m": b0["m"].clone()}
    loss_buf = torch.zeros((), device=dev)

    def fill(b):
        st["s"].copy_(gather(b["ep_s"], b["f_s"]))
        st["sp"].copy_(gather(b["ep_s"], b["f_sp"]))
        st["g"].copy_(gather(b["ep_g"], b["f_g"]))
        st["r"].copy_(b["r"])
        st["m"].copy_(b["m"])

    def body():
        opt.zero_grad(set_to_none=False)
        n = st["s"].shape[0]
        v1, v2 = twins(net, st["s"], st["g"])
        with torch.no_grad():
            t1, t2 = twins(target, torch.cat([st["s"], st["sp"]]), torch.cat([st["g"], st["g"]]))
            v1_t, v2_t = t1[:n], t2[:n]
            nv1, nv2 = t1[n:].clamp(lo, 0.0), t2[n:].clamp(lo, 0.0)
        loss = value_loss(v1, v2, nv1, nv2, v1_t, v2_t, st["r"], st["m"], gamma, tau)
        loss_buf.copy_(loss.detach())
        loss.backward()
        opt.step()
        ema_update(net, target)

    net.train()
    g_obj = None
    if cuda and graph:
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                fill(sampler.sample(batch))
                body()
                step += 1
        torch.cuda.current_stream().wait_stream(s_)
        torch.cuda.synchronize()
        g_obj = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(g_obj):
            body()
    ckpts = set(int(c) for c in ckpts)
    while step < steps:
        fill(sampler.sample(batch))
        g_obj.replay() if g_obj is not None else body()
        step += 1
        if step % 1000 == 0 or step == steps:
            loss = float(loss_buf)
            if not math.isfinite(loss):
                raise SystemExit(f"{name}: non-finite loss at step {step}")
            if step % 10_000 == 0 or step == steps:
                print(f"{name}: step {step} loss {loss:.5f}", flush=True)
        if save is not None and (step in ckpts or step == steps):
            save(net, step)
        if step % log_every == 0 or step == steps:
            tmp = rpath + f".tmp{os.getpid()}"
            torch.save({"net": net.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(),
                        "gen": sampler.g.get_state(), "step": step}, tmp)
            os.replace(tmp, rpath)
    return net, target
