"""Stage 4: practice. Nine rounds of 1,000 attempts x 200 steps at random Push-T Pro tasks, each round collected by a
planner built from what the rounds before it taught.

The attempts are the data: later stages read their frames, actions and phi with hindsight goals only. Which goal an
attempt was aimed at and whether it got there are saved but never read for training. The collectors themselves are
not part of the shipped model; they are rebuilt here because the attempts depend on them.

The collector: every 10 steps, N = 1024 candidate 10-step action
sequences from the proposer (stage 3) plus noise (sigma 0.3, held 5 steps, candidate 0 noise-free, noise seeded by the
block's tag), rolled out in phi by a 5-member MLP ensemble ("phi model": [phi_{t-1}, phi_t, a] -> phi_{t+1}); each
candidate costs the mean over members of a value's step count from its end phi to the goal's phi; the cheapest runs
for 10 steps. Frames go through the planner path (224 px -> 128 px -> encoder). Tasks run in blocks of 300.

The schedule (round r's tasks: jepa_dojo sample_tasks(1000, 3_000_016 + r)):
  phi model   trained on play phi (100k steps), then fine-tuned 30k steps on play + attempts after rounds 1, 2, 3
  rounds 1-3  collected with the phi model as of the round before; cost = the stage-2 value
  cost value  after round 3: the stage-2 value (net and target) TD-trained 300k steps on play + rounds 1-3
  rounds 4-6  phi model of round 3; cost = that value
  cost value  after round 6: the round-3 cost value TD-trained 300k steps on play + rounds 4-6
  rounds 7-9  phi model of round 3; cost = the round-6 value
Fine-tunes and values use episodes 0-899 of each round; values read play's phi through the planner path. Every step
is skipped when its output is on disk, so a cut run continues where it stopped.

    python -m playwm.train.practice --play play.pt --out runs/ --device cuda
    python -m playwm.train.practice --play play.pt --out /tmp/t --device cpu --sim torch --n-att 4 ...   # tiny test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch import nn

from playwm.encoder import shrink
from playwm.planner import HOLD, candidate_noise
from playwm.proposer import Proposer
from playwm.train import data as D
from playwm.train.phi_value import load_value, save_value
from playwm.train.value import N_TRAIN, GoalSampler, MLPValue, train_td

TASK_SEED = {r: 3_000_016 + r for r in range(1, 10)}
K_UNROLL = 10  # the phi model's training unroll
N_TRAIN_ATT = 900  # attempt episodes 0-899 of each round train the phi model and the cost values


# ---------------------------------------------------------------- the phi model

class PhiEnsemble(nn.Module):
    """K MLPs on [phi_{t-1}, phi_t, a] (1026-D) -> phi_{t+1} = phi_t + net(.) * sd, sd = play's per-dim one-step
    change sd (frozen). Held as [K, in, out] weights: one baddbmm per layer for all members."""

    def __init__(self, K=5, hidden=512, layers=3, d=512, sd=None):
        super().__init__()
        self.K, self.d = int(K), int(d)
        self.cfg = {"K": self.K, "hidden": int(hidden), "layers": int(layers), "d": self.d}
        dims = [2 * d + 2] + [hidden] * layers + [d]
        self.W = nn.ParameterList([nn.Parameter(torch.zeros(self.K, a, b)) for a, b in zip(dims[:-1], dims[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(self.K, 1, b)) for b in dims[1:]])
        self.register_buffer("sd", torch.ones(d) if sd is None else torch.as_tensor(sd, dtype=torch.float32).clone())

    @classmethod
    def init_seeds(cls, seeds, sd, hidden=512, layers=3, d=512):
        """Member i = nn.Linear's default init under torch.manual_seed(seeds[i])."""
        ens = cls(len(seeds), hidden, layers, d, sd)
        dims = [2 * d + 2] + [hidden] * layers + [d]
        with torch.no_grad():
            for i, s in enumerate(seeds):
                torch.manual_seed(int(s))
                for j, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
                    L = nn.Linear(a, b)
                    ens.W[j][i].copy_(L.weight.t())
                    ens.b[j][i, 0].copy_(L.bias)
        return ens

    def step(self, prev, cur, a):
        """prev, cur [K, B, d]; a [B, 2] or [K, B, 2] -> next phi [K, B, d]."""
        if a.dim() == 2:
            a = a[None].expand(self.K, *a.shape)
        x = torch.cat([prev, cur, a], -1)
        for j in range(len(self.W)):
            x = torch.baddbmm(self.b[j], x, self.W[j])
            if j < len(self.W) - 1:
                x = F.gelu(x)
        return cur + x * self.sd

    @torch.no_grad()
    def step_chunked(self, prev, cur, a, chunk=1 << 16):
        n = cur.shape[1]
        if n <= chunk:
            return self.step(prev, cur, a)
        return torch.cat([self.step(prev[:, i:i + chunk], cur[:, i:i + chunk], a[i:i + chunk]) for i in range(0, n, chunk)], 1)

    def unroll(self, prev, cur, A):
        """prev, cur [K, B, d]; A [K, B, k, 2] -> [K, B, k, d] predicted phi_{t+1..t+k}."""
        out = []
        for k in range(A.shape[2]):
            nxt = self.step(prev, cur, A[:, :, k])
            out.append(nxt)
            prev, cur = cur, nxt
        return torch.stack(out, 2)


def save_ensemble(path, ens, step):
    D.save_part(path, ens.cfg, ens.state_dict(), step=step)


def load_ensemble(path, device):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    ens = PhiEnsemble(**blob["config"])
    ens.load_state_dict(blob["state"])
    ens.to(device).eval()
    for p in ens.parameters():
        p.requires_grad_(False)
    return ens


def delta_sd(phi, n):
    d = (phi[:n, 1:] - phi[:n, :-1]).reshape(-1, phi.shape[-1])
    return d.double().std(0).float() + 1e-6


def windows(phi, A, e, t, k=K_UNROLL):
    """-> phi_{t-1} (phi_0 at t = 0), phi_t [n, d], actions a_t..a_{t+k-1} [n, k, 2], phi_{t+1..t+k} [n, k, d]."""
    idx = t[:, None] + torch.arange(k, device=phi.device)[None]
    return phi[e, (t - 1).clamp(min=0)], phi[e, t], A[e[:, None], idx], phi[e[:, None], idx + 1]


def train_ensemble(play_phi, play_A, path, steps, batch=1024, device="cuda", seeds=(0, 1, 2, 3, 4), init=None,
                   att_phi=None, att_A=None, gen_offset=0, on_step=None):
    """From scratch on play windows, or (init = a saved ensemble) fine-tuned with half of every member's batch drawn
    from the attempts (episodes uniform over att_phi). Loss per member: mean over the 10 unrolled steps and 512 dims of
    ((pred - true) / sd)^2; the optimiser sees the sum over members. Adam 3e-4; each member draws its own windows."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    phi, A = play_phi.float().to(dev), play_A.float()[:play_phi.shape[0]].to(dev)
    n_train = min(N_TRAIN, phi.shape[0] - 1)
    if init is not None:
        ens = load_ensemble(init, dev)
        for p in ens.parameters():
            p.requires_grad_(True)
        ens.train()
        gseeds = [int(s) + int(gen_offset) for s in seeds]
    else:
        ens = PhiEnsemble.init_seeds(seeds, delta_sd(phi, min(N_TRAIN, phi.shape[0])).cpu()).to(dev)
        gseeds = [int(s) for s in seeds]
    sd = ens.sd.clone()
    opt = torch.optim.Adam(ens.parameters(), 3e-4)
    gens = [torch.Generator(device=dev).manual_seed(s) for s in gseeds]
    srcs, rows = [(phi, A, n_train)], [batch]
    if att_phi is not None:
        srcs.append((att_phi.float().to(dev), att_A.float().to(dev), att_phi.shape[0]))
        rows = [batch - batch // 2, batch // 2]
    for it in range(steps):
        parts = []
        for gi in gens:
            w = []
            for (p_, A_, hi), n in zip(srcs, rows):
                e = torch.randint(0, hi, (n,), generator=gi, device=dev)
                t = torch.randint(0, A_.shape[1] - K_UNROLL + 1, (n,), generator=gi, device=dev)
                w.append(windows(p_, A_, e, t))
            parts.append([torch.cat([x[j] for x in w]) for j in range(4)])
        pv, cu, ac, tr = (torch.stack([p[j] for p in parts]) for j in range(4))
        per = ((ens.unroll(pv, cu, ac) - tr) / sd).pow(2).mean(dim=(1, 2, 3))
        loss = per.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if on_step is not None:
            on_step(it + 1, loss)
        if (it + 1) % 5000 == 0 or it + 1 == steps:
            if not torch.isfinite(per).all():
                raise SystemExit(f"phi model: non-finite loss at step {it + 1}")
            print(f"phi model {os.path.basename(path)}: step {it + 1} loss {float(loss.detach()):.4f}", flush=True)
    save_ensemble(path, ens, steps)
    return ens


# ---------------------------------------------------------------- the collector (cost: ensemble-mean step count)

class Collector:
    """The grader's interface (reset(goal_images), act(images), 224 px frames) around the practice planner."""

    def __init__(self, enc, value, proposer, ens, n_envs, device, tag, cost=None, N=1024, sigma=0.3, horizon=10,
                 exec_steps=10, task_chunk=50):
        self.enc, self.V, self.pi, self.ens = enc, value, proposer, ens
        self.C = cost if cost is not None else value
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.n_envs, self.tag = int(n_envs), str(tag)
        self.N, self.sigma, self.h, self.exec = int(N), float(sigma), int(horizon), int(exec_steps)
        self.task_chunk = int(task_chunk)

    @torch.no_grad()
    def encode(self, img224, chunk=4096):
        return torch.cat([self.enc(shrink(img224[i:i + chunk].to(self.device))).float()
                          for i in range(0, img224.shape[0], chunk)])

    @torch.no_grad()
    def cost(self, s, g, chunk=1 << 17):
        sh = torch.broadcast_shapes(s.shape[:-1], g.shape[:-1])
        s2 = s.expand(*sh, s.shape[-1]).reshape(-1, s.shape[-1])
        g2 = g.expand(*sh, g.shape[-1]).reshape(-1, g.shape[-1])
        return torch.cat([self.C.distance(s2[i:i + chunk], g2[i:i + chunk]).float()
                          for i in range(0, s2.shape[0], chunk)]).view(sh)

    @torch.no_grad()
    def reset(self, goal_images):
        self.phi_g = self.encode(goal_images)
        self.prev, self.queue, self.replans = None, None, 0

    @torch.no_grad()
    def act(self, images):
        phi = self.encode(images)
        prev = phi if self.prev is None else self.prev
        if self.queue is None or self.queue.shape[1] == 0:
            self.queue = self.plan(prev, phi)[:, :self.exec]
        a = self.queue[:, 0]
        self.queue = self.queue[:, 1:]
        self.prev = self.last_phi = phi
        return a.float().cpu()

    @torch.no_grad()
    def plan(self, prev, cur):
        ens, B, N, h = self.ens, cur.shape[0], self.N, self.h
        D_, K = cur.shape[-1], ens.K
        eps = candidate_noise(self.tag, N, self.sigma, h, B, self.replans, self.device)
        self.replans += 1
        acts = torch.empty(B, N, h, 2, device=self.device)
        cost = torch.empty(B, N, device=self.device)
        for c0 in range(0, B, self.task_chunk):
            c1 = min(B, c0 + self.task_chunk)
            b, nb = c1 - c0, (c1 - c0) * N
            Sp = prev[c0:c1, None].expand(b, N, D_).reshape(1, nb, D_).expand(K, nb, D_)
            Sc = cur[c0:c1, None].expand(b, N, D_).reshape(1, nb, D_).expand(K, nb, D_)
            G = self.phi_g[c0:c1, None].expand(b, N, D_).reshape(nb, D_)
            E = (self.sigma * eps[c0:c1]).reshape(nb, h // HOLD, 2)
            A = acts[c0:c1].view(nb, h, 2)
            for t in range(h):
                # the proposer acts on the members' mean phi; every member steps on that same action
                a = (self.pi(Sp.mean(0), Sc.mean(0), G) + E[:, t // HOLD]).clamp(-1, 1)
                a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
                A[:, t] = a
                Sp, Sc = Sc, ens.step_chunked(Sp, Sc, a)
            cost[c0:c1] = self.cost(Sc, G[None]).view(K, b, N).mean(0)
        return acts[torch.arange(B, device=self.device), cost.argmin(1)]


@torch.no_grad()
def collect(make_collector, tasks, steps, device, sim="warp", block=300, tag="att{b0}"):
    """Run the collector on every task for `steps` steps (no reset after a solve; the judge only records), `block`
    tasks at a time, each block with a fresh collector whose noise tag is tag.format(b0=first task of the block)."""
    from jepa_dojo.pusht_pro.grade import make_sim
    from jepa_dojo.pusht_pro.tasks import Judge
    dev = torch.device(device)
    R = D.renderer(224, dev)
    n = tasks["start_pusher"].shape[0]
    keys = ("pusher_pos", "pusher_vel", "block_pose", "action", "phi")
    out = {k: [] for k in keys}
    goals, solved, solved_at = [], [], []
    t0 = time.perf_counter()
    for b0 in range(0, n, block):
        b1 = min(n, b0 + block)
        pol = make_collector(b1 - b0, tag.format(b0=b0))
        env = make_sim(b1 - b0, str(dev), sim)
        pos = tasks["start_pusher"][b0:b1].to(dev).float()
        vel = torch.zeros_like(pos)
        pose = tasks["start_block"][b0:b1].to(dev).float()
        judge = Judge(tasks["goal_block"][b0:b1].to(dev).float())
        pol.reset(R.render(tasks["goal_pusher"][b0:b1].to(dev).float(), tasks["goal_block"][b0:b1].to(dev).float()))
        goals.append(pol.phi_g.float().cpu())
        P, V, Q, A, Phi = [pos.cpu()], [vel.cpu()], [pose.cpu()], [], []
        for _ in range(steps):
            a = pol.act(R.render(pos, pose)).to(dev)
            Phi.append(pol.last_phi.cpu())
            a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
            pos, vel, pose = env.step(pos, vel, pose, a)
            judge.update(pose)
            P.append(pos.cpu()), V.append(vel.cpu()), Q.append(pose.cpu()), A.append(a.cpu())
        Phi.append(pol.encode(R.render(pos, pose)).cpu())
        for k, xs in zip(keys, (P, V, Q, A, Phi)):
            out[k].append(torch.stack(xs, 1))
        solved.append(judge.solved.cpu())
        solved_at.append(judge.solved_at.cpu())
        print(json.dumps({"collect_block": [b0, b1], "solved": round(float(judge.solved.float().mean()), 3),
                          "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)
    res = {k: torch.cat(v) for k, v in out.items()}
    res.update(goal_phi=torch.cat(goals), solved=torch.cat(solved), solved_at=torch.cat(solved_at))
    return res


# ---------------------------------------------------------------- the schedule

def train_cost(feat, n_play, n_att, path, init, seed, steps, device, batch=1024):
    """A cost value: twin MLPs on phi, TD on play (rows 0..n_play-1, episodes 0-1899 train) and a second source of
    n_att attempt episodes (rows n_play..) at half of every batch; init = {"net", "target"} states."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    feat = feat.float().to(dev)
    sampler = GoalSampler(min(N_TRAIN, n_play), feat.shape[1], dev, seed).add_source(n_att, n_play, 0.5)
    net = MLPValue(feat.shape[-1]).to(dev)
    out_dir = os.path.dirname(os.path.abspath(path))
    name = os.path.basename(path)[:-3]
    net, target = train_td(net, MLPValue.twins, lambda e, f: feat[e, f], sampler, steps, batch, dev, out_dir, name,
                           init=init)
    save_value(path, net, target, steps)
    return net


def attempts(path_fmt, rounds, n):
    """phi and actions of episodes 0..n-1 of the given rounds, concatenated."""
    phis, acts = [], []
    for r in rounds:
        a = torch.load(path_fmt.format(r=r), map_location="cpu", weights_only=False, mmap=True)
        phis.append(a["phi"][:n].float())
        acts.append(a["action"][:n].float())
    return torch.cat(phis), torch.cat(acts)


def run(play_path, out, device="cuda", sim="warp", n_att=1000, att_steps=200, block=300, N=1024, ens_steps=100_000,
        ft_steps=30_000, cost_steps=300_000, batch=1024, n_episodes=None, n_train_att=N_TRAIN_ATT):
    from jepa_dojo.pusht_pro.tasks import sample_tasks
    dev = torch.device(device)
    P = os.path.join(out, "practice")
    os.makedirs(P, exist_ok=True)
    play = D.load_play(play_path, n_episodes)
    enc = D.load_encoder(os.path.join(out, "encoder.pt"), dev)
    value, vblob = load_value(os.path.join(out, "value_phi.pt"), dev)
    pb = torch.load(os.path.join(out, "proposer.pt"), map_location="cpu", weights_only=True)
    pi = Proposer(**pb["config"])
    pi.load_state_dict(pb["state"])
    pi.to(dev).eval()
    phi_play = D.play_phi(enc, play, dev, os.path.join(out, "phi_play.pt"))
    att = os.path.join(P, "attempts_r{r}.pt")
    ens_path = {r: os.path.join(P, f"phi_model_r{r}.pt") for r in (0, 1, 2, 3)}  # r0 = play only
    cost_path = {3: os.path.join(P, "cost_r3.pt"), 6: os.path.join(P, "cost_r6.pt")}
    nt = min(n_train_att, n_att)

    def phi_model(r):
        if os.path.isfile(ens_path[r]):
            return
        t0 = time.perf_counter()
        if r == 0:
            train_ensemble(phi_play, play["action"], ens_path[0], ens_steps, batch, dev)
        else:
            ap, aa = attempts(att, range(1, r + 1), nt)
            train_ensemble(phi_play, play["action"], ens_path[r], ft_steps, batch, dev, init=ens_path[r - 1],
                           att_phi=ap, att_A=aa, gen_offset=1000 * r)
        print(json.dumps({"phi_model": r, "s": round(time.perf_counter() - t0, 1)}), flush=True)

    def collect_round(r, ens_r, cost=None):
        path = att.format(r=r)
        if os.path.isfile(path):
            return
        ens = load_ensemble(ens_path[ens_r], dev)
        C = load_value(cost_path[cost], dev)[0] if cost else None
        tasks = sample_tasks(n_att, TASK_SEED[r])
        tag = "att{b0}" if r == 1 else f"att{r}_{{b0}}"
        res = collect(lambda n, tg: Collector(enc, value, pi, ens, n, dev, tg, cost=C, N=N), tasks, att_steps, dev,
                      sim, block, tag)
        res["meta"] = {"round": r, "task_seed": TASK_SEED[r], "phi_model": ens_path[ens_r],
                       "cost": cost_path[cost] if cost else "value_phi.pt", "N": N, "steps": att_steps}
        tmp = path + f".tmp{os.getpid()}"
        torch.save(res, tmp)
        os.replace(tmp, path)
        print(json.dumps({"round": r, "solved": round(float(res["solved"].float().mean()), 4)}), flush=True)

    def cost_value(r, init, seed):
        if os.path.isfile(cost_path[r]):
            return
        if not os.path.isfile(os.path.join(P, "phi_play_planner.pt")):
            ph = D.planner_encode(enc, play["pusher_pos"].reshape(-1, 2), play["block_pose"].reshape(-1, 3), dev,
                                  chunk=4096).cpu().view(*play["pusher_pos"].shape[:2], -1)
            torch.save({"phi": ph}, os.path.join(P, "phi_play_planner.pt"))
        pp = torch.load(os.path.join(P, "phi_play_planner.pt"), map_location="cpu", weights_only=False)["phi"]
        ap, _ = attempts(att, range(r - 2, r + 1), nt)
        train_cost(torch.cat([pp, ap]), pp.shape[0], ap.shape[0], cost_path[r], init, seed, cost_steps, dev, batch)

    phi_model(0)
    collect_round(1, 0)
    phi_model(1)
    collect_round(2, 1)
    phi_model(2)
    collect_round(3, 2)
    phi_model(3)
    cost_value(3, {"net": vblob["state"], "target": vblob["target"]}, seed=65)
    for r in (4, 5, 6):
        collect_round(r, 3, cost=3)
    c3 = torch.load(cost_path[3], map_location="cpu", weights_only=True)["state"]
    cost_value(6, {"net": c3, "target": c3}, seed=66)
    for r in (7, 8, 9):
        collect_round(r, 3, cost=6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True)
    ap.add_argument("--out", required=True, help="the run directory (reads encoder.pt, value_phi.pt, proposer.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sim", default="warp", choices=["warp", "torch"])
    ap.add_argument("--n-att", type=int, default=1000, help="attempts per round")
    ap.add_argument("--att-steps", type=int, default=200)
    ap.add_argument("--block", type=int, default=300, help="tasks per collector batch")
    ap.add_argument("--N", type=int, default=1024, help="candidates per replan")
    ap.add_argument("--ens-steps", type=int, default=100_000)
    ap.add_argument("--ft-steps", type=int, default=30_000)
    ap.add_argument("--cost-steps", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    run(a.play, a.out, a.device, a.sim, a.n_att, a.att_steps, a.block, a.N, a.ens_steps, a.ft_steps, a.cost_steps,
        a.batch, a.n_episodes or None)


if __name__ == "__main__":
    main()
