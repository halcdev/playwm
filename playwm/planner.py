"""The planner: sample candidate action sequences, imagine them in the world model, score them with the critic, run
the best one for `exec_steps` steps, replan.

Every replan, for each task:
  1. N candidates of `horizon` actions. At each imagined step the proposer suggests an action from
     (phi_prev, phi_cur, phi_goal); candidate k adds sigma * noise_k, held for 5 steps; candidate 0 gets no noise.
  2. The world model steps the maps on that action, and phi_cur = encoder.phi(M_next) feeds the next proposal.
  3. The critic prices the last imagined map against the goal image's map (predicted steps to the goal).
  4. The candidate with the fewest predicted steps is executed for `exec_steps` steps.

The noise is drawn per replan from a CPU generator seeded by (seed, N, sigma, replan index) for the whole batch of
tasks at once ([n_tasks, N, horizon / 5, 2], row i = task i), so a task's candidates depend on its row in the batch
and on how many tasks the batch holds. Tasks are rolled out a few at a time (task_chunk, and at most 8192 candidate
rows per chunk) only to bound memory.

At the first step there is no previous frame: the previous frame's map and phi are the current one's.
"""
from __future__ import annotations

import zlib

import torch

from .encoder import shrink

HOLD = 5  # each noise draw is held for 5 steps


def candidate_noise(seed, N, sigma, horizon, n_tasks, replan, device):
    """-> eps [n_tasks, N, horizon / 5, 2] standard normal, candidate 0 = 0."""
    s = (zlib.crc32(f"{seed}|{int(N)}|{float(sigma):.4f}".encode()) + 1_000_003 * int(replan)) % (2 ** 62)
    g = torch.Generator().manual_seed(s)
    eps = torch.randn(n_tasks, N, horizon // HOLD, 2, generator=g)
    eps[:, 0] = 0
    return eps.to(device)


class Planner:
    """Grader interface: reset(goal_images) once per batch of tasks, then act(images) every step.
    Images are uint8 [B, 224, 224, 3]; actions come back as float32 [B, 2] on the CPU."""

    def __init__(self, model, n_envs, N=1024, sigma=0.3, horizon=10, exec_steps=10, seed="bed2", task_chunk=50):
        self.model = model
        self.device = next(model.parameters()).device
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True  # as deployed: the proposer's fp32 matmuls run in TF32
        self.n_envs = int(n_envs)
        self.N, self.sigma, self.horizon, self.exec_steps = int(N), float(sigma), int(horizon), int(exec_steps)
        self.seed, self.task_chunk = str(seed), int(task_chunk)
        assert self.horizon % HOLD == 0 and 0 < self.exec_steps <= self.horizon
        self.last = None

    def _maps(self, images):
        enc = self.model.encoder
        return torch.cat([enc.map(shrink(images[i:i + 1024].to(self.device))) for i in range(0, images.shape[0], 1024)])

    @torch.no_grad()
    def reset(self, goal_images):
        enc = self.model.encoder
        self.goal_phi = torch.cat([enc(shrink(goal_images[i:i + 4096].to(self.device))).float()
                                   for i in range(0, goal_images.shape[0], 4096)])
        self.goal_map = self._maps(goal_images).float().flatten(1)
        self.prev_phi = self.prev_map = self.cur_map = self.queue = None
        self.replans = 0

    @torch.no_grad()
    def act(self, images):
        M = self._maps(images)
        phi = self.model.encoder.phi(M)
        self.cur_map = M
        if self.prev_map is None:
            self.prev_map = M
        prev_phi = phi if self.prev_phi is None else self.prev_phi
        if self.queue is None or self.queue.shape[1] == 0:
            self.queue = self.plan(prev_phi, phi)[:, :self.exec_steps]
        a = self.queue[:, 0]
        self.queue = self.queue[:, 1:]
        self.prev_phi, self.prev_map = phi, M
        return a.float().cpu()

    @torch.no_grad()
    def plan(self, prev_phi, cur_phi):
        """-> the chosen action sequence [B, horizon, 2]; self.last keeps the pool (acts, cost, pick)."""
        enc, world, critic, proposer = self.model.encoder, self.model.world, self.model.critic, self.model.proposer
        B, N, h = cur_phi.shape[0], self.N, self.horizon
        eps = candidate_noise(self.seed, N, self.sigma, h, B, self.replans, self.device)
        self.replans += 1
        acts = torch.empty(B, N, h, 2, device=self.device)
        cost = torch.empty(B, N, device=self.device)
        tc = max(1, min(self.task_chunk, 8192 // N))
        for c0 in range(0, B, tc):
            c1 = min(B, c0 + tc)
            b, nb = c1 - c0, (c1 - c0) * N
            rep = lambda x: x[c0:c1, None].expand(b, N, *x.shape[1:]).reshape(nb, *x.shape[1:])  # noqa: E731
            m_prev, m_cur = rep(self.prev_map).float(), rep(self.cur_map).float()
            p_prev, p_cur, p_goal = rep(prev_phi), rep(cur_phi), rep(self.goal_phi)
            noise = (self.sigma * eps[c0:c1]).reshape(nb, h // HOLD, 2)
            A = acts[c0:c1].view(nb, h, 2)
            for t in range(h):
                a = (proposer(p_prev, p_cur, p_goal) + noise[:, t // HOLD]).clamp(-1, 1)
                a = torch.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
                A[:, t] = a
                m_next = world.step_chunked(m_prev, m_cur, a)
                m_prev, m_cur = m_cur, m_next
                p_prev, p_cur = p_cur, enc.phi(m_next)
            m_goal = rep(self.goal_map)
            c = torch.cat([critic(m_cur[i:i + 4096].float().flatten(1), m_goal[i:i + 4096]).float()
                           for i in range(0, nb, 4096)])
            cost[c0:c1] = c.view(b, N)
        pick = cost.argmin(1)
        self.last = {"acts": acts, "cost": cost, "pick": pick}
        return acts[torch.arange(B, device=self.device), pick]
