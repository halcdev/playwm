"""Training stages at toy size on CPU: every stage runs a few steps, chained through one run directory as all.sh does,
and the result loads with playwm.load. Synthetic play data and a cheap synthetic renderer stand in for jepa_dojo's
(frames only need the right shape and to depend on the state); physics is jepa_dojo's torch simulator."""
from __future__ import annotations

import os

import pytest
import torch

import playwm
from playwm.proposer import Proposer
from playwm.train import critic, data as D, encoder, phi_value, practice, proposer, world


class ToyRenderer:
    """Two soft blobs (pusher, block) on a white table: uint8 [B, size, size, 3]."""

    def __init__(self, size):
        lin = (torch.arange(size, dtype=torch.float32) + 0.5) * (512.0 / size)
        self.ys, self.xs = torch.meshgrid(lin, lin, indexing="ij")
        self.size = size

    def render(self, pusher, block, goal=None):
        def blob(xy, r):
            d2 = (self.xs[None] - xy[:, 0, None, None]) ** 2 + (self.ys[None] - xy[:, 1, None, None]) ** 2
            return torch.exp(-d2 / (2 * r * r))
        p, b = blob(pusher.float().cpu(), 15.0), blob(block[:, :2].float().cpu(), 40.0)
        tilt = torch.cos(block[:, 2].float().cpu())[:, None, None]
        img = torch.stack([1 - 0.8 * b, 1 - 0.8 * p, 1 - 0.4 * b * (1 + tilt)], -1)
        return (img.clamp(0, 1) * 255).round().to(torch.uint8)


@pytest.fixture()
def toy(monkeypatch, tmp_path):
    cache = {}
    monkeypatch.setattr(D, "renderer", lambda size, device: cache.setdefault(size, ToyRenderer(size)))
    torch.manual_seed(0)
    E, T = 6, 200
    pos = 100 + 300 * torch.rand(E, T + 1, 2)
    block = torch.cat([100 + 300 * torch.rand(E, T + 1, 2), 6.28 * torch.rand(E, T + 1, 1)], -1)
    arrays = {"pusher_pos": pos, "pusher_vel": torch.zeros(E, T + 1, 2), "block_pose": block,
              "action": 2 * torch.rand(E, T, 2) - 1}
    play = str(tmp_path / "play.pt")
    torch.save({"arrays": arrays}, play)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return play, str(tmp_path / "run")


def toy_attempts(practice_dir, n=1, T=200):
    """Synthetic practice rounds 1-9 (n episodes each, 201 frames) in practice's file format."""
    os.makedirs(practice_dir, exist_ok=True)
    for r in range(1, 10):
        g = torch.Generator().manual_seed(r)
        pos = 100 + 300 * torch.rand(n, T + 1, 2, generator=g)
        block = torch.cat([100 + 300 * torch.rand(n, T + 1, 2, generator=g), torch.rand(n, T + 1, 1, generator=g)], -1)
        torch.save({"pusher_pos": pos, "pusher_vel": torch.zeros_like(pos), "block_pose": block,
                    "action": 2 * torch.rand(n, T, 2, generator=g) - 1, "phi": torch.randn(n, T + 1, 512, generator=g),
                    "goal_phi": torch.randn(n, 512, generator=g), "solved": torch.zeros(n, dtype=torch.bool),
                    "solved_at": torch.full((n,), -1)}, os.path.join(practice_dir, f"attempts_r{r}.pt"))


def test_all_stages_chain(toy):
    play_path, out = toy
    play = D.load_play(play_path)
    encoder.train(play, out, steps=2, batch=4, device="cpu", compile_enc=False)
    enc = D.load_encoder(os.path.join(out, "encoder.pt"), "cpu")
    phi = D.play_phi(enc, play, "cpu", os.path.join(out, "phi_play.pt"))
    assert phi.shape == (6, 201, 512)
    phi_value.train(phi, out, steps=3, batch=16, device="cpu")
    value, vblob = phi_value.load_value(os.path.join(out, "value_phi.pt"), "cpu")
    proposer.train(phi, play["action"], value, out, steps=3, batch=16, device="cpu")

    # practice, piece by piece at toy length (practice.run itself is the CLI smoke's job: 9 rounds x 200 steps)
    P = os.path.join(out, "practice")
    m0 = os.path.join(P, "phi_model_r0.pt")
    practice.train_ensemble(phi, play["action"], m0, 2, 16, "cpu")
    att_phi, att_A = torch.randn(3, 201, 512), 2 * torch.rand(3, 200, 2) - 1
    practice.train_ensemble(phi, play["action"], os.path.join(P, "phi_model_r1.pt"), 2, 16, "cpu", init=m0,
                            att_phi=att_phi, att_A=att_A, gen_offset=1000)
    ens = practice.load_ensemble(os.path.join(P, "phi_model_r1.pt"), "cpu")
    pi = Proposer()
    pi.load_state_dict(torch.load(os.path.join(out, "proposer.pt"), weights_only=True)["state"])
    cost = practice.train_cost(torch.cat([phi, att_phi]), 6, 3, os.path.join(P, "cost_r3.pt"),
                               {"net": vblob["state"], "target": vblob["target"]}, 65, 2, "cpu", batch=16)
    from jepa_dojo.pusht_pro.tasks import sample_tasks
    res = practice.collect(lambda n, tag: practice.Collector(enc, value, pi.eval(), ens, n, "cpu", tag, cost=cost, N=4),
                           sample_tasks(3, 3_000_017), 12, "cpu", sim="torch", block=2)
    assert res["phi"].shape == (3, 13, 512) and res["action"].shape == (3, 12, 2) and res["solved"].shape == (3,)

    toy_attempts(P, n=1)
    enc_, cache, sources = world.prepare(play, out, "cpu", att_n=1)
    assert cache.shape == ((6 + 9) * 201, 8192)
    world.train(enc_, cache, sources, out, steps=2, batch=16, device="cpu")
    Pp, Qq, _ = D.map_episodes(play, P, 1, with_phi=False)
    mean, sd, qs = critic.map_grid(enc, Pp, Qq, 6, "cpu")
    u8 = critic.uint8_maps(enc, Pp, Qq, qs, "cpu")
    critic.train(u8, mean, sd, qs, 6, out, steps=2, batch=16, device="cpu")

    model = playwm.load("cpu", weights_dir=out)
    pol = model.planner(n_envs=1, N=4)
    R = ToyRenderer(224)
    pol.reset(R.render(torch.tensor([[200.0, 200.0]]), torch.tensor([[300.0, 300.0, 0.5]])))
    act = pol.act(R.render(torch.tensor([[100.0, 100.0]]), torch.tensor([[250.0, 250.0, 0.0]])))
    assert act.shape == (1, 2) and torch.isfinite(act).all() and act.abs().max() <= 1


def test_sampler_second_source_share():
    from playwm.train.value import GoalSampler
    s = GoalSampler(4, 201, "cpu", 0).add_source(3, 4, 0.5)
    b = s.sample(64)
    assert (b["ep_s"][:32] < 4).all() and (b["ep_s"][32:] >= 4).all()
    assert ((b["r"] == 0) == ((b["ep_g"] == b["ep_s"]) & (b["f_g"] == b["f_s"]))).all()
