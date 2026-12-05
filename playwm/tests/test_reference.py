"""The ported code against outputs of the original research code (tests/data/reference.npz, made on CPU in float32).

On the machine that made the fixture every comparison is bit-exact; the tolerances only absorb float round-off from
other CPUs' convolution kernels."""
import torch

import playwm

TOL = dict(rtol=1e-4, atol=1e-4)
# Feature maps go through more convolutions; on other CPUs (CI: macOS arm64, Windows, other x86) a few of 16,384
# values differ by up to 4e-4.
MAP_TOL = dict(rtol=1e-3, atol=1e-3)


def test_shrink(ref):
    assert torch.equal(playwm.shrink(ref["start224"]), ref["start128"])


def test_encoder(model, ref):
    M = model.encoder.map(ref["start128"])
    torch.testing.assert_close(M, ref["map"], **MAP_TOL)
    torch.testing.assert_close(model.encoder.phi(ref["map"]), ref["phi"], **TOL)
    torch.testing.assert_close(model.encoder(playwm.shrink(ref["goal224"])), ref["goal_phi"], **TOL)
    M2, phi2 = model.encode(ref["start224"])
    torch.testing.assert_close(phi2, ref["phi"], **TOL)


def test_world(model, ref):
    M = ref["map"]
    torch.testing.assert_close(model.world(M.flip(0), M, ref["action_in"]), ref["world_next"], **MAP_TOL)


def test_critic(model, ref):
    s, g = ref["world_next"], ref["goal_map"]
    torch.testing.assert_close(model.critic.value(s, g), ref["critic_value"], **TOL)
    torch.testing.assert_close(model.critic(s, g), ref["critic_steps"], **TOL)


def test_proposer(model, ref):
    phi = ref["phi"]
    torch.testing.assert_close(model.proposer(phi.flip(0), phi, ref["goal_phi"]), ref["proposer_action"], **TOL)


def _replay(model, ref, seed):
    pl = model.planner(2, N=int(ref["plan_N"]), seed=seed)
    pl.reset(ref["goal224"])
    out, picks = [], []
    for t, img in enumerate(ref["frames224"]):
        out.append(pl.act(img))
        if t % 10 == 0:
            picks.append(pl.last["pick"])
    return torch.stack(out), torch.stack(picks)


def test_planner_bed2(model, ref):
    acts, picks = _replay(model, ref, "bed2")
    assert torch.equal(picks, ref["plan_picks_bed2"])
    torch.testing.assert_close(acts, ref["plan_actions_bed2"], **TOL)


def test_planner_bed2b(model, ref):
    acts, _ = _replay(model, ref, "bed2b")
    torch.testing.assert_close(acts, ref["plan_actions_bed2b"], **TOL)
