import hashlib
import os

import torch

import playwm
from playwm.planner import candidate_noise


def test_weights_checksums():
    d = playwm.WEIGHTS
    lines = open(os.path.join(d, "SHA256SUMS")).read().split("\n")
    sums = dict(reversed(line.split("  ")) for line in lines if line)
    assert sorted(sums) == ["critic.pt", "encoder.pt", "proposer.pt", "world.pt"]
    for name, h in sums.items():
        assert hashlib.sha256(open(os.path.join(d, name), "rb").read()).hexdigest() == h, name


def test_weights_are_float32(model):
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert not any(p.requires_grad for p in model.parameters())


def test_shapes(model):
    B = 3
    img = torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8)
    M, phi = model.encode(img)
    assert M.shape == (B, 32, 16, 16) and phi.shape == (B, 512)
    assert torch.equal(model.encode(playwm.shrink(img))[0], M)
    a = model.propose(phi, phi, phi)
    assert a.shape == (B, 2) and a.abs().max() <= 1
    M2 = model.predict(M, M, a)
    assert M2.shape == (B, 32, 16, 16) and M2.min() >= 0
    c = model.cost(M2, M)
    assert c.shape == (B,) and (c >= 0).all()


def test_noise():
    e = candidate_noise("bed2", 8, 0.3, 10, 3, 0, "cpu")
    assert e.shape == (3, 8, 2, 2) and (e[:, 0] == 0).all() and (e[:, 1:] != 0).all()
    assert torch.equal(e, candidate_noise("bed2", 8, 0.3, 10, 3, 0, "cpu"))
    assert not torch.equal(e, candidate_noise("bed2", 8, 0.3, 10, 3, 1, "cpu"))
    assert not torch.equal(e, candidate_noise("bed2b", 8, 0.3, 10, 3, 0, "cpu"))


def test_planner_loop(model):
    B = 2
    pl = model.planner(B, N=8)
    pl.reset(torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8))
    for t in range(12):
        a = pl.act(torch.randint(0, 256, (B, 224, 224, 3), dtype=torch.uint8))
        assert a.shape == (B, 2) and a.dtype == torch.float32 and a.device.type == "cpu"
        assert a.abs().max() <= 1
    assert pl.replans == 2 and pl.queue.shape[1] == 8
