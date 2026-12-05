"""Stage 1: the image encoder, trained end to end by a steps-to-goal value on play frames.

The encoder (playwm.encoder.Encoder: 128 px -> Impala CNN map -> phi = LayerNorm(fc(map))) feeds twin MLP values
V_i(phi(s), phi(g)); the value's expectile TD loss (playwm.train.value) is the only training signal. The EMA target
includes the encoder. Frames are rendered on the fly from play states (training path, playwm.train.data). Before
training, the encoder's mean frame is set to the mean of 4,096 random play frames; on CUDA the encoder runs under bf16
autocast and is torch.compile'd for training. Only the encoder is kept: the value on phi is retrained in stage 2.

The shipped encoder is step 375,000 of a run started for 500,000 and stopped there. The learning rate is constant,
so --steps 375000 is that run's schedule. It ran 0 -> 150k on an A100 and was resumed 150k -> 375k on an RTX 3090, so a
fresh run reproduces it only up to card-level numerics.

    python -m playwm.train.encoder --play play.pt --out runs/ --device cuda
"""
from __future__ import annotations

import argparse
import os
import time

import torch
from torch import nn

from playwm.encoder import Encoder
from playwm.train import data as D
from playwm.train.value import GAMMA, GoalSampler, MLPValue, ema_copy, ema_update, value_loss

STEPS = 375_000


class EncoderValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.mono = MLPValue(self.enc.ln.normalized_shape[0])


@torch.no_grad()
def set_mean_frame(enc, feat, n_train, device):
    gm = torch.Generator().manual_seed(123)
    fl = feat[:n_train].reshape(-1, 6)
    idx = torch.randint(0, fl.shape[0], (4096,), generator=gm).to(fl.device)
    m = torch.cat([D.render_feat(fl[idx[i:i + 512]], 128, device).float().mean(0, keepdim=True)
                   for i in range(0, 4096, 512)]).mean(0, keepdim=True)
    enc.mean_frame.copy_(m.permute(0, 3, 1, 2) / 255.0)


def train(play, out_dir, steps=STEPS, batch=256, seed=1, device="cuda", n_train=1900,
          compile_enc=True, log_every=25_000, on_step=None):
    """play: load_play's dict. Writes <out_dir>/encoder.pt (and encoder_resume.pt every log_every steps)."""
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    feat = D.state_feat(play["pusher_pos"], play["block_pose"]).to(dev)
    n_train = min(n_train, feat.shape[0] - 2)
    sampler = GoalSampler(n_train, feat.shape[1], dev, seed)
    net = EncoderValue().to(dev)
    set_mean_frame(net.enc, feat, n_train, dev)
    target = ema_copy(net)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    enc_on, enc_tg = net.enc, target.enc
    if compile_enc and cuda:  # only the training forward is compiled
        enc_on, enc_tg = torch.compile(net.enc), torch.compile(target.enc)
    rpath = os.path.join(out_dir, "encoder_resume.pt")
    step = 0
    if os.path.isfile(rpath):
        rb = torch.load(rpath, map_location=dev, weights_only=False)
        net.load_state_dict(rb["net"])
        target.load_state_dict(rb["target"])
        opt.load_state_dict(rb["opt"])
        sampler.g.set_state(rb["gen"].cpu())
        step = int(rb["step"])
        print(f"encoder: resumed at step {step}", flush=True)
    lo = -1.0 / (1.0 - GAMMA)
    net.train()
    t0 = time.perf_counter()
    while step < steps:
        b = sampler.sample(batch)
        img = D.render_feat(torch.cat([feat[b["ep_s"], b["f_s"]], feat[b["ep_s"], b["f_sp"]],
                                       feat[b["ep_g"], b["f_g"]]]), 128, dev)
        n = batch
        phi = enc_on(torch.cat([img[:n], img[2 * n:]]))  # phi(s), phi(g)
        v1, v2 = net.mono.twins(phi[:n], phi[n:])
        with torch.no_grad():
            tp = enc_tg(img)
            ps, psp, pg = tp[:n], tp[n:2 * n], tp[2 * n:]
            t1, t2 = target.mono.twins(torch.cat([ps, psp]), torch.cat([pg, pg]))
            nv1, nv2 = t1[n:].clamp(lo, 0.0), t2[n:].clamp(lo, 0.0)
        loss = value_loss(v1, v2, nv1, nv2, t1[:n], t2[:n], b["r"], b["m"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema_update(net, target)
        step += 1
        if on_step is not None:
            on_step(step, loss)
        if step % 1000 == 0 or step == steps:
            print(f"encoder: step {step} loss {float(loss.detach()):.5f} {time.perf_counter() - t0:.0f} s", flush=True)
        if step % log_every == 0 or step == steps:
            tmp = rpath + f".tmp{os.getpid()}"
            torch.save({"net": net.state_dict(), "target": target.state_dict(), "opt": opt.state_dict(),
                        "gen": sampler.g.get_state(), "step": step}, tmp)
            os.replace(tmp, rpath)
    save(net.enc, os.path.join(out_dir, "encoder.pt"), step)
    return net


def save(enc, path, step):
    D.save_part(path, {"channels": [16, 32, 32], "blocks": 2, "dim": 512, "size": 128}, enc.state_dict(), step=step)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--play", required=True, help="jepa_dojo play data (python -m jepa_dojo.pusht_pro.play)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-episodes", type=int, default=0, help="use only the first n play episodes (tests)")
    a = ap.parse_args()
    train(D.load_play(a.play, a.n_episodes or None), a.out, a.steps, a.batch, a.seed, a.device)


if __name__ == "__main__":
    main()
