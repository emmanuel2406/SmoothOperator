"""Phase 0b: finite-capacity test of Lemma 1 on MNIST (Modal H100, ~10 min wall).

Trains, in parallel:
  cond      class-conditional DDPM on all 10 digits (label 10 = null)
  uncond_a  unconditional DDPM on digits {4, 9} only, seed 0
  uncond_b  same, seed 1
then samples (DDPM ancestral, N=1000):
  cond_mixture   Algorithm 1 on the conditional model, components {4, 9}, lambda = empirical proportions
  cond_labelfirst label-first from the conditional model
  uncond_a/b     the two-class models (the target M_A, two seeds)

    scripts/m run experiments/toy_ddpm.py              # train + sample, saves to Volume kmode-toy
    scripts/m volume get kmode-toy samples.pt results/toy/

Evaluation (KID with an MNIST-classifier feature extractor, mode proportions) is local:
    python eval/toy_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so `kmode` resolves locally

import modal  # noqa: E402

MODAL_ENV = "Diffusion-Creativity"
app = modal.App("kmode-toy", tags={"project": "kmode-two-mode"})
OUT = "/toy"
DIGITS = (4, 9)
vol = modal.Volume.from_name("kmode-toy", environment_name=MODAL_ENV, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch", "torchvision", "numpy")
    .add_local_python_source("kmode")
)

with image.imports():
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F


def linear_abar(T=1000):
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    return torch.cumprod(1 - betas, 0)


def make_unet(num_classes=11):
    def temb(t, dim=128):
        half = dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return torch.cat([a.sin(), a.cos()], 1)

    class Res(nn.Module):
        def __init__(s, cin, cout, e):
            super().__init__()
            s.n1, s.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
            s.n2, s.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
            s.e = nn.Linear(e, cout)
            s.sk = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(s, x, e):
            h = s.c1(F.silu(s.n1(x))) + s.e(e)[:, :, None, None]
            return s.c2(F.silu(s.n2(h))) + s.sk(x)

    class UNet(nn.Module):
        def __init__(s, ch=(32, 64, 128), e=256):
            super().__init__()
            s.t = nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e))
            s.y = nn.Embedding(num_classes, e)
            s.inp = nn.Conv2d(1, ch[0], 3, padding=1)
            s.d1, s.d2, s.d3 = Res(ch[0], ch[0], e), Res(ch[0], ch[1], e), Res(ch[1], ch[2], e)
            s.mid = Res(ch[2], ch[2], e)
            s.u3, s.u2, s.u1 = Res(2 * ch[2], ch[1], e), Res(2 * ch[1], ch[0], e), Res(2 * ch[0], ch[0], e)
            s.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], 1, 3, padding=1))

        def forward(s, x, t, y):
            e = s.t(temb(t)) + s.y(y)
            h1 = s.d1(s.inp(x), e)                       # 32
            h2 = s.d2(F.avg_pool2d(h1, 2), e)            # 16
            h3 = s.d3(F.avg_pool2d(h2, 2), e)            # 8
            m = s.mid(h3, e)
            u = s.u3(torch.cat([m, h3], 1), e)
            u = s.u2(torch.cat([F.interpolate(u, scale_factor=2), h2], 1), e)
            u = s.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), e)
            return s.out(u)

    return UNet()


@app.function(image=image, gpu="H100", volumes={OUT: vol}, timeout=30 * 60)
def train(name: str, steps: int = 30000, batch: int = 256) -> dict:
    import copy
    import time
    from torchvision import datasets

    torch.manual_seed({"cond": 0, "uncond_a": 0, "uncond_b": 1}[name])
    ds = datasets.MNIST("/tmp/mnist", train=True, download=True)
    X = ds.data.float().div(127.5).sub(1)[:, None]               # [60000, 1, 28, 28] in [-1, 1]
    X = F.pad(X, (2, 2, 2, 2), value=-1.0)                        # 32 x 32
    Y = ds.targets.clone()
    if name != "cond":
        keep = (Y == DIGITS[0]) | (Y == DIGITS[1])
        X, Y = X[keep], torch.full((int(keep.sum()),), 10)        # unconditional: null label only
    X, Y = X.cuda(), Y.cuda()
    abar = linear_abar().float().cuda()
    net = make_unet().cuda()
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    t0 = time.time()
    for step in range(steps):
        i = torch.randint(0, len(X), (batch,), device="cuda")
        x0, y = X[i], Y[i].clone()
        if name == "cond":                                        # 10% label dropout, as in SD training
            y[torch.rand(batch, device="cuda") < 0.1] = 10
        t = torch.randint(0, 1000, (batch,), device="cuda")
        eps = torch.randn_like(x0)
        a = abar[t][:, None, None, None]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.mse_loss(net(a.sqrt() * x0 + (1 - a).sqrt() * eps, t, y).float(), eps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - 0.999)
        if step % 5000 == 0:
            print(name, step, loss.item(), flush=True)
    torch.save(ema.state_dict(), f"{OUT}/{name}.pt")
    vol.commit()
    return {"name": name, "n_train": len(X), "seconds": time.time() - t0, "final_loss": loss.item()}


@app.function(image=image, gpu="H100", volumes={OUT: vol}, timeout=20 * 60)
def sample(n: int = 2000, steps: int = 1000) -> dict:
    import time
    from torchvision import datasets
    from kmode.sampler import mixture_sample, single_sample, trailing_timesteps

    vol.reload()
    nets = {}
    for name in ("cond", "uncond_a", "uncond_b"):
        net = make_unet().cuda().eval()
        net.load_state_dict(torch.load(f"{OUT}/{name}.pt"))
        nets[name] = net
    abar = linear_abar().float().cuda()
    ts = trailing_timesteps(steps)
    ds = datasets.MNIST("/tmp/mnist", train=True, download=True)
    cnt = torch.tensor([(ds.targets == d).sum().item() for d in DIGITS], dtype=torch.float64)
    lam = cnt / cnt.sum()                                         # target proportions = training proportions
    comp = torch.tensor(DIGITS, device="cuda")
    out, t0 = {"lambda": lam, "digits": DIGITS}, time.time()

    @torch.no_grad()
    def mix_eps(z, t):
        B = z.shape[0]
        y = comp.repeat(B)
        e = nets["cond"](z.repeat_interleave(2, 0), torch.full((2 * B,), t, device="cuda"), y)
        return e.view(B, 2, *z.shape[1:])

    def gen(seed):
        return torch.Generator(device="cuda").manual_seed(seed)

    z = torch.randn((n, 1, 32, 32), generator=gen(1), device="cuda")
    r = mixture_sample(mix_eps, abar, ts, z, lam.log(), generator=gen(2))
    out["cond_mixture"], out["cond_mixture_traces"] = r.z0.cpu(), r.traces[:, :64].clone()
    out["cond_mixture_final_w"] = r.traces[-1].clone()

    lab = torch.multinomial(lam, n, replacement=True, generator=torch.Generator().manual_seed(3))
    ylab = comp[lab.cuda()]
    out["cond_labelfirst"] = single_sample(
        lambda zz, t: nets["cond"](zz, torch.full((zz.shape[0],), t, device="cuda"), ylab),
        abar, ts, z, generator=gen(2)).cpu()
    out["cond_labelfirst_labels"] = lab
    for name, seed in (("uncond_a", 4), ("uncond_b", 5)):
        null = torch.full((n,), 10, device="cuda")
        out[name] = single_sample(
            lambda zz, t, _n=nets[name]: _n(zz, torch.full((zz.shape[0],), t, device="cuda"), null),
            abar, ts, torch.randn((n, 1, 32, 32), generator=gen(seed), device="cuda"), generator=gen(seed + 10)).cpu()
    out["seconds"] = time.time() - t0
    torch.save(out, f"{OUT}/samples.pt")
    vol.commit()
    return {"seconds": out["seconds"], "lambda": lam.tolist()}


@app.local_entrypoint()
def main(steps: int = 30000):
    import os
    if os.environ.get("MODAL_ENVIRONMENT") != MODAL_ENV:
        raise SystemExit(f"refusing to run: set MODAL_ENVIRONMENT={MODAL_ENV} (use scripts/m)")
    for r in train.map(["cond", "uncond_a", "uncond_b"], kwargs={"steps": steps}):
        print(r)
    print(sample.remote())
