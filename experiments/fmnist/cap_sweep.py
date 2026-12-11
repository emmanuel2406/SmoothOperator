"""kappa x onset sweep of the gain-capped learned denoiser (gaincap.py), from pure Gaussian noise. Data-free sampling.

For noise seeds seed0 .. seed0+n-1 (x_T = 80 z, z from torch.Generator().manual_seed(seed): a seed gives the same start
in any shard and on any device):

    prefix      D_theta (the trained EMA UNet) from sigma = 80 down to each onset r0 = sqrt(t0), one shared Heun
                trajectory with a snapshot at every onset
    reference   from each snapshot, D_theta unchanged to t = 0 (same schedule as the capped run, so the only
                difference between reference and capped endpoints is the cap)
    capped      from each snapshot, D~_theta = GainCap(D_theta, kappa, t0) to t = 0, for every kappa
    probe       the first --n_keep seeds once more, D_theta unchanged from sigma = 80, logging the top Jacobian
                eigenvalue g(sigma) along the way (does D_theta ever have gain > 1, i.e. anything to cap?)

Sampling never reads the training set. After sampling, outside the sampler (allowed: offline evaluation), every
endpoint gets: classifier label, nearest training image NN1 and rho = d(x, NN1) / |NN1 - NN2| (memorisation),
distance to its reference endpoint, and the cap's own diagnostics (fraction of capped calls that were active,
mean 1 - rho_t, frozen half-gap Delta, gain g at the onset).

One process = one shard; run shards in parallel on Modal (README, "Gain-capped sampler"):
    python experiments/fmnist/cap_sweep.py --run experiments/sd_out/fmnist/s2c2 --seed0 0 --n 1024
Writes <run>/gaincap/shard_<seed0>.pt. Aggregate with cap_analyze.py.
"""

import argparse
import math
import os
import time

import torch

import classifier as C
import store
from esf import EmpiricalScore, load_reference
from gaincap import GainCap
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule
from sample import load_run

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--seed0", type=int, default=0)
p.add_argument("--n", type=int, default=1024)
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--r0", type=float, nargs="+", default=None,
               help="onsets sqrt(t0) (default 12 log-spaced in [0.35, 18.5]; sigma = 80 = 'throughout' is always added)")
p.add_argument("--ode_steps", type=int, default=24, help="Heun steps from each onset to t = 0")
p.add_argument("--prefix_steps", type=int, default=32, help="Heun steps of the shared prefix from 80 to the smallest onset")
p.add_argument("--rank", type=int, default=1, help="cap the top-r Jacobian directions (gaincap.GainCap rank)")
p.add_argument("--n_power", type=int, default=1, help="power iterations per capped call (warm-started)")
p.add_argument("--n_power_init", type=int, default=8, help="power iterations on the first capped call (cold start)")
p.add_argument("--delta", choices=["onset", "running"], default="onset", help="freeze the learned half-gap at t0 or not")
p.add_argument("--n_keep", type=int, default=64, help="save images and the g(sigma) probe for this many seeds")
p.add_argument("--clf_dir", default=None, help="dir with classifier.pt (default <run>; trained by train.py)")
p.add_argument("--batch", type=int, default=64, help="trajectories per capped batch (~40 MB each on CPU for the JVP/VJP graph)")
p.add_argument("--out", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # fp32 JVPs and distances
out = a.out or os.path.join(a.run, "gaincap")
model, cfg = load_run(a.run, dev)
model.requires_grad_(False)  # JVP/VJP are w.r.t. x only; a weight graph would cost ~4x the memory
if cfg.get("cond") == "label":
    print("[cap] label-conditional run: sampling unconditionally (null token)")
D = lambda x, t: model.denoiser(x, t)
r0s = sorted(a.r0) if a.r0 else torch.logspace(math.log10(0.35), math.log10(18.5), 12).tolist()
onsets = r0s + [SIGMA_MAX]
print(f"[cap] seeds {a.seed0}..{a.seed0 + a.n - 1}  kappa={a.kappa}  onsets={len(onsets)} "
      f"(r0 {r0s[0]:.2f}..{r0s[-1]:.2f} + throughout)  rank={a.rank}  n_power={a.n_power}/{a.n_power_init}  delta={a.delta}  "
      f"device={dev}", flush=True)

seeds = torch.arange(a.seed0, a.seed0 + a.n)
Z = torch.cat([torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(int(s))) for s in seeds])


def batched(fn, x):
    return torch.cat([fn(x[i:i + a.batch]) for i in range(0, len(x), a.batch)])


def run_plain(x, sig):
    return batched(lambda xx: sample_ode(D, len(xx), sigmas=sig, x_init=xx.to(dev), device=dev).cpu(), x)


def run_capped(x, sig, kappa, t0):
    """Capped ODE per batch; returns endpoints and per-seed cap diagnostics."""
    xs, diag = [], {"active": [], "shrink": [], "delta": [], "g0": []}
    for i in range(0, len(x), a.batch):
        cap = GainCap(D, t0=t0, kappa=kappa, rank=a.rank, n_power=a.n_power, n_power_init=a.n_power_init, delta_mode=a.delta,
                      seed=a.seed0 + i, log=True)
        xs.append(sample_ode(cap, len(x[i:i + a.batch]), sigmas=sig, x_init=x[i:i + a.batch].to(dev), device=dev).cpu())
        rho = torch.stack([tr["rho"] for tr in cap.trace])                      # [calls, B] ([calls, B, r] if rank > 1)
        top = (lambda z: z) if a.rank == 1 else (lambda z: z[:, 0])             # delta / g0: top direction
        rho = rho if a.rank == 1 else rho.amin(-1)                              # strongest shrink over directions
        diag["active"].append((rho < 1).float().mean(0))
        diag["shrink"].append((1 - rho).mean(0))
        diag["delta"].append(top(cap.trace[-1]["delta"]))  # frozen half-gap (nan: never saw g > 1)
        diag["g0"].append(top(cap.trace[0]["g"]))
        if i == 0 and dev.type == "cuda":
            print(f"[cap] peak GPU memory after the first capped batch of {len(x[:a.batch])}: "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    return torch.cat(xs), {k: torch.cat(v).half() for k, v in diag.items()}


t_start = time.time()
# shared D_theta prefix from sigma_max with a snapshot at every onset
sig = sorted(set(sigma_schedule(a.prefix_steps, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
snaps, x = {SIGMA_MAX: Z * SIGMA_MAX}, Z * SIGMA_MAX
for s0, s1 in zip(sig[:-1], sig[1:]):
    x = run_plain(x, [s0, s1])
    for r in r0s:
        if abs(s1 - r) < 1e-9:
            snaps[r] = x
print(f"[cap] D_theta prefix done ({time.time() - t_start:.0f}s)", flush=True)

ends = {"ref": [], **{k: [] for k in a.kappa}}
diags = {k: [] for k in a.kappa}
for r0 in onsets:
    sched = sigma_schedule(a.ode_steps, SIGMA_MIN, r0)
    ends["ref"].append(run_plain(snaps[r0], sched))
    for kp in a.kappa:
        xo, dg = run_capped(snaps[r0], sched, kp, r0 * r0)
        ends[kp].append(xo)
        diags[kp].append(dg)
    print(f"[cap] onset r0={r0:6.2f} done ({time.time() - t_start:.0f}s)", flush=True)

# probe: g(sigma) along D_theta trajectories of the first n_keep seeds (kappa=None: measure, never cap)
probe = GainCap(D, t0=SIGMA_MAX ** 2, kappa=None, n_power=a.n_power, n_power_init=a.n_power_init, log=True)
sample_ode(probe, a.n_keep, sigmas=sigma_schedule(a.ode_steps + 8), x_init=(Z[:a.n_keep] * SIGMA_MAX).to(dev), device=dev)
probe_g = {"sigma": torch.tensor([tr["sigma"] for tr in probe.trace]), "g": torch.stack([tr["g"] for tr in probe.trace])}
print(f"[cap] sampling done ({time.time() - t_start:.0f}s); offline evaluation", flush=True)

# ------------------------------------------------------------------ offline evaluation (training set used here only)
Y, labels = load_reference(cfg["class_idx"])
esf = EmpiricalScore(Y, labels, cfg["k"], dev)  # nearest-neighbour metrics only; never a denoise_fn
clf, _ = C.load_classifier(a.clf_dir or a.run, dev)


@torch.no_grad()
def stats(xo):
    d, idx = batched(lambda xx: torch.cat([v.float() for v in esf.nearest(xx.to(dev), 2)], 1).cpu(), xo).split(2, 1)
    idx = idx.long()
    d12 = (esf.Y[idx[:, 0].to(dev)] - esf.Y[idx[:, 1].to(dev)]).norm(dim=1).cpu()
    logits = batched(lambda xx: clf(xx.clamp(-1, 1).to(dev)).cpu(), xo)
    return {"nn1": idx[:, 0].int(), "rho": (d[:, 0] / d12.clamp_min(1e-8)).half(), "d1": d[:, 0].half(),
            "d2": d[:, 1].half(), "pred": logits.argmax(1).to(torch.int8), "prob": logits.softmax(1).half()}


def keep(xo):
    return ((xo[:a.n_keep, 0, 2:-2, 2:-2].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


cells = ["ref"] + [f"cap_k{k:g}" for k in a.kappa]
res = {"seeds": seeds, "cells": cells, "kappa": a.kappa, "onsets": onsets, "classes": cfg["classes"],
       "class_idx": cfg["class_idx"], "args": vars(a), "probe": probe_g}
for key in ["nn1", "rho", "d1", "d2", "pred", "prob", "img", "move"]:
    res[key] = []
for c, k in zip(cells, ["ref"] + a.kappa):
    rows = {key: [] for key in ["nn1", "rho", "d1", "d2", "pred", "prob", "img", "move"]}
    for o in range(len(onsets)):
        xo = ends[k][o]
        st = stats(xo)
        for key in st:
            rows[key].append(st[key])
        rows["img"].append(keep(xo))
        rows["move"].append((xo - ends["ref"][o]).flatten(1).norm(dim=1).half())  # distance to the reference endpoint
    for key in rows:
        res[key].append(torch.stack(rows[key]))
res = {key: (torch.stack(v) if isinstance(v, list) and v and torch.is_tensor(v[0]) else v) for key, v in res.items()}
res["cap"] = {f"cap_k{k:g}": {key: torch.stack([dg[key] for dg in diags[k]]) for key in diags[k][0]} for k in a.kappa}
store.save_torch(res, out, f"shard_{a.seed0:06d}.pt")
print(f"[cap] wrote {out}/shard_{a.seed0:06d}.pt ({time.time() - t_start:.0f}s)")
