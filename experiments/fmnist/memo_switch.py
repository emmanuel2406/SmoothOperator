"""Random initialisations: which training image does each smoothing timeline memorise?

For noise seeds seed0 .. seed0+n-1 (x_T = 80 z, z drawn from torch.Generator().manual_seed(seed), so a seed gives the
same start in any shard / on any device), run the exact empirical score down to each onset r0 = sqrt(t0), then a
smoother to t = 0 ("switch" protocol of onset.py). For every endpoint record its nearest training image NN1 and compare
with the exact-ESF endpoint of the same seed (the exact flow all the way down, which always memorises):

    memorised      rho = d(x, NN1) / |NN1 - NN2| < --mem_tol
      same image   NN1 == exact endpoint
      new image    NN1 != exact endpoint, split by class / group of NN1 vs the exact endpoint's
    interpolated   not memorised

Smoothers: S-PL at each --kappa, and with --smooth net the trained UNet of --run (learned smoothing).
Onsets: the 16 onsets of <run>/onset_groups/onset_switch.csv plus r0 = 80 (smoothing throughout).

One process = one shard; run shards in parallel on Modal (see README "Random initialisations"):
    python experiments/fmnist/memo_switch.py --run experiments/sd_out/fmnist/s2c2 --seed0 0 --n 1024
Writes <run>/memo/shard_<seed0>.pt (nearest-image ids, rho, classifier labels, neighbour ranks; final images for the
first --n_keep seeds). Aggregate with memo_analyze.py.
"""

import argparse
import csv
import io
import os
import time

import torch

import classifier as C
import store
from esf import EmpiricalScore, load_reference, score_source
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--onset_dir", default=None, help="sweep dir with onset_switch.csv and classifier.pt (default <run>/onset_groups)")
p.add_argument("--seed0", type=int, default=0)
p.add_argument("--n", type=int, default=1024)
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--smooth", nargs="+", default=["spl", "net"])
p.add_argument("--r0", type=float, nargs="+", default=None, help="override the onset grid")
p.add_argument("--ode_steps", type=int, default=24)
p.add_argument("--prefix_steps", type=int, default=32)
p.add_argument("--n_keep", type=int, default=64, help="save final images for this many seeds")
p.add_argument("--n_ref", type=int, default=None, help="training images per class (default all; for smoke tests)")
p.add_argument("--batch", type=int, default=512)
p.add_argument("--out", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # ESF distances need full fp32
onset_dir = a.onset_dir or os.path.join(a.run, "onset_groups")
out = a.out or os.path.join(a.run, "memo")
cfg = store.load_json(a.run, "config.json")
k = cfg["k"]
Y, labels = load_reference(cfg["class_idx"], a.n_ref)
esf = EmpiricalScore(Y, labels, k, dev)
clf, clf_acc = C.load_classifier(onset_dir, dev)

if a.r0:
    r0s = sorted(a.r0)
else:
    rows = csv.DictReader(io.StringIO(store.read_bytes(onset_dir, "onset_switch.csv").decode()))
    r0s = sorted({float(r["r0"]) for r in rows} - {SIGMA_MAX})
cells = [("spl", kp) for kp in a.kappa] if "spl" in a.smooth else []
cells += [(s, None) for s in a.smooth if s != "spl"]
names = [s if kp is None else f"spl_k{kp:g}" for s, kp in cells]
fns = [score_source(s, esf, dev, kp, a.run) for s, kp in cells]
onsets = r0s + [SIGMA_MAX]
print(f"[memo] seeds {a.seed0}..{a.seed0 + a.n - 1}  N_ref={esf.N}  cells={names}  onsets={len(onsets)} "
      f"(r0 {r0s[0]:.2f}..{r0s[-1]:.2f} + throughout)  device={dev}", flush=True)

seeds = torch.arange(a.seed0, a.seed0 + a.n)
Z = torch.cat([torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(int(s))) for s in seeds])


def batched(fn, x):
    return torch.cat([fn(x[i:i + a.batch]) for i in range(0, len(x), a.batch)])


def ode(fn, x, sig):
    return batched(lambda xx: sample_ode(fn, len(xx), sigmas=sig, x_init=xx, device=dev).cpu(), x)


@torch.no_grad()
def stats(xo, ref_nn=None):
    d, idx = batched(lambda xx: torch.cat([v.float() for v in esf.nearest(xx.to(dev), 2)], 1).cpu(), xo).split(2, 1)
    idx = idx.long()
    d12 = (esf.Y[idx[:, 0].to(dev)] - esf.Y[idx[:, 1].to(dev)]).norm(dim=1).cpu()
    logits = torch.cat([clf(xo[i:i + 1000].clamp(-1, 1).to(dev)).cpu() for i in range(0, len(xo), 1000)])
    res = {"nn1": idx[:, 0].int(), "rho": (d[:, 0] / d12.clamp_min(1e-8)).half(), "pred": logits.argmax(1).to(torch.int8)}
    if ref_nn is not None:  # neighbour rank of NN1 around the exact endpoint (1 = its nearest other training image)
        def rank(i):
            d2 = esf.sqdist(esf.Y[ref_nn[i:i + a.batch].to(dev)].reshape(-1, 1, 32, 32))
            own = d2.gather(1, idx[i:i + a.batch, :1].to(dev))
            return (d2 < own).sum(1).cpu().int()
        res["rank"] = torch.cat([rank(i) for i in range(0, len(xo), a.batch)])
    return res


def keep(xo):
    return ((xo[:a.n_keep, 0, 2:-2, 2:-2].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


t_start = time.time()
# exact prefix from sigma_max, snapshot at every onset (shared by all cells), then the exact endpoint
sig = sorted(set(sigma_schedule(a.prefix_steps, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
snaps, x = {SIGMA_MAX: Z * SIGMA_MAX}, Z * SIGMA_MAX
for s0, s1 in zip(sig[:-1], sig[1:]):
    x = ode(esf.denoise, x, [s0, s1])
    for r in r0s:
        if abs(s1 - r) < 1e-9:
            snaps[r] = x
x_exact = ode(esf.denoise, snaps[r0s[0]], sigma_schedule(a.ode_steps, SIGMA_MIN, r0s[0]))
exact = stats(x_exact)
exact["img"] = keep(x_exact)
print(f"[memo] exact prefix + endpoint done ({time.time() - t_start:.0f}s); exact memorised "
      f"{(exact['rho'].float() < 0.025).float().mean():.3f}", flush=True)

R = {key: [] for key in ["nn1", "rho", "pred", "rank", "img"]}
for name, fn in zip(names, fns):
    row = {key: [] for key in R}
    for r0 in onsets:
        xo = ode(fn, snaps[r0], sigma_schedule(a.ode_steps, SIGMA_MIN, r0))
        st = stats(xo, exact["nn1"].long())
        for key in ["nn1", "rho", "pred", "rank"]:
            row[key].append(st[key])
        row["img"].append(keep(xo))
    for key in R:
        R[key].append(torch.stack(row[key]))
    print(f"[memo] {name:10s} done ({time.time() - t_start:.0f}s)", flush=True)

res = {key: torch.stack(v) for key, v in R.items()}  # [cell, onset, seed (, 28, 28)]
res.update({"seeds": seeds, "cells": names, "onsets": onsets, "exact": exact, "classes": cfg["classes"],
            "class_idx": cfg["class_idx"], "N_ref": esf.N, "n_ref": a.n_ref, "args": vars(a)})
store.save_torch(res, out, f"shard_{a.seed0:06d}.pt")
print(f"[memo] wrote {out}/shard_{a.seed0:06d}.pt ({time.time() - t_start:.0f}s)")
