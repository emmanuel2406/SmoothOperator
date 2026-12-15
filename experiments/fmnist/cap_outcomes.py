"""Does a gain-capped path keep or undo a coarse-group commit? Outcomes of every path, per (kappa, onset).

    python experiments/fmnist/cap_outcomes.py --run experiments/sd_out/fmnist/s2c2 --n 2048

Sampling is data-free and matches cap_record.py: x_T = 80 z (z from torch.Generator().manual_seed(seed)), one Heun PF-ODE
on sigma_schedule(steps), D_theta for t > t0 and GainCap(D_theta, kappa, t0) for t <= t0. The classifier only reads what
the sampler produced, afterwards (offline evaluation): P(group | D(x_t)) at every step and P(group | x_0) at the end.

Per seed, "own" is the coarse group of the uncapped endpoint and p_o(t) = P(other group | D(x_t)). Over the steps with
sigma <= min(r0, --sigma_eval) (the capped part; at higher noise the classifier's read of the blurry D(x_t) is near
chance: on uncapped paths it agrees with the endpoint group ~50% at sigma >= 16, 97% at sigma ~ 3), a path
  visits    the other group if max p_o >= 0.5 (its denoised estimate was classified as the other group at some step),
and ends   own (p_o(x_0) <= 0.2), hybrid (0.2 < p_o < 0.8) or other (>= 0.8).
So visited & other = commit kept, visited & hybrid = partly undone, visited & own = fully undone (a boomerang).
The uncapped path over the same steps is the control.

Writes <out>/ (default <run>/gaincap/outcomes/): p_shoe.pt (P(shoe) per step for every run), outcomes.csv.
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import classifier as C  # noqa: E402
from gaincap import GainCap  # noqa: E402
from model import SIGMA_MAX, sigma_schedule  # noqa: E402
from sample import load_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--n", type=int, default=2048)
p.add_argument("--r0", type=float, nargs="+", default=[1.48, 2.12, 3.05, 4.37, 6.27, 8.99, 12.9, 18.5, 80.0])
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--steps", type=int, default=24)
p.add_argument("--chunk", type=int, default=512)
p.add_argument("--sigma_eval", type=float, default=3.0,
               help="count visits only for sigma <= this (uncapped D(x_t) agrees with its endpoint group in >= 97%% of paths)")
p.add_argument("--groups", default="Sneaker,Sandal|Shirt,Coat", help="first group = 'shoe'")
p.add_argument("--out", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
out = a.out or os.path.join(a.run, "gaincap", "outcomes")
os.makedirs(out, exist_ok=True)
model, cfg = load_run(a.run, dev)
model.requires_grad_(False)
D = lambda x, t: model.denoiser(x, t)
clf, _ = C.load_classifier(a.run, device=dev)
classes = cfg["classes"]
shoe = [classes.index(c.strip()) for c in a.groups.split("|")[0].split(",")]
Z = torch.cat([torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(s)) for s in range(a.n)])
sig = sigma_schedule(a.steps)


@torch.no_grad()
def p_shoe(x):
    return clf(x.float().clamp(-1, 1)).softmax(1)[:, shoe].sum(1)


@torch.no_grad()
def run(make_fn):
    """Heun PF-ODE (as cap_record.heun); returns P(shoe) of D(x_t) at sigmas[0..S-1] and of x_0, shape [S+1, n]."""
    res = []
    for b in range(0, a.n, a.chunk):
        fn = make_fn()  # GainCap keeps per-sample state, so one per chunk
        x = (Z[b:b + a.chunk] * SIGMA_MAX).to(dev)
        ps = []
        for i in range(len(sig) - 1):
            s0, s1 = sig[i].item(), sig[i + 1].item()
            d = fn(x, s0 ** 2)
            ps.append(p_shoe(d))
            d0 = (x - d) / s0
            x_next = x + (s1 - s0) * d0
            if s1 > 0:
                x_next = x + (s1 - s0) * 0.5 * (d0 + (x_next - fn(x_next, s1 ** 2)) / s1)
            x = x_next
        ps.append(p_shoe(x))
        res.append(torch.stack(ps).cpu())
    return torch.cat(res, 1)


P = {"ref": run(lambda: D)}
print(f"[outcomes] {a.n} seeds, uncapped done", flush=True)
for r0 in a.r0:
    for kp in a.kappa:
        P[(kp, r0)] = run(lambda: GainCap(D, t0=r0 * r0, kappa=kp))
    print(f"[outcomes] r0={r0:g} done", flush=True)
torch.save({"p_shoe": P, "sigmas": sig, "seeds": list(range(a.n)), "kappa": a.kappa, "r0": a.r0}, os.path.join(out, "p_shoe.pt"))

# ------------------------------------------------------------------ outcome table
s_np = sig[:-1].numpy()
ref = P["ref"]
own_shoe = ref[-1] >= 0.5  # coarse group of the uncapped endpoint, per seed


def outcomes(pp, r0):
    po = torch.where(own_shoe, 1 - pp, pp)  # P(other group)
    win = torch.from_numpy((s_np <= min(r0, a.sigma_eval)) & (s_np > 0))
    peak = po[:-1][win].amax(0) if win.any() else torch.zeros(a.n)
    end = po[-1]
    v = peak >= 0.5
    f = {"own": end <= 0.2, "hybrid": (end > 0.2) & (end < 0.8), "other": end >= 0.8}
    r = {"visited": v.float().mean().item()}
    for k, m in f.items():
        r[f"end_{k}"] = m.float().mean().item()
        r[f"visited_{k}"] = (v & m).float().mean().item()
    return r


rows = []
for r0 in a.r0:
    rows.append({"cell": "ref", "kappa": "", "r0": r0, "n": a.n, **outcomes(ref, r0)})
    for kp in a.kappa:
        rows.append({"cell": f"cap_k{kp:g}", "kappa": kp, "r0": r0, "n": a.n, **outcomes(P[(kp, r0)], r0)})
with open(os.path.join(out, "outcomes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{'cell':10s} {'r0':>6s} {'visited':>8s} {'kept':>6s} {'partly':>7s} {'undone':>7s} {'hybrid':>7s} {'other':>6s}  (% of seeds)")
for r in rows:
    print(f"{r['cell']:10s} {r['r0']:6.2f} {100 * r['visited']:8.2f} {100 * r['visited_other']:6.2f} "
          f"{100 * r['visited_hybrid']:7.2f} {100 * r['visited_own']:7.2f} {100 * r['end_hybrid']:7.2f} {100 * r['end_other']:6.2f}")
print(f"[outcomes] wrote {out}/p_shoe.pt and outcomes.csv", flush=True)
