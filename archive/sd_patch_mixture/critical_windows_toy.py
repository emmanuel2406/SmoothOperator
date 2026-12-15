"""Critical windows on a class tree: helicopter | cat | dog -> {labrador, poodle}.

Gaussian toy of the Stable Diffusion hierarchy experiment.  Leaves are isotropic Gaussians
N(mu_k, sigma^2 I) in R^d with equal weights; the tree has three split levels:

    L1  helicopter  vs  animal            (separation L1, largest)
    L2  cat         vs  dog               (L2)
    L3  labrador    vs  poodle            (L3, smallest)

Forward-reverse protocol (Li & Chen): draw x0 from a leaf, noise it to VE time t, then
denoise back with the exact mixture score.  Record the probability that the result keeps the
start's node at each level.  The PF-ODE (deterministic, as with DDIM in SD) and posterior
sampling (SDE, Li & Chen's theory; closed form here) are both reported.

Gaussian leaves are points at tau = t + sigma^2 (EXPERIMENTS.md, Section 1.2), so the
noise scale is r = sqrt(tau).  In SD's VP parametrisation r = sigma_t / alpha_t.

Run:  python3 archive/sd_patch_mixture/critical_windows_toy.py   -> prints a table and writes critical_windows_toy.json
"""

import json
import math
import os

import numpy as np

rng = np.random.default_rng(1)
d, sigma = 16, 0.2
L1, L2, L3 = 8.0, 3.0, 1.0
E = np.eye(d)
animal = np.zeros(d)
dog = animal + (L2 / 2) * E[1]
mu = np.stack([
    animal + L1 * E[0],          # 0 helicopter
    animal - (L2 / 2) * E[1],    # 1 cat
    dog - (L3 / 2) * E[2],       # 2 labrador
    dog + (L3 / 2) * E[2],       # 3 poodle
])
names = ["helicopter", "cat", "labrador", "poodle"]
# node of each leaf at each level: L1 {heli, animal}, L2 {heli, cat, dog}, L3 = leaf itself
node = {"L1": np.array([0, 1, 1, 1]), "L2": np.array([0, 1, 2, 2]), "L3": np.arange(4)}


def resp(x, tau):
    lw = -((x[:, None, :] - mu[None]) ** 2).sum(-1) / (2 * tau)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    return w / w.sum(1, keepdims=True)


def score(x, tau):
    w = resp(x, tau)
    return (w @ mu - x) / tau


def ode(x, tau_hi, tau_lo, steps=400):
    s = np.linspace(math.sqrt(tau_hi), math.sqrt(tau_lo), steps + 1) ** 2
    for t1, t2 in zip(s[:-1], s[1:]):
        dt = t2 - t1
        k1 = -0.5 * score(x, t1)
        k2 = -0.5 * score(x + dt * k1, t2)
        x = x + dt * 0.5 * (k1 + k2)
    return x


N = 4000
r_grid = np.geomspace(0.05, 12.0, 28)  # r = sqrt(tau)
rows = []
for start in [2, 1, 0]:  # labrador, cat, helicopter
    x0 = mu[start] + sigma * rng.standard_normal((N, d))
    for r in r_grid:
        tau = r**2
        if tau <= sigma**2:
            continue
        xt = x0 + math.sqrt(tau - sigma**2) * rng.standard_normal((N, d))
        w = resp(xt, tau)
        xf = ode(xt.copy(), tau, sigma**2)
        leaf = np.argmin(((xf[:, None] - mu[None]) ** 2).sum(-1), 1)
        row = dict(start=names[start], r=float(r))
        for lv, nd in node.items():
            same = nd == nd[start]
            row[f"ode_{lv}"] = float(np.mean(same[leaf]))
            row[f"sde_{lv}"] = float(np.mean(w[:, same].sum(1)))  # E p(node | x_t): posterior-sampling retention
        rows.append(row)


def crossing(rs, ys, lo, hi):
    """r at which the curve falls halfway from 1 to its chance level (log-linear interpolation)."""
    target = (hi + lo) / 2
    for i in range(len(ys) - 1):
        if ys[i] >= target > ys[i + 1]:
            f = (ys[i] - target) / (ys[i] - ys[i + 1])
            return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i + 1]) - math.log(rs[i]))))
    return float("nan")


chance = {"L1": 3 / 4, "L2": 1 / 2, "L3": 1 / 4}  # labrador start: P(animal), P(dog), P(labrador) under the prior
lab = [r_ for r_ in rows if r_["start"] == "labrador"]
rs = [r_["r"] for r_ in lab]
print(f"labrador start, d={d}, sigma={sigma}, separations L1={L1} L2={L2} L3={L3}")
print(f"{'r':>7} | ODE: L1 animal  L2 dog  L3 lab | SDE: L1  L2  L3")
for r_ in lab:
    print(f"{r_['r']:7.3f} |      {r_['ode_L1']:.3f}   {r_['ode_L2']:.3f}  {r_['ode_L3']:.3f} |"
          f"  {r_['sde_L1']:.3f} {r_['sde_L2']:.3f} {r_['sde_L3']:.3f}")
mid = {}
for lv, L in [("L1", L1), ("L2", L2), ("L3", L3)]:
    for kind in ["ode", "sde"]:
        rc = crossing(rs, [r_[f"{kind}_{lv}"] for r_ in lab], chance[lv], 1.0)
        mid[f"{kind}_{lv}"] = rc
    print(f"{lv}: halfway point r_ode={mid['ode_' + lv]:.3f}  r_sde={mid['sde_' + lv]:.3f}  "
          f"ratio r_ode/L={mid['ode_' + lv] / L:.3f}  r_sde/L={mid['sde_' + lv] / L:.3f}")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "critical_windows_toy.json")
with open(out, "w") as f:
    json.dump(dict(setup=dict(d=d, sigma=sigma, L=[L1, L2, L3], names=names), rows=rows, halfway=mid), f)
print("wrote", out)
