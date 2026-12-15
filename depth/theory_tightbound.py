"""Tighten the friends' interpolation bound (0.089 / 0.093 guaranteed vs ~0.52 simulated).

The box-smoothed flow restricted to one group is a deterministic, odd, order-preserving 1-D map z_r -> z_end,
so P(end in bridge) = P(|z_r| < z*) exactly, where z* is the start that ends at 0.95a. z_r ~ N(+-a, r^2).
  (1) 'reduction': compute z* by integrating the isolated group's box-smoothed flow from a grid of starts
      (no sampling), compare with simulation (check_proposal.json and the friends' K = 3 table).
  (2) 'closed form' (two phases): while sqrt(v) > a the group is one log-concave blob of variance ~ v + a^2 and the
      flow contracts like a Gaussian flow, z ~ sqrt(v + a^2); below sqrt(v) = a the box ramp is linear with the
      proposal's factor (a - rho/24)/(a - sqrt(v)/24). Hence
          z* = 0.95 a * (a - a/24)/(a - rho/24) * sqrt((r^2 + a^2)/(2 a^2))   for r > a
          z* = 0.95 a * (a - r/24)/(a - rho/24)                                for r <= a
      and P = Phi((z* - a)/r) - Phi((-z* - a)/r).
  (3) large-r limit: z*/r -> 0.95 * 23/24 / sqrt(2) = 0.644, so P -> 2 Phi(0.644) - 1 = 0.48 for every r >> a
      (the onset stops mattering, as the simulations showed).
"""
import json
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp

a, rho = 1.0, 0.01


def group_flow(z, r, R=0.0, steps=4000, kappa=1 / 24):
    """isolated group: two children at +-a, each a symmetric subtree of radius R (R = 0: points)."""
    mu = np.array([-a, a]) if R == 0 else np.array([-a - R, -a + R, a - R, a + R])
    sg = np.exp(np.linspace(np.log(r), np.log(rho), steps + 1))
    lp = lambda x, v: logsumexp(-(x[:, None] - mu) ** 2 / (2 * v), axis=1)
    def f(x, s):
        v = s * s; h = a - kappa * s
        return -s * (lp(x + h, v) - lp(x - h, v)) / (2 * h)
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(z, s); ze = z + (s2 - s) * k1; z = z + (s2 - s) * 0.5 * (k1 + f(ze, s2))
    return z


def zstar_reduction(r, R=0.0):
    grid = np.linspace(0, min(3 * a + 3 * r, 40), 6001)
    end = group_flow(grid.copy(), r, R)
    i = int(np.argmax(end > 0.95 * a))
    return float(grid[i]) if i > 0 else float("nan")


def zstar_closed(r):
    lin = (a - min(r, a) / 24) / (a - rho / 24)
    return 0.95 * a * lin * (np.sqrt((r * r + a * a) / (2 * a * a)) if r > a else 1.0)


def prob(zs, r, R=0.0):
    ys = [a] if R == 0 else [a - R, a + R]
    return float(np.mean([norm.cdf((zs - y) / r) - norm.cdf((-zs - y) / r) for y in ys]))


sim = json.load(open("out/check_proposal.json"))
res = []
for key, row in sim.items():
    if row["A"] != 30: continue
    r = row["r"]; zr = zstar_reduction(r); zc = zstar_closed(r)
    out = dict(r=r, sim=row["P_bridge"], reduction=prob(zr, r), closed_form=prob(zc, r), friends_bound=0.089 if 5 <= r <= 6 else None,
               zstar_reduction=zr, zstar_closed=zc)
    res.append(out)
    print(f"r={r:4.1f}: simulated {out['sim']:.4f} | exact 1-D reduction {out['reduction']:.4f} (z* {zr:.3f}) | "
          f"closed form {out['closed_form']:.4f} (z* {zc:.3f})", flush=True)
print(f"large-r limit of the closed form: {2*norm.cdf(0.95*23/24/np.sqrt(2))-1:.4f}", flush=True)
# friends' K = 3 table: level 3 (R = 0, a = 1) and level 2 (a = 30, R = 1): rescale level 2 to a = 1, R = 1/30
for lvl, R, rr, simv in [(3, 0.0, 5.0, 0.516), (3, 0.0, 6.0, 0.516), (2, 1 / 30, 5.0, 0.520), (2, 1 / 30, 6.0, 0.524)]:
    zr = zstar_reduction(rr, R)
    print(f"friends' K=3 table, level {lvl}, r={rr}a: their simulation {simv:.3f} | reduction {prob(zr, rr, R):.4f} | "
          f"closed form {prob(zstar_closed(rr), rr, R):.4f}", flush=True)
    res.append(dict(K3_level=lvl, r=rr, R=R, sim=simv, reduction=prob(zr, rr, R), closed_form=prob(zstar_closed(rr), rr, R)))
json.dump(res, open("out/theory_tightbound.json", "w"), indent=1)
print("DONE", flush=True)
