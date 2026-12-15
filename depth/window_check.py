"""Monte-Carlo check of the proved smoothing window (slide 17).

Uniform D = {+-A +- a}, A >= 3a. VE noise with variance t (sigma = sqrt(t)).
Noise a training point to onset r = sqrt(t0), then run the probability-flow ODE
dx/dt = -1/2 * s~_t(x) down to t ~ 0 with the box-smoothed empirical score
    s~_t(x) = (log p_t(x + h_t) - log p_t(x - h_t)) / (2 h_t),   h_t = a - kappa sqrt(t)
(= the empirical score averaged over the box [x - h_t, x + h_t]).

Claim on the slide: for r/a in [0.5, 1] and kappa in [0.25, 0.5],
  valid within-pair interpolation (ends in the starting pair, >= 0.05a from both endpoints) >= 21.7%
  coarse membership error < 1.14%.
"""
import json
import numpy as np
from scipy.special import logsumexp

rng = np.random.default_rng(1)
a = 1.0


def logp(x, pts, s):
    return logsumexp(-(x[:, None] - pts[None, :]) ** 2 / (2 * s * s), axis=1)


def run(A, r, kappa, n=10000, steps=800, s_min=1e-3):
    pts = np.array([-A - a, -A + a, A - a, A + a])
    out = dict(interp=0.0, coarse_err=0.0, copy=0.0)
    for i in range(4):
        x = pts[i] + r * rng.standard_normal(n)
        sig = np.geomspace(r, s_min, steps + 1)
        for s_hi, s_lo in zip(sig[:-1], sig[1:]):
            # midpoint (RK2) in sigma: dx/dsigma = -sigma * s~
            def f(x, s):
                h = a - kappa * s
                return -s * (logp(x + h, pts, s) - logp(x - h, pts, s)) / (2 * h)
            ds = s_lo - s_hi
            xm = x + 0.5 * ds * f(x, s_hi)
            x = x + ds * f(xm, 0.5 * (s_hi + s_lo))
        c = -A if i < 2 else A
        interp = (np.abs(x - c) <= a - 0.05 * a)
        copy = np.min(np.abs(x[:, None] - pts[None, :]), 1) < 0.05 * a
        out["interp"] += interp.mean() / 4
        out["coarse_err"] += (np.sign(x) != np.sign(c)).mean() / 4
        out["copy"] += copy.mean() / 4
    return out


res = []
for A in [3.0, 5.0, 50.0]:
    for r in [0.5, 0.625, 0.75, 0.875, 1.0]:
        for kappa in [0.25, 0.375, 0.5]:
            o = run(A, r, kappa)
            res.append(dict(A=A, r=r, kappa=kappa, **{k: round(v, 4) for k, v in o.items()}))
            print(res[-1], flush=True)

# convergence check on the worst corner
for steps in [400, 2400]:
    print("steps", steps, run(3.0, 1.0, 0.5, steps=steps))

worst_interp = min(res, key=lambda d: d["interp"])
worst_coarse = max(res, key=lambda d: d["coarse_err"])
summary = dict(worst_interp=worst_interp, worst_coarse=worst_coarse,
               claim_interp_ge_0217=all(d["interp"] >= 0.217 for d in res),
               claim_coarse_lt_00114=all(d["coarse_err"] < 0.0114 for d in res))
print(json.dumps(summary, indent=1))
json.dump(dict(grid=res, summary=summary), open("out/window_check.json", "w"), indent=1)
