"""Proposal Theorem 1 with a stochastic sampler instead of the deterministic flow.

Same four-point mixture and box-averaged score S_v (h(v) = a - sqrt(v)/24). From the onset v = r^2 down to rho^2:
  ODE:  dX = -S_v(X) dv / 2                       (proposal)
  SDE:  X <- X + S_v(X) |dv| + sqrt(|dv|) xi      (reverse-time SDE, Euler-Maruyama on a log-sigma grid)
Controls: the same two samplers with the exact score s_v (both must reproduce the data: ~0 in the bridge).
Questions: does noise keep the bridge mass (or does it diffuse samples back to the modes)? Is the wrong-group rate
still e(r) when paths can cross x = 0?
"""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

a, rho = 1.0, 0.01
rng = np.random.default_rng(1)


def logp(x, v, A):
    mu = np.array([-A - a, -A + a, A - a, A + a])
    return logsumexp(-(x[:, None] - mu) ** 2 / (2 * v), axis=1)


def score(x, v, A, smooth, kappa=1 / 24):
    if smooth:
        h = a - kappa * np.sqrt(v)
        return (logp(x + h, v, A) - logp(x - h, v, A)) / (2 * h)
    mu = np.array([-A - a, -A + a, A - a, A + a]); lw = -(x[:, None] - mu) ** 2 / (2 * v)
    P = np.exp(lw - logsumexp(lw, 1, keepdims=True))
    return (P @ mu - x) / v


def run(A, r, smooth, sde, n=100000, steps=4000):
    C = rng.choice([-1, 1], n); J = rng.choice([-1, 1], n)
    x = C * A + J * a + r * rng.standard_normal(n)
    v = np.exp(np.linspace(np.log(r), np.log(rho), steps + 1)) ** 2
    for v1, v2 in zip(v[:-1], v[1:]):
        dv = v1 - v2
        if sde:
            x = x + score(x, v1, A, smooth) * dv + np.sqrt(dv) * rng.standard_normal(n)
        else:
            k1 = 0.5 * score(x, v1, A, smooth); xe = x + dv * k1
            x = x + dv * 0.5 * (k1 + 0.5 * score(xe, v2, A, smooth))
    z = x - C * A
    e = 0.5 * norm.cdf(-(A - a) / r) + 0.5 * norm.cdf(-(A + a) / r)
    # distinct-value spread inside the bridge: std of bridge samples / a
    br = np.abs(z) <= 0.95 * a
    out = dict(A=A, r=r, smooth=smooth, sde=sde, bridge=float(br.mean()), notT=float((np.abs(z) > a + 3 * rho).mean()),
               wrong=float((C * x < 0).mean()), e_r=float(e), bridge_std=float(z[br].std()) if br.any() else 0.0,
               near_mode=float((np.abs(np.abs(z) - a) < 3 * rho).mean()))
    print(f"A={A:2d} r={r:.1f} {'smooth' if smooth else 'exact '} {'SDE' if sde else 'ODE'}: bridge {out['bridge']:.4f} "
          f"(std {out['bridge_std']:.3f}) near-mode {out['near_mode']:.4f} notT {out['notT']:.4f} wrong {out['wrong']:.2e} (e(r) {e:.2e})", flush=True)
    return out


res = []
for A in [5, 30]:
    for r in [0.3, 0.7, 1.0, 2.0, 5.0]:
        for smooth in [True, False]:
            for sde in [False, True]:
                if not smooth and r not in (1.0, 5.0): continue
                res.append(run(A, r, smooth, sde))
json.dump(res, open("out/theory_sde.json", "w"), indent=1)
print("DONE", flush=True)
