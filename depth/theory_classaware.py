"""Class-aware S-PL with per-gap onset (follow-up to theory_multiscale.py).

Same data: groups at -10 and +10, left half-gap 1, right half-gap aR in {0.5, 1, 2, 4}, rho = 0.01.
Class-blind S-PL (multiscale test) smoothed every gap, including the gap between groups, and leaked 14-34% of samples
toward the other group; one onset could not suit both group gaps.
Variants (all built from the training points; 'class-aware' also uses group labels):
  spl_blind     every gap, common onset r0 (as before)
  spl_within    only within-group gaps; between-group gap keeps the exact score; common onset r0
  spl_pergap    only within-group gaps, each switched at its own onset r0_g = beta * h_g (timing law: beta ~ 0.7)
Exact score elsewhere and before each gap's onset. Reported per group: bridge share, at-point share, outside share.
"""
import json
import numpy as np
from scipy.special import logsumexp

A, aL, rho, KAPPA = 10.0, 1.0, 0.01, 0.25
rng = np.random.default_rng(0)


def run(kind, aR, r0=None, beta=None, n=20000, steps=1200):
    y = np.array([-A - aL, -A + aL, A - aR, A + aR])
    within = [(-A, aL), (A, aR)]; between = (0.0, (y[2] - y[1]) / 2)
    gaps = within + ([between] if kind == "spl_blind" else [])
    onset = {g: (beta * g[1] if kind == "spl_pergap" else r0) for g in gaps}
    smax = max(onset.values())
    def score(x, s):
        v = s * s
        lw = -(x[:, None] - y) ** 2 / (2 * v); P = np.exp(lw - logsumexp(lw, 1, keepdims=True))
        out = (P @ y - x) / v
        dlt = KAPPA * s
        for g in gaps:
            m, h = g
            if s > onset[g] or h - dlt <= 0: continue
            # inside this gap after its onset: S-PL (middle region linear, near-point region nearest-point score)
            ing = np.abs(x - m) < h
            near = y[np.abs(x[:, None] - y[None]).argmin(1)]
            spl = np.where(np.abs(x - m) < h - dlt, (x - m) * dlt / ((h - dlt) * v), -(x - near) / v)
            out = np.where(ing, spl, out)
        return out
    k = rng.integers(0, 4, n); C = np.where(k < 2, -1, 1)
    x = y[k] + smax * rng.standard_normal(n)
    sg = np.exp(np.linspace(np.log(smax), np.log(rho), steps + 1))
    f = lambda x, s: -s * score(x, s)
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    out = dict(kind=kind, aR=aR, r0=r0, beta=beta, wrong=float((C * x < 0).mean()))
    for g, ag, nm in [(-1, aL, "L"), (1, aR, "R")]:
        z = x[C == g] - g * A
        out[f"bridge_{nm}"] = float((np.abs(z) <= 0.95 * ag).mean())
        out[f"at_point_{nm}"] = float((np.abs(np.abs(z) - ag) < 3 * rho).mean())
        out[f"outside_{nm}"] = float((np.abs(z) > ag + 3 * rho).mean())
    return out


res = []
for aR in [0.5, 1.0, 2.0, 4.0]:
    cfgs = [("spl_blind", dict(r0=0.7)), ("spl_within", dict(r0=0.3)), ("spl_within", dict(r0=0.7)), ("spl_within", dict(r0=1.5))] + \
           [("spl_pergap", dict(beta=b)) for b in (0.4, 0.7, 1.0, 1.5)]
    for kind, kw in cfgs:
        o = run(kind, aR, **kw); res.append(o)
        print(f"aR={aR:3.1f} {kind:10s} {kw}: bridge L {o['bridge_L']:.3f} R {o['bridge_R']:.3f} | at point L {o['at_point_L']:.3f} "
              f"R {o['at_point_R']:.3f} | outside L {o['outside_L']:.3f} R {o['outside_R']:.3f} | wrong {o['wrong']:.1e}", flush=True)
json.dump(res, open("out/theory_classaware.json", "w"), indent=1)
print("DONE", flush=True)
