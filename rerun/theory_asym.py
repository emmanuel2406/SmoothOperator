"""Proposal Theorem 1 without symmetry.

The proposal's wrong-group bound uses oddness of the smoothed score (symmetric mixture -> x = 0 is a fixed path).
check_proposal.py found wrong-group rate = e(r) exactly for every A. Here we break the symmetry three ways:
  (i)   unequal group weights  p+ in {0.7, 0.9}
  (ii)  unequal weights inside the right group (q on A+a in {0.8, 0.95})
  (iii) gap mismatch: right group half-gap aR in {0.5, 1.5, 2} while the box is tuned to a0 = 1
Same flow as the proposal: S_v(x) = [log p_v(x+h) - log p_v(x-h)]/(2h), h(v) = a0 - sqrt(v)/24, dX/dv = -S/2.
1-D deterministic flows are order preserving, so the final mass of the right group equals the onset mass to the right
of one boundary point b(r) (the onset preimage of the final group boundary). Reported:
  wrong   = share of samples whose final group differs from their component's group
  e_zero  = onset error of threshold 0 (the symmetric answer), e_bayes = onset Bayes error, e_b = onset error at b(r)
  mass+   = final share in the right group vs its data weight p+
  bridge  = per-group share of samples in their group's central part |z| <= 0.95 a_g
"""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.optimize import brentq

rho, a0 = 0.01, 1.0
rng = np.random.default_rng(0)


def make(A, pR, aL=1.0, aR=1.0, qL=0.5, qR=0.5):
    mu = np.array([-A - aL, -A + aL, A - aR, A + aR])
    w = np.array([(1 - pR) * (1 - qL), (1 - pR) * qL, pR * (1 - qR), pR * qR])
    grp = np.array([-1, -1, 1, 1])
    return mu, w, grp


def logp(x, v, mu, w):
    return logsumexp(-(x[:, None] - mu) ** 2 / (2 * v) + np.log(w), axis=1)


def flow(x, r, mu, w, steps=3000, kappa=1 / 24):
    sg = np.exp(np.linspace(np.log(r), np.log(rho), steps + 1))
    def f(x, s):
        v = s * s; h = a0 - kappa * s
        return -s * (logp(x + h, v, mu, w) - logp(x - h, v, mu, w)) / (2 * h)
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x


def run(name, A, r, n=100000, **kw):
    mu, w, grp = make(A, **kw)
    k = rng.choice(4, n, p=w); x0 = mu[k] + r * rng.standard_normal(n); C = grp[k]
    x = flow(x0.copy(), r, mu, w)
    a_g = {-1: kw.get("aL", 1.0), 1: kw.get("aR", 1.0)}
    # final group boundary: midpoint between the inner means; then its onset preimage by bisection on the flow
    bfin = 0.5 * (mu[1] + mu[2])
    grid = np.linspace(mu[1], mu[2], 8001); fg = flow(grid.copy(), r, mu, w)     # order preserving -> one crossing
    i = int(np.argmax(fg >= bfin)); b = float(grid[i])
    final_grp = np.where(x > bfin, 1, -1)
    def err(t):
        return float(sum(w[i] * (norm.cdf((t - mu[i]) / r) if grp[i] == 1 else norm.sf((t - mu[i]) / r)) for i in range(4)))
    tb = brentq(lambda t: sum(w[i] * norm.pdf((t - mu[i]) / r) * (1 if grp[i] == 1 else -1) for i in range(4)), mu[1], mu[2])
    out = dict(name=name, A=A, r=r, **kw, wrong=float((final_grp != C).mean()), e_zero=err(0.0), e_bayes=err(tb), e_b=err(b),
               b_onset=float(b), bayes_threshold=float(tb), mass_right_final=float((final_grp == 1).mean()), mass_right_data=float(w[2:].sum()))
    for g in (-1, 1):
        cen = -A if g == -1 else A
        sel = C == g
        out[f"bridge_{'L' if g < 0 else 'R'}"] = float((np.abs(x[sel] - cen) <= 0.95 * a_g[g]).mean())
        out[f"notT_{'L' if g < 0 else 'R'}"] = float((np.abs(x[sel] - cen) > a_g[g] + 3 * rho).mean())
    print(f"{name:12s} A={A} r={r:.1f} {kw}: wrong {out['wrong']:.4f} | e_zero {out['e_zero']:.4f} e_bayes {out['e_bayes']:.4f} "
          f"e_at_b {out['e_b']:.4f} (b {b:+.3f}, Bayes thr {tb:+.3f}) | mass R {out['mass_right_final']:.4f} vs data {out['mass_right_data']:.3f} | "
          f"bridge L {out['bridge_L']:.3f} R {out['bridge_R']:.3f} | notT L {out['notT_L']:.4f} R {out['notT_R']:.4f}", flush=True)
    return out


res = []
for r in [0.7, 1.0, 2.0, 3.0]:
    res.append(run("symmetric", 5, r, pR=0.5))
    for pR in [0.7, 0.9]: res.append(run("group_wt", 5, r, pR=pR))
    for qR in [0.8, 0.95]: res.append(run("within_wt", 5, r, pR=0.5, qR=qR))
    for aR in [0.5, 1.5, 2.0]: res.append(run("gap_mismatch", 5, r, pR=0.5, aR=aR))
json.dump(res, open("out/theory_asym.json", "w"), indent=1)
print("DONE", flush=True)
