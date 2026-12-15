"""Brute-force confirmation of the A/H = 1.5 counterexample to Conjecture 6 (quadrature over the onset Gaussian)."""
import math, numpy as np
from common import flow
A, lam, rho, delta = 1.5, 0.0, 1e-3, 0.05
mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
zg = np.linspace(-7, 7, 2801); w = np.exp(-zg ** 2 / 2); w /= w.sum()
for lam in (0.0, 0.5):
    for r in (0.15, 0.3, 0.6, 0.86, 1.2, 1.9):
        if lam * r >= 1: continue
        out = []
        for leaf in (A - 1, A + 1):
            end = flow(mus, leaf + r * zg, r * r, rho * rho, lambda v: max(1 - lam * math.sqrt(v), 0.0), rtol=1e-8, atol=1e-11)[0]
            dist = np.maximum(0, np.maximum((A - 1) - end, end - (A + 1)))
            out.append(float((w * (dist > delta)).sum()))
        print(f"A/H 1.5 lam {lam} r {r}: L inner {out[0]:.4f} outer {out[1]:.4f} mean {(out[0]+out[1])/2:.4f}")
