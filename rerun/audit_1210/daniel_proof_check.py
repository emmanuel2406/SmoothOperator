"""Numerical checks of experiments/multifeature/PROOF_whole_example.md (team main branch, 9 December).

1. Heun in r on a geometric grid is rho x + (1-rho)(2 rho - 1)/(2 rho) D(x) + (1-rho)/(2 rho) D(x~), weights summing to 1.
2. Under nearest-pair blending with a fixed pair, the blend c = clip(u / b, -1, 1) is constant along the flow, and the
   partner's final weight follows formula (F): beta = clip(-(zeta + kappa) / (2 (h / r0 - kappa)), 0, 1).
"""
import numpy as np

rng = np.random.default_rng(0)

# 1. One Heun step against the closed form, for a random convex denoiser.
Y = rng.normal(size=(7, 5))
def D(x):
    w = np.exp(-((x - Y) ** 2).sum(1)); w /= w.sum(); return w @ Y
err = 0.0
for _ in range(200):
    x, r = rng.normal(size=5) * 3, rng.uniform(0.2, 3)
    rho = rng.uniform(0.5, 1)
    rn = rho * r
    k1 = (x - D(x)) / r
    xt = x + (rn - r) * k1
    heun = x + (rn - r) * (k1 + (xt - D(xt)) / rn) / 2
    closed = rho * x + (1 - rho) * (2 * rho - 1) / (2 * rho) * D(x) + (1 - rho) / (2 * rho) * D(xt)
    err = max(err, np.abs(heun - closed).max())
print(f"1. Heun closed form, max error {err:.1e}")

# 2. Fixed pair in 8 dimensions, Heun on a geometric grid from r0 to 1e-4.
d, kappa, h = 8, 0.5, 1.0
e = np.zeros(d); e[0] = h
y1, y2 = e.copy(), -e.copy()
m = (y1 + y2) / 2
def Dpl(x, r):
    b = 1 - kappa * r / h
    u = (x - m) @ e / h ** 2
    return m + np.clip(u / b, -1, 1) * e
worst_c, worst_beta = 0.0, 0.0
for r0 in (0.3, 0.6, 1.0, 1.5):
    rs = np.geomspace(r0, 1e-4, 4000)
    for _ in range(300):
        z = rng.normal(size=d)
        x = y1 + r0 * z
        zeta = z @ e / h
        c0 = np.clip(((x - m) @ e / h ** 2) / (1 - kappa * r0 / h), -1, 1)
        for r, rn in zip(rs[:-1], rs[1:]):
            k1 = (x - Dpl(x, r)) / r
            xt = x + (rn - r) * k1
            x = x + (rn - r) * (k1 + (xt - Dpl(xt, rn)) / rn) / 2
        c_end = np.clip(((x - m) @ e / h ** 2) / (1 - kappa * rs[-1] / h), -1, 1)
        beta_sim = (1 - c_end) / 2
        beta_F = np.clip(-(zeta + kappa) / (2 * (h / r0 - kappa)), 0, 1)
        worst_c = max(worst_c, abs(c_end - c0))
        worst_beta = max(worst_beta, abs(beta_sim - beta_F))
print(f"2. Blend constant along the flow, max change {worst_c:.1e}; formula (F) against the flow, max error {worst_beta:.1e}")

# 2b. The tail formula P(beta >= beta0) = Phi(-kappa - 2 beta0 (h / r0 - kappa)).
from math import erf, sqrt
Phi = lambda v: 0.5 * (1 + erf(v / sqrt(2)))
zeta = rng.normal(size=400_000)
worst = 0.0
for r0 in (0.3, 1.0, 1.5):
    beta = np.clip(-(zeta + kappa) / (2 * (h / r0 - kappa)), 0, 1)
    for b0 in (0.05, 0.2, 0.5, 1.0):
        worst = max(worst, abs((beta >= b0).mean() - Phi(-kappa - 2 * b0 * (h / r0 - kappa))))
print(f"2b. Tail formula against 400,000 draws, max error {worst:.4f}")
