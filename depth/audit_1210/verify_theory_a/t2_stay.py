"""Referee test of Lemma 2 / Theorem 2: h = H box, stay probability = onset mass; r* = H sqrt(beta/artanh beta)."""
import math, time
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
from common import flow, flow2, vscore2, vscore, invert_monotone
t0 = time.time()
# (1) sign of the h=H field on z>0 for all v
z = np.geomspace(1e-6, 30, 4000)
worst = -np.inf
for v in np.geomspace(1e-8, 1e4, 400):
    worst = max(worst, (vscore2(z, v, 1.0) / z).max())
print("max over grid of vS^H(z)/z on z>0 (must be <0):", worst)

# (2) stay set by direct simulation: sup_v |z_v| along paths, h=1, rho=1e-3
for beta in (0.5, 0.95):
    for r in (0.25, 0.7, 1.0, 1.9):
        x0 = np.concatenate([np.linspace(-beta, beta, 41), beta * (1 + np.geomspace(1e-9, 1, 20)), -beta * (1 + np.geomspace(1e-9, 1, 20))])
        end, traj, vs = flow2(x0, r * r, 1e-6, lambda v: 1.0, n_eval=600)
        sup = np.abs(traj).max(axis=1)
        inside = np.abs(x0) <= beta
        ok = np.all(sup[inside] <= beta + 1e-12) and np.all(sup[~inside] > beta)
        radial_noninc = np.all(np.diff(np.abs(traj), axis=1) <= 1e-12)
        s = 1 / r
        formula = ndtr(-(1 - beta) * s) - ndtr(-(1 + beta) * s)
        print(f"beta {beta} r {r}: stay set == [-b,b]: {ok}; |z| nonincreasing along all paths: {radial_noninc}; formula {formula:.6f}")

# (3) r* by numeric maximisation vs closed form, incl. edge betas
P = lambda r, b: ndtr(-(1 - b) / r) - ndtr(-(1 + b) / r)
for b in (1e-3, 0.1, 0.5, 0.9, 0.95, 0.999, 0.999999):
    res = minimize_scalar(lambda r: -P(r, b), bounds=(1e-3, 20), method="bounded", options={"xatol": 1e-12})
    rs = math.sqrt(b / math.atanh(b))
    # uniqueness: count sign changes of dP/dr on a fine grid
    rr = np.geomspace(1e-3, 50, 20001); d = np.diff(P(rr, b)); sc = int((np.sign(d[1:]) != np.sign(d[:-1])).sum())
    print(f"beta {b}: numeric argmax {res.x:.6f}  closed form {rs:.6f}  P(r*) {P(rs, b):.6f}  sign changes of dP/dr: {sc}")
print("grid, beta 0.5:", np.round([P(r, 0.5) for r in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9)], 4))
print("grid, beta 0.95:", np.round([P(r, 0.95) for r in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9)], 4))

# (4) four atoms +-A +-1, h = 1: edge condition of Lemma 2 at the bridge edges of parent +A, v in [1e-6, 1.9^2]
vs = np.geomspace(1e-6, 1.9 ** 2, 3000)
for A in (2.0, 2.5, 3.0, 5.0, 10.0):
    mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
    for beta in (0.5, 0.95):
        up = np.array([vscore(np.array([A + beta]), v, mus, 1.0)[0] for v in vs])
        dn = np.array([vscore(np.array([A - beta]), v, mus, 1.0)[0] for v in vs])
        okk = (up.max() < 0) and (dn.min() > 0)
        print(f"A/H {A} beta {beta}: max vS(A+b) {up.max():.3e}  min vS(A-b) {dn.min():.3e}  edge condition holds: {okk}")
print("time", round(time.time() - t0, 1))
