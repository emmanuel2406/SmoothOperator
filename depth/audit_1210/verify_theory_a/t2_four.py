"""Four atoms +-A +-1 with h = 1: edge condition of Lemma 2 and the stay set, incl. onsets beyond 1.9H."""
import math, time
import numpy as np
from scipy.special import ndtr
from common import flow, vscore
t0 = time.time()
for A in (2.5, 2.8, 3.0, 3.5, 5.0):
    mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
    for beta in (0.5, 0.95):
        out = []
        for rmax in (1.9, 3.0, 6.0):
            vs = np.geomspace(0.02, rmax ** 2, 4000)
            dn = np.array([vscore(np.array([A - beta]), v, mus, 1.0)[0] for v in vs])
            up = np.array([vscore(np.array([A + beta]), v, mus, 1.0)[0] for v in vs])
            out.append((dn.min(), up.max()))
        print(f"A/H {A} beta {beta}: (min vS(A-b), max vS(A+b)) for v in [0.02, r^2], r=1.9: ({out[0][0]:.2e},{out[0][1]:.2e}) r=3: ({out[1][0]:.2e},{out[1][1]:.2e}) r=6: ({out[2][0]:.2e},{out[2][1]:.2e})")
# direct stay probability at A = 3, compare with the two-atom formula
A = 3.0; mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
for beta in (0.5, 0.95):
    for r in (0.7, 1.0, 1.9):
        eps = np.array([-1e-7, 1e-7])
        x0 = np.concatenate([A - beta + eps, A + beta + eps, np.linspace(A - beta, A + beta, 21)])
        end, traj, vv = flow(mus, x0, r * r, 1e-6, lambda v: 1.0, n_eval=800)
        dev = np.abs(traj - A).max(axis=1)
        stays = dev <= beta + 1e-13
        print(f"A=3 beta {beta} r {r}: just outside lower/upper edges stay? {stays[0]},{stays[3]}; just inside stay? {stays[1]},{stays[2]}; all interior stay: {bool(stays[4:].all())}",
              f"formula {ndtr(-(1-beta)/r)-ndtr(-(1+beta)/r):.6f}")
print("time", round(time.time() - t0, 1))
