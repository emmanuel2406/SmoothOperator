"""Own ODE integration of the toy samplers below the onset, compared per trajectory with the T1 pair map. Single thread."""
import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, math, time, numpy as np
from scipy.special import ndtr
a, TAU = 1.0, 0.05
t0 = time.time()
def closed_I(r0, kp, tau=TAU):
    return float(ndtr(-kp - tau * (a / r0 - kp)) - ndtr(-(2 - tau) * a / r0 + kp * (1 - tau))) if kp * r0 < a else 0.0
def D_exact(x, s, y):
    lw = -(x[:, None] - y[None]) ** 2 / (2 * s * s); lw -= lw.max(1, keepdims=True); P = np.exp(lw)
    return (P * y[None]).sum(1) / P.sum(1)
def D_aware(x, s, y, A, kp):
    D = D_exact(x, s, y)
    for m in (-A, A):
        u = (x - m) / a; ing = (np.abs(u) < 1) & (kp * s < a)
        D = np.where(ing, m + a * np.clip(u / max(1 - kp * s / a, 1e-12), -1, 1), D)
    return D
def D_nn2(x, s, y, kp):                      # esf.spl_denoise in 1D, re-implemented from its docstring
    d = np.abs(x[:, None] - y[None]); i1 = d.argmin(1); d[np.arange(len(x)), i1] = np.inf; i2 = d.argmin(1)
    y1, y2 = y[i1], y[i2]; m, e = (y1 + y2) / 2, (y1 - y2) / 2; h = np.abs(e); u = (x - m) * e / h ** 2; delta = kp * s / h
    D = m + e * np.clip(u / np.maximum(1 - delta, 1e-6), -1, 1)
    return np.where(delta >= 1, D_exact(x, s, y), D)
def integrate(Dfn, x, r0, steps=500, smin=1e-4):
    sg = np.geomspace(r0, smin, steps + 1)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        D = Dfn(x, s1); x = D + (s2 / s1) * (x - D)      # exact for constant D over the step
    return x
rng = np.random.default_rng(77); n = 4000
print("cell: closed-form I | own ODE gap-aware I, share of trajectories ending >0.02a from the pair map, max deviation | own ODE nn2 rule I, share off map, and L (leaves the pair by > tau a)")
for A in (3.0, 50.0):
    y = np.array([-A - a, -A + a, A - a, A + a])
    for kp in (0.5, 1.0):
        for r0 in (0.3, 0.6, 0.9, 1.5, 2.5):
            x0 = y[rng.integers(0, 4, n)] + r0 * rng.standard_normal(n)
            cpair = np.sign(x0) * A; z0 = np.abs(x0) - A
            if kp * r0 < a: zmap = np.where(np.abs(z0) <= a, a * np.clip(z0 / (a - kp * r0), -1, 1), np.where(z0 > a, a, -a))
            else: zmap = np.where(z0 >= 0, a, -a)
            xa = integrate(lambda x, s: D_aware(x, s, y, A, kp), x0.copy(), r0)
            xn = integrate(lambda x, s: D_nn2(x, s, y, kp), x0.copy(), r0)
            za = (xa - cpair) * np.sign(cpair); zn = (xn - cpair) * np.sign(cpair)
            Ia = np.mean(np.abs(za) < a - TAU * a); In = np.mean(np.abs(zn) < a - TAU * a); Imap = np.mean(np.abs(zmap) < a - TAU * a)
            da, dn = np.abs(za - zmap), np.abs(zn - zmap)
            print(f"A/a {int(A):2d} k {kp:3.1f} r0 {r0:3.1f}: closed {closed_I(r0, kp):.4f} map-on-same-states {Imap:.4f} | aware ODE I {Ia:.4f} off-map {np.mean(da > 0.02):.4f} maxdev {da.max():.3f} | nn2 ODE I {In:.4f} off-map {np.mean(dn > 0.02):.4f} maxdev {dn.max():.2f} L {np.mean(zn < -(a + TAU)):.4f} | {time.time() - t0:.0f}s", flush=True)
