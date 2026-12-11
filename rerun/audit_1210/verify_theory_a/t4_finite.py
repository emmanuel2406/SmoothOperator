"""Referee: direct finite-m run of the report's staged sampler on the sign hierarchy (29), own code.
Source depth d0 = 1.  Event (31): checkpoints in alternating strips, final continuation stays in the finest bridge."""
import math, time, sys, itertools
import numpy as np
from scipy.special import ndtr
from common import flow, cdf, invert_monotone
t0 = time.time()
AL, BE, BG, RHO = 0.30, 0.95, 0.97, 0.01

def cdf_inv(q, v, mus, lo, hi):
    q = np.atleast_1d(q); lo = np.full_like(q, lo, dtype=float); hi = np.full_like(q, hi, dtype=float)
    for _ in range(200):
        mid = 0.5 * (lo + hi); left = cdf(mid, v, mus) < q
        lo = np.where(left, mid, lo); hi = np.where(left, hi, mid)
    return 0.5 * (lo + hi)

def run(m, c, K, s0=+1, node_sign=+1, exact_ode_transfer=False):
    a = np.array([m ** (-j) for j in range(K)])                 # a_1..a_K = 1, 1/m, ...
    Hd = np.array([a[d:].sum() for d in range(K + 1)])           # H_0..H_K
    mus = np.array(sorted(sum(s * aj for s, aj in zip(sig, a)) for sig in itertools.product([-1, 1], repeat=K)))
    d0 = 1; mu_node = node_sign * a[0]
    # path: centres and target strips
    centres = [mu_node]; signs = [s0]
    for d in range(d0, K - 1):
        centres.append(centres[-1] + signs[-1] * (Hd[d] - Hd[d + 1])); signs.append(-signs[-1])
    def stage_maps(x0):
        """positions at each checkpoint v = H_d^2, d = d0..K-1, and the sup deviation in the final continuation."""
        x = np.atleast_1d(np.asarray(x0, float)); ys = []
        for i, d in enumerate(range(d0, K)):
            x = flow(mus, x, (c * Hd[d]) ** 2, Hd[d] ** 2, lambda v, d=d: Hd[d], rtol=1e-10, atol=1e-14 * Hd[d])[0]
            ys.append(x.copy())
            if d < K - 1:
                va, vb = Hd[d] ** 2, (c * Hd[d + 1]) ** 2
                if exact_ode_transfer:
                    x = flow(mus, x, va, vb, lambda v: 0.0, rtol=1e-11, atol=1e-15)[0]
                else:
                    x = cdf_inv(cdf(x, va, mus), vb, mus, mus[0] - 50 * c, mus[-1] + 50 * c)
        end, traj, _ = flow(mus, x, Hd[K - 1] ** 2, (RHO * Hd[K - 1]) ** 2, lambda v: Hd[K - 1], n_eval=200, rtol=1e-10, atol=1e-14 * Hd[K - 1])
        dev = np.abs(traj - centres[-1]).max(axis=1) / Hd[K - 1]
        return ys, dev
    r = c * Hd[d0]
    L, R = mu_node - 12 * r, mu_node + 12 * r
    for i, d in enumerate(range(d0, K)):
        s = signs[i]; lo_t, hi_t = sorted((centres[i] + s * AL * Hd[d], centres[i] + s * BE * Hd[d]))
        fun = lambda xs, i=i: stage_maps(xs)[0][i]
        l = invert_monotone(fun, lo_t, mu_node - 12 * r, mu_node + 12 * r, 24, 7)
        u = invert_monotone(fun, hi_t, mu_node - 12 * r, mu_node + 12 * r, 24, 7)
        L, R = max(L, l), min(R, u)
    if R <= L:
        return 0.0, 0.0, 0.0, True
    xs = np.linspace(L, R, 9)[1:-1]; dev = stage_maps(xs)[1]; fin_ok = bool((dev <= BG).all())
    leaves = mus[np.abs(mus - mu_node) <= Hd[d0] * (1 + 1e-9)]
    p = ndtr((R - leaves) / r) - ndtr((L - leaves) / r)
    return float(p.mean()), float(p.min()), float(p.max()), fin_ok

cases = [(3, 1.5, 3), (3, 2.0, 3), (10, 1.5, 3), (10, 2.0, 3), (10, 3.0, 3), (1000, 1.5, 3), (1000, 3.0, 3), (1000, 100.0, 3),
         (1000, 1.5, 4), (1000, 2.0, 4), (1000, 3.0, 4), (10, 2.0, 4)]
for m, c, K in cases:
    res = [run(m, c, K, s0, ns) for s0, ns in ((+1, +1), (-1, +1))]
    print(f"m {m:5d} c {c:5.1f} K {K} (n={K-1}): source-avg P = {res[0][0]:.5f} (s0=+), {res[1][0]:.5f} (s0=-); worst leaf {min(res[0][1], res[1][1]):.5f}; best leaf {max(res[0][2], res[1][2]):.5f}; final stay ok {res[0][3] and res[1][3]} | t {time.time()-t0:.0f}s", flush=True)
# cross-check: exact transfer by ODE instead of CDF map
print("ODE-transfer cross-check m=10 c=2 K=3:", run(10, 2.0, 3, +1, +1, exact_ode_transfer=True)[:2])
print("time", round(time.time() - t0, 1))
