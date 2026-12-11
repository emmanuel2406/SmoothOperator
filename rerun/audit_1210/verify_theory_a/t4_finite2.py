"""Referee: finite-m staged sampler on hierarchy (29), node-local coordinates for precision. d0 = 1."""
import math, time, itertools
import numpy as np
from scipy.special import ndtr
from common import flow, cdf, invert_monotone
t0 = time.time()
AL, BE, BG, RHO = 0.30, 0.95, 0.97, 0.01

def run(m, c, K, s0=+1, node_sign=+1, d0=1):
    a = np.array([float(m) ** (-j) for j in range(K)])
    Hd = np.array([a[d:].sum() for d in range(K + 1)])
    sig = np.array(list(itertools.product([-1.0, 1.0], repeat=K)))          # all leaves
    path = [node_sign] if d0 == 1 else []; s = s0; signs = []
    prefixes = []                                                            # prefix signs of the node at depth d
    for d in range(d0, K):
        prefixes.append(list(path)); signs.append(s); path.append(s); s = -s
    def local(d_idx):
        d = d0 + d_idx; p = np.array(prefixes[d_idx])
        head = ((sig[:, :d] - p) * a[:d]).sum(1) if d > 0 else 0.0
        tail = (sig[:, d:] * a[d:]).sum(1)
        return (head + tail) / Hd[d]                                         # atoms in units of H_d about the node centre
    locs = [local(i) for i in range(K - d0)]
    def stage_maps(z0):
        z = np.atleast_1d(np.asarray(z0, float)); ys = []
        for i in range(K - d0):
            mu = locs[i]
            z = flow(mu, z, c * c, 1.0, lambda v: 1.0, rtol=1e-10, atol=1e-13)[0]
            ys.append(z.copy())
            if i < K - d0 - 1:
                q = cdf(z, 1.0, mu); mu2 = locs[i + 1]
                lo = np.full_like(z, -60 * c - 5); hi = np.full_like(z, 60 * c + 5)
                for _ in range(120):
                    mid = 0.5 * (lo + hi); left = cdf(mid, c * c, mu2) < q
                    lo = np.where(left, mid, lo); hi = np.where(left, hi, mid)
                z = 0.5 * (lo + hi)
        end, traj, _ = flow(locs[-1], z, 1.0, RHO ** 2, lambda v: 1.0, n_eval=200, rtol=1e-10, atol=1e-13)
        return ys, np.abs(traj).max(axis=1)
    L, R = -12 * c - 1, 12 * c + 1
    for i in range(K - d0):
        s = signs[i]; lo_t, hi_t = sorted((s * AL, s * BE))
        fun = lambda xs, i=i: stage_maps(xs)[0][i]
        L = max(L, invert_monotone(fun, lo_t, -12 * c - 1, 12 * c + 1, 24, 8))
        R = min(R, invert_monotone(fun, hi_t, -12 * c - 1, 12 * c + 1, 24, 8))
    if R <= L: return 0.0, 0.0, 0.0, True
    dev = stage_maps(np.linspace(L, R, 9)[1:-1])[1]
    leaves = locs[0][np.abs(locs[0]) <= 1 + 1e-9]
    p = ndtr((R - leaves) / c) - ndtr((L - leaves) / c)
    return float(p.mean()), float(p.min()), float(p.max()), bool((dev <= BG).all())

cases = [(3, 1.5, 3), (3, 2.0, 3), (5, 1.5, 3), (5, 2.0, 3), (5, 3.0, 3), (10, 1.5, 3), (10, 2.0, 3), (10, 3.0, 3), (1000, 1.5, 3), (1000, 2.0, 3), (1000, 100.0, 3),
         (1000, 1.5, 4), (1000, 2.0, 4), (1000, 3.0, 4), (1000, 100.0, 4), (10, 1.5, 4), (10, 2.0, 4), (10, 3.0, 4)]
for m, c, K in cases:
    res = [run(m, c, K, s0, +1) for s0 in (+1, -1)]
    print(f"m {m:5d} c {c:5.1f} K {K} (n={K-1}): source-avg P = {res[0][0]:.5f} (s0=+), {res[1][0]:.5f} (s0=-); worst leaf {min(res[0][1], res[1][1]):.5f}; final stay ok {res[0][3] and res[1][3]} | t {time.time()-t0:.0f}s", flush=True)
