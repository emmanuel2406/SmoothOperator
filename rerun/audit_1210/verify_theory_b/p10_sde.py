"""Proposition 10.  Euler-Maruyama for the reverse SDE of the empirical law in variance time t = r^2:
   forward X_t = y + sqrt(t) z (dX = dW);  reverse, t decreasing:  X_{t-dt} = X_t + dt * grad log p_t(X_t) + sqrt(dt) xi,
   grad log p_t(x) = (sum_j w_j(x) y_j - x)/t,  w = softmax(-|x - y_j|^2 / 2t).
End point = nearest training point at t_end.  Compare end frequencies with w_j(x0); chi-square over cells with expected >= 5."""
import math
import numpy as np
from scipy.stats import chi2

rng = np.random.default_rng(2718)
import sys
M = 20_000; steps = 1500
CFG = [(6, 8, 1.2, 6.0, 1), (5, 3, 1.0, 1.5, 2), (10, 20, 1.0, 12.0, 3), (4, 2, 1.0, 1.0, 4)][int(sys.argv[1])]
for (N, d, scale, t0, sd) in [CFG]:
    rng = np.random.default_rng(100 + sd)
    Y = rng.standard_normal((N, d)) * scale
    src = int(rng.integers(N))
    x0 = Y[src] + math.sqrt(t0) * rng.standard_normal(d)
    lw = -((x0 - Y) ** 2).sum(1) / (2 * t0); w = np.exp(lw - lw.max()); w /= w.sum()
    gap2 = min(((Y[i] - Y[j]) ** 2).sum() for i in range(N) for j in range(i))
    ts = np.exp(np.linspace(math.log(t0), math.log(1e-6 * gap2), steps + 1))
    X = np.tile(x0, (M, 1))
    y2 = (Y ** 2).sum(1)
    for k in range(steps):
        t, dt = ts[k], ts[k] - ts[k + 1]
        L = -((X ** 2).sum(1)[:, None] - 2 * X @ Y.T + y2[None, :]) / (2 * t)
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        X = X + dt * (P @ Y - X) / t + math.sqrt(dt) * rng.standard_normal(X.shape)
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ Y.T + y2[None, :]
    end = d2.argmin(1); resid = np.sqrt(d2.min(1)).max() / math.sqrt(gap2)
    f = np.bincount(end, minlength=N) / M
    keep = w * M >= 5
    # lump the small cells
    obs = np.append(f[keep] * M, f[~keep].sum() * M); ex = np.append(w[keep] * M, w[~keep].sum() * M)
    ok = ex > 0
    stat = (((obs - ex) ** 2)[ok] / ex[ok]).sum(); dof = ok.sum() - 1
    se = np.sqrt(w * (1 - w) / M)
    print(f"N {N} d {d} t0 {t0}: w {np.round(w, 4)}\n      freq {np.round(f, 4)}\n      max |f - w| {np.abs(f - w).max():.4f}; largest binomial se {se.max():.4f};"
          f" chi2 {stat:.2f} on {dof} dof, p = {chi2.sf(stat, dof):.3f}; largest end distance / min gap {resid:.1e}", flush=True)
