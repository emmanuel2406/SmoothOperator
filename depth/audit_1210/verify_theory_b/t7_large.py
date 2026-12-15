"""Theorem 7 at large K by an (essentially exact) split of the competitor sum.
sum_j exp(a G_j) = tail (G_j > c, drawn exactly: count ~ Binomial(K, p_c), values = isf(p_c U)) + bulk (G_j <= c).
The bulk is a sum of ~K i.i.d. bounded-by-exp(a c) terms and is replaced by a Gaussian with the exact mean and variance
(its share of the sum and its relative sd are printed; both are tiny).  Validation: K = 5999 against brute force.
Usage: t7_large.py log10K n [lo hi]"""
import sys, math, time
import numpy as np
from scipy.special import ndtr, ndtri, log_ndtr
import simplex2 as sx

lgK = float(sys.argv[1]); n = int(sys.argv[2])
K = 10.0 ** lgK if lgK > 4 else float(int(round(10 ** lgK)))
if len(sys.argv) > 5: K = float(sys.argv[5])
lnK = math.log(K)
lo = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
hi = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0 + 0.6 / lnK
NT = 1500.0                                  # expected tail count
p_c = NT / K; c = -ndtri(p_c)
sl = 2 * math.sqrt(lnK)                      # law crossing at q = 1/2
s_grid = np.linspace(sl / hi, sl / lo, 9)
tabs = [sx.F_table(s / sx.SQ2) for s in s_grid]
rng = np.random.default_rng(31337 + int(lgK * 10))
nb = 20; per = n // nb; res = np.zeros((nb, len(s_grid)))
Nmax = int(NT + 8 * math.sqrt(NT))
t0 = time.time(); bulk_share = []
for b in range(nb):
    done = 0; acc = np.zeros(len(s_grid))
    while done < per:
        m = min(400, per - done)
        cnt = rng.binomial(int(K), p_c, size=m) if K < 9e18 else rng.poisson(NT, size=m)
        cnt = np.minimum(cnt, Nmax)
        G = -ndtri(p_c * rng.random((m, Nmax)))                 # exact draws from N(0,1) given G > c
        mask = np.arange(Nmax)[None, :] < cnt[:, None]
        zb = rng.standard_normal(m)
        for i, s in enumerate(s_grid):
            a = s / sx.SQ2
            # everything relative to exp(a c) to avoid overflow
            tail = (np.exp(a * (G - c)) * mask).sum(1)
            lm1 = a * a / 2 + log_ndtr(c - a) - log_ndtr(c) - a * c            # log E[e^{aG} | G<=c] - a c
            lm2 = 2 * a * a + log_ndtr(c - 2 * a) - log_ndtr(c) - 2 * a * c    # log E[e^{2aG} | G<=c] - 2 a c
            nbk = K - cnt
            mean_b = nbk * math.exp(lm1); var_b = nbk * max(math.exp(lm2) - math.exp(2 * lm1), 0.0)
            bulk = np.maximum(mean_b + np.sqrt(var_b) * zb, 0.0)
            lnX = -a * a + a * c + np.log(tail + bulk)
            acc[i] += tabs[i](np.clip(lnX, -79.9, 79.9)).sum()
            if b == 0 and done == 0 and i == 4:
                bulk_share = (float(np.median(bulk / (tail + bulk))), float(math.sqrt(var_b[0]) / mean_b[0]))
        done += m
    res[b] = acc / per
mean = res.mean(0); sem = res.std(0, ddof=1) / math.sqrt(nb)
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
f = CubicSpline(s_grid, mean - 0.5)
if not (mean[0] < 0.5 < mean[-1]):
    print("bracket failed", mean); sys.exit()
st = brentq(f, s_grid[0], s_grid[-1]); slope = float(f(st, 1)); k = int(np.argmin(np.abs(s_grid - st)))
se = sem[k] / abs(slope); ratio = sl / st; ser = ratio * se / st
print(f"K 1e{lgK:g} (K={K:.4g}): ratio {ratio:.5f} +- {ser:.5f}; (ratio-1) ln K = {(ratio - 1) * lnK:.4f} +- {ser * lnK:.4f}; "
      f"bulk share of the sum (median) {bulk_share[0]:.3f}, bulk relative sd {bulk_share[1]:.4f}; E w0 at r_K {float(CubicSpline(s_grid, mean)(sl)) if lo <= 1.0 else float('nan'):.4f} [{time.time()-t0:.0f}s]", flush=True)
