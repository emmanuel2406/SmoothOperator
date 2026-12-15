"""Referee copy, version 2 (faster G0 integration through a lookup table).

Simplex model.  x = y0 + r z, s = D/r, a = s/sqrt(2).
l_j = -s^2/2 + s (G0 + G_j)/sqrt(2) = -a^2 + a G0 + a G_j.
w0 = 1/(1 + X exp(a G0)),  X = exp(-a^2) sum_j exp(a G_j).
F_a(b) = E_{G0} 1/(1 + exp(b + a G0)) is tabulated on a b grid; E w0 = E F_a(ln X).
"""
import math
import numpy as np
from scipy.special import expit
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.optimize import brentq

SQ2 = math.sqrt(2.0)
_G0 = np.linspace(-9.0, 9.0, 3601)
_W0 = np.exp(-_G0 ** 2 / 2)
_W0 /= _W0.sum()


def F_table(a, b_lo=-80.0, b_hi=80.0, nb=8001):
    b = np.linspace(b_lo, b_hi, nb)
    F = np.empty(nb)
    for i in range(0, nb, 500):
        F[i:i + 500] = expit(-(b[i:i + 500, None] + a * _G0[None, :])) @ _W0
    return CubicSpline(b, F)


def lnX_chunk(G, a):
    mx = G.max(axis=1)
    return -a * a + mx * a + np.log(np.exp(a * (G - mx[:, None])).sum(axis=1))


def ew0_curve(K, s_grid, n, seed, n_batches=20, chunk_elems=2_000_000):
    """Batch means (n_batches, len(s_grid)) of E[w0 | G_1..K], common random numbers across s."""
    rng = np.random.default_rng(seed)
    s_grid = np.asarray(s_grid, float)
    tabs = [F_table(s / SQ2) for s in s_grid]
    per_batch = n // n_batches
    res = np.zeros((n_batches, len(s_grid)))
    m_chunk = max(1, int(chunk_elems // K))
    for b in range(n_batches):
        done = 0
        acc = np.zeros(len(s_grid))
        while done < per_batch:
            m = min(m_chunk, per_batch - done)
            G = rng.standard_normal((m, K))
            for i, s in enumerate(s_grid):
                lnX = np.clip(lnX_chunk(G, s / SQ2), -79.9, 79.9)
                acc[i] += tabs[i](lnX).sum()
            done += m
        res[b] = acc / per_batch
    return res


def law_s(K, q):
    return 2.0 * math.sqrt(math.log(K) + math.log(q / (1 - q)))


def crossing(s_grid, y, q):
    f = CubicSpline(s_grid, y - q)
    return brentq(f, s_grid[0], s_grid[-1])


def true_crossing(K, q, n, seed, s_lo, s_hi, n_grid=9, n_batches=20):
    s_grid = np.linspace(s_lo, s_hi, n_grid)
    res = ew0_curve(K, s_grid, n, seed, n_batches=n_batches)
    mean = res.mean(0)
    if not (mean[0] < q < mean[-1]):
        raise RuntimeError(f"bracket failed K={K} q={q}: {mean[0]:.4f} {mean[-1]:.4f}")
    s_star = crossing(s_grid, mean, q)
    # delta-method standard error: se(E w0 at crossing) / slope
    k = int(np.argmin(np.abs(s_grid - s_star)))
    sem = res.std(0, ddof=1) / math.sqrt(n_batches)
    slope = float(CubicSpline(s_grid, mean)(s_star, 1))
    return s_star, float(sem[k] / abs(slope)), s_grid, mean, sem
