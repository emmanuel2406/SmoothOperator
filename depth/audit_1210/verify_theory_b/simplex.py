"""Independent re-derivation of the simplex model (referee copy, written from the definitions).

Source y0 and K competitors, all mutual distances D.  x = y0 + r z.  s = D / r.
log-odds of competitor j against the source:  l_j = -s^2/2 + s (G0 + G_j)/sqrt(2).
w0 = 1 / (1 + sum_j exp(l_j)).

E w0 is estimated by Monte Carlo over (G_1..G_K) with the G0 integral done on a deterministic grid
(trapezoid rule against the Gaussian weight), so the only Monte Carlo noise is from the G_j.
"""
import math
import numpy as np
from scipy.special import expit
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

SQ2 = math.sqrt(2.0)
_G0 = np.linspace(-9.0, 9.0, 1441)
_W0 = np.exp(-_G0 ** 2 / 2)
_W0 /= _W0.sum()


def ew0_given_lnX(lnX, a):
    """E over G0 of 1/(1 + exp(lnX + a G0)) for a vector lnX."""
    out = np.empty(len(lnX))
    step = 4000
    for i in range(0, len(lnX), step):
        out[i:i + step] = expit(-(lnX[i:i + step, None] + a * _G0[None, :])) @ _W0
    return out


def ew0_curve(K, s_grid, n, seed, n_batches=20, chunk_elems=2_000_000):
    """Returns batch means, shape (n_batches, len(s_grid)), of E[w0 | G_1..K] with common random numbers across s."""
    rng = np.random.default_rng(seed)
    s_grid = np.asarray(s_grid, float)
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
                a = s / SQ2
                # log sum_j exp(a G_j), stable
                mx = G.max(axis=1)
                lse = mx * a + np.log(np.exp(a * (G - mx[:, None])).sum(axis=1))
                lnX = -s * s / 2 + lse
                acc[i] += ew0_given_lnX(lnX, a).sum()
            done += m
        res[b] = acc / per_batch
    return res


def law_s(K, q):
    """Annealed law crossing: K exp(-s^2/4) = (1-q)/q."""
    return 2.0 * math.sqrt(math.log(K) + math.log(q / (1 - q)))


def crossing(s_grid, y, q):
    """Root in s of the interpolated nondecreasing curve y(s) = q."""
    f = PchipInterpolator(s_grid, y - q)
    return brentq(f, s_grid[0], s_grid[-1])


def true_crossing(K, q, n, seed, s_lo, s_hi, n_grid=11, n_batches=20):
    s_grid = np.linspace(s_lo, s_hi, n_grid)
    res = ew0_curve(K, s_grid, n, seed, n_batches=n_batches)
    mean = res.mean(0)
    if not (mean[0] < q < mean[-1]):
        raise RuntimeError(f"bracket failed K={K} q={q}: {mean[0]:.4f} {mean[-1]:.4f}")
    s_star = crossing(s_grid, mean, q)
    # batch crossings for a standard error (each batch brackets if noise is small; fall back to delta method)
    sb = []
    for b in range(n_batches):
        yb = res[b]
        if yb[0] < q < yb[-1]:
            sb.append(crossing(s_grid, np.maximum.accumulate(yb), q))
    se = float(np.std(sb, ddof=1) / math.sqrt(len(sb))) if len(sb) > 2 else float("nan")
    return s_star, se, s_grid, mean, res.std(0, ddof=1) / math.sqrt(n_batches)
