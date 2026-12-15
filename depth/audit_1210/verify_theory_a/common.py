"""Independent helpers (referee). numpy/scipy only. Does not import any project code."""
import math
import numpy as np
from scipy.special import ndtr, logsumexp
from scipy.integrate import solve_ivp

def logp(x, v, mus):
    d = np.asarray(x, float)[..., None] - mus
    return logsumexp(-d * d / (2 * v), axis=-1) - 0.5 * math.log(2 * math.pi * v) - math.log(len(mus))

def post_mean(x, v, mus):
    d = np.asarray(x, float)[..., None] - mus
    lw = -d * d / (2 * v)
    lw = lw - lw.max(-1, keepdims=True)
    w = np.exp(lw); w /= w.sum(-1, keepdims=True)
    return (w * mus).sum(-1)

def vscore(x, v, mus, h):
    """v * (box score of half-width h) at x.  h = 0 -> exact score."""
    x = np.asarray(x, float)
    if h <= 1e-9:
        return post_mean(x, v, mus) - x
    return v * (logp(x + h, v, mus) - logp(x - h, v, mus)) / (2 * h)

def cdf(x, v, mus):
    return ndtr((np.asarray(x, float)[..., None] - mus) / math.sqrt(v)).mean(-1)

def flow(mus, x0, V, vend, hfun, n_eval=0, rtol=1e-10, atol=1e-12, field=None):
    """Integrate dX/dv = -1/2 S(X) from variance V down to vend (in u = ln v).
    hfun(v) -> half-width.  field(v, X) -> v*S overrides the box field.
    Returns (X_end, traj or None, v_eval or None)."""
    x0 = np.atleast_1d(np.asarray(x0, float))
    mus = np.asarray(mus, float)
    if field is None:
        f = lambda u, X: -0.5 * vscore(X, math.exp(u), mus, hfun(math.exp(u)))
    else:
        f = lambda u, X: -0.5 * field(math.exp(u), X)
    t_eval = np.linspace(math.log(V), math.log(vend), n_eval) if n_eval else None
    span = abs(math.log(V) - math.log(vend))
    sol = solve_ivp(f, (math.log(V), math.log(vend)), x0, method="DOP853", rtol=rtol, atol=atol, t_eval=t_eval,
                    first_step=min(1e-2, 0.1 * span), max_step=0.25)
    assert sol.success, sol.message
    if n_eval:
        return sol.y[:, -1], sol.y, np.exp(sol.t)
    return sol.y[:, -1], None, None

def invert_monotone(fun, target, lo, hi, npts=64, passes=4):
    """fun: increasing vectorised map. Return x with fun(x) = target by repeated grid refinement."""
    for _ in range(passes):
        xs = np.linspace(lo, hi, npts)
        ys = fun(xs)
        k = np.searchsorted(ys, target)
        if k == 0:
            return lo
        if k >= npts:
            return hi
        lo, hi = xs[k - 1], xs[k]
        ylo, yhi = ys[k - 1], ys[k]
    return lo + (target - ylo) * (hi - lo) / (yhi - ylo)

# ---------- fast two-atom {-H, H} closed-form box field ----------
def _lc(t):
    t = np.abs(t); return t + np.log1p(np.exp(-2 * t)) - math.log(2)

def vscore2(z, v, h, H=1.0):
    """v * box score for atoms {-H, H}: A_v(z) - z, A = (v/2h)[lncosh(H(z+h)/v) - lncosh(H(z-h)/v)]."""
    if h <= 1e-9:
        return H * np.tanh(H * z / v) - z
    return v * (_lc(H * (z + h) / v) - _lc(H * (z - h) / v)) / (2 * h) - z

def flow2(x0, V, vend, hfun, n_eval=0, rtol=1e-10, atol=1e-12, H=1.0):
    return flow(None, x0, V, vend, hfun, n_eval=n_eval, rtol=rtol, atol=atol,
                field=lambda v, X: vscore2(X, v, hfun(v), H))
