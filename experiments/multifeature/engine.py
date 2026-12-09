"""Experiment A, engine: the ball average of the exact score with product data, one coordinate at a time.

With product data the exact log-density is a sum over coordinates, log p_v(x) = sum_j l_v(x_j), so the average of
its gradient over a ball of radius w in R^k is, in coordinate j, the average of the one-coordinate score l_v'
against the ball's one-coordinate marginal kernel (PLAN.md, "Ball, full coverage (R2b)"):

    K_k(u) ~ (1 - u^2/w^2)^((k-1)/2) on [-w, w],   Var = w^2 / (k+2);   k = 1: R1's box.

Integrating by parts once (the divergence theorem in one coordinate) turns this into a surface average,

    s_K(x) = (k/w) E_t[ t l_v(x + w t) ],   t ~ (1 - t^2)^((k-3)/2) on [-1, 1],

t being one coordinate of a uniform point on the unit sphere S^(k-1). This is simulator.Ball's estimator with the
sphere integrated exactly instead of sampled. At k = 1 the "sphere" is {-1, +1} and s_K is (l(x+w) - l(x-w)) / 2w,
r1_product.score_box, to rounding.

Two ways to evaluate it (BallKernel's mode):
  "conv" (default, every run)  the denoised position m_K = x + v s_K is K_k * m, m the posterior mean. m is
         increasing, so m_K = m(lo) + int F_k(x - y) dm(y) with F_k the kernel's CDF (an incomplete beta). Per
         score call, dm is cut into lattice cells whose masses and first moments are exact (from m and l_v), and
         the sum is a convolution with F_k on the lattice; the samples interpolate linearly. Error O(spacing^2) at
         every v: within 1e-4 of an adaptive-quadrature reference in position (out/engine_check.txt, (iii)).
  "quad" the surface form with nq Gauss-Gegenbauer nodes at every point. Exact to rounding at moderate v; at small
         v with a wide kernel (rule (ii), large k) l_v's kinks of slope 2a/v cost up to 1.5e-2 in position at
         nq = 64, so it is used only at k <= 2 (the box) and as a cross-check.

CDF engine (PLAN.md, "Engine for per-coordinate smoothers"): every coordinate follows the same strictly increasing
1-D flow map T (r0 -> rho), so each per-feature rate is a difference of Gaussian CDFs at the preimages T^-1 of the
thresholds that define it, and with independent coordinates every sample-level rate is binomial. feature_rates()
and sample_rates() give them with no sampling noise at any onset; dense_edges() finds window edges off the grid.

Stages
  check   out/engine_check.txt: k = 1 against box; the kernel's variance; m_K against an adaptive-quadrature
          reference; whole flows at a finer lattice and by quad; against simulator.Ball (Monte Carlo over the
          explicit list of all 4^k combinations) at k = 4 and 6; CDF engine against Monte Carlo
  time    one R2b run at k = 64, timed
  r2b     the ball at full coverage, radius rules (i) and (ii), plus per-feature box from the same starts as the
          reference; k in {4, 16, 64}, A in {3, 5, 10}, R2a's onset grid and starting points (common random
          numbers with R2a). Raw final positions to out/raw/r2b/ (float32). Then the CDF engine at every R2b
          setting and onset, and window edges off the grid: out/r2b_engine.json
  l2      L2: the window at k = 64 for A/a in {1.5, 2} (and 3 for reference), per-feature box and both ball
          rules, by the CDF engine: out/l2_engine.json

  python3 experiments/multifeature/engine.py --stage check
  caffeinate -i python3 experiments/multifeature/engine.py --stage r2b --resume
  python3 experiments/multifeature/engine.py --stage l2
  python3 experiments/multifeature/engine.py --stage r2b_engine   # the engine part of r2b alone

Uses simulator.py's data model (start, means), integrator (integrate), metrics (metrics, score_raw) and raw format
(save_raw) by import; edits nothing there.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import functools
import json
import math
import time
from multiprocessing import Pool

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import betainc, ndtr
from scipy.stats import binom

import r1_product as r1
import simulator as sim
from r1_product import DELTA, EPS, RHO, a, means

OUT = sim.OUT
NQ = 64                                   # quadrature nodes in t (pairs +-t: NQ/2 evaluations of l_v per side)
TABLE_FRAC = 1 / 160                      # conv lattice spacing as a share of ell
R2B_KS, R2B_AS, R2B_RULES = (4, 16, 64), (3.0, 5.0, 10.0), (1, 2)
R2B_SMOOTHERS = ("ball1", "ball2", "box")
L2_K, L2_AS = 64, (1.5, 2.0, 3.0)
C_HEAD = 0.1
TAG_R2A = sim.TAG["r2a"]                  # R2b starts from R2a's points
TAG_ENGINE = 21


# ------------------------------------------------------------------ the kernel
def h_box(v, a_ref=a):
    return a_ref - math.sqrt(v) / 24


def radius(v, k, rule, a_ref=a):
    """rule 1: w = h(v), the box half-width; rule 2: w = h(v) sqrt((k+2)/3), the box's per-coordinate variance."""
    h = h_box(v, a_ref)
    return h if rule == 1 else h * math.sqrt((k + 2) / 3)


def kernel_pdf(u, w, k):
    """K_k(u): the density of one coordinate of a uniform point in the ball of radius w in R^k."""
    t = np.asarray(u, float) / w
    al = (k - 1) / 2
    c = math.exp(math.lgamma(al + 1.5) - math.lgamma(0.5) - math.lgamma(al + 1)) / w
    return np.where(np.abs(t) < 1, c * np.clip(1 - t * t, 0, None) ** al, 0.0)


@functools.lru_cache(maxsize=None)
def sphere_nodes(k, nq=NQ):
    """Positive nodes t_i and single-node weights W_i (the full rule over +-t_i sums to 1) for the density of one
    coordinate of a uniform point on S^(k-1), proportional to (1 - t^2)^((k-3)/2): Gauss-Gegenbauer by Golub-Welsch.
    k = 1: the two points +-1; k = 2: Gauss-Chebyshev."""
    if k == 1:
        return np.array([1.0]), np.array([0.5])
    if nq % 2:
        raise ValueError("nq must be even (nodes in pairs +-t)")
    if k == 2:
        t = np.cos((2 * np.arange(1, nq + 1) - 1) * math.pi / (2 * nq))
        W = np.full(nq, 1 / nq)
    else:
        beta = (k - 3) / 2
        n = np.arange(1, nq, dtype=float)
        off = np.sqrt(n * (n + 2 * beta) / ((2 * n + 2 * beta - 1) * (2 * n + 2 * beta + 1)))
        J = np.diag(off, 1) + np.diag(off, -1)
        t, V = np.linalg.eigh(J)
        W = V[0] ** 2
        W /= W.sum()
    pos = t > 0
    o = np.argsort(t[pos])
    return t[pos][o], W[pos][o]


def kernel_score(x, v, mu, k, w, nq=NQ):
    """s_K(x) = (k/w) E_t[t l_v(x + w t)], elementwise. mu: the four values (4,) or one row per column (cols, 4)."""
    t, W = sphere_nodes(k, nq)
    s = np.zeros_like(x, dtype=float)
    for ti, Wi in zip(t, W):
        s += (Wi * ti) * (r1.logp(x + w * ti, v, mu) - r1.logp(x - w * ti, v, mu))
    return (k / w) * s


def kernel_cdf(u, w, k):
    """F_k(u) = P(U <= u) for U ~ K_k on [-w, w]: the regularized incomplete beta I_{(1+u/w)/2}((k+1)/2, (k+1)/2)."""
    al = (k - 1) / 2
    return betainc(al + 1, al + 1, np.clip((1 + np.asarray(u, float) / w) / 2, 0, 1))


def posterior(y, v, mu):
    """Posterior mean m(y) = E[mu | y] and l_v(y) = log sum_i exp(-(y - mu_i)^2 / 2v) for equal weights."""
    q = -((y[:, None] - mu) ** 2) / (2 * v)
    mx = q.max(1)
    e = np.exp(q - mx[:, None])
    Z = e.sum(1)
    return (e @ mu) / Z, mx + np.log(Z)


def conv_lattice(lo, hi, v, mu, k, w, d):
    """m_K = K_k * m on a lattice of spacing d covering [lo, hi], with no quadrature of the sharp posterior: since
    m is increasing, m_K(x) = m(y0) + int F_k(x - y) dm(y). The measure dm is cut into lattice cells; each cell's
    mass (m at its ends) and first moment (int (y - y_j) dm = d (m_{j+1} - cell midpoint) - v (l_{j+1} - l_j),
    from m = y + v l') are exact and are shared between the two end nodes so that both are kept (cloud in cell).
    The sum over nodes is a discrete convolution with F_k sampled on the lattice. Error O(d^2 max|K'|) per unit
    mass at any v. The lattice extends w beyond [lo, hi] on both sides, so mass outside it lies where F is 0 or 1.
    Returns (lattice, m_K)."""
    y0 = lo - w - 2 * d
    n = int(math.ceil((hi + w + 2 * d - y0) / d)) + 1
    y = y0 + d * np.arange(n)
    m, lp = posterior(y, v, mu)
    c = np.diff(m)
    mom = d * (m[1:] - (y[:-1] + y[1:]) / 2) - v * np.diff(lp)
    pos = c > 1e-300
    theta = np.full(len(c), 0.5)
    theta[pos] = np.clip(mom[pos] / (c[pos] * d), 0, 1)
    ct = np.zeros(n)
    ct[:-1] += c * (1 - theta)
    ct[1:] += c * theta
    Lw = int(math.ceil(w / d))
    G = kernel_cdf(np.arange(-Lw, Lw + 1) * d, w, k)
    idx = np.arange(n)
    C = np.concatenate([[0.0], np.cumsum(ct)])
    cv = np.convolve(ct, G) if len(G) < 64 else fftconvolve(ct, G)
    mK = m[0] + cv[idx + Lw] + C[np.clip(idx - Lw, 0, n)]
    return y, mK


class BallKernel:
    """The ball average of the exact score at full coverage, per coordinate (module docstring). mu: (4,) shared by
    every column, or (cols, 4) one row per column (R2c: columns are grouped by their row). k: the dimension of the
    ball (all columns of x). a_ref: the length h(v) is built from (h = a_ref - sqrt(v)/24); w_fn: optional
    w_fn(v) -> radius, overriding rule and a_ref.
    mode "conv" (default): per call, m_K on a lattice by conv_lattice over the range of x, interpolated linearly;
    spacing d = ell * frac, ell = sqrt(Var K + (v/gap)^2), the narrowest scale of m_K. mode "quad": the surface form
    with nq Gauss nodes at every point (accurate at moderate v; at small v with a wide kernel its error is O(nq^-2)
    in position, out/engine_check.txt). k <= 2 always uses "quad", which at k = 1 is R1's box exactly."""

    def __init__(self, mu, k, rule, nq=NQ, mode="conv", a_ref=a, w_fn=None, frac=TABLE_FRAC):
        self.mu, self.k, self.rule, self.nq, self.mode, self.a_ref, self.w_fn, self.frac = mu, k, rule, nq, mode, a_ref, w_fn, frac
        if mu.ndim == 1:
            self.groups = [(slice(None), mu)]
        else:
            rows, inv = np.unique(mu, axis=0, return_inverse=True)
            self.groups = [(np.flatnonzero(inv.ravel() == g), rows[g]) for g in range(len(rows))]
        self.calls = self.lattice_pts = 0

    def w(self, v):
        return self.w_fn(v) if self.w_fn else radius(v, self.k, self.rule, self.a_ref)

    def __call__(self, x, v, track=False):
        w = self.w(v)
        if self.mode == "quad" or self.k <= 2:   # k <= 2: the kernel has jumps or infinite slope at +-w
            return kernel_score(x, v, self.mu, self.k, w, self.nq) if self.mu.ndim == 1 else self._quad_rows(x, v, w)
        S = np.empty_like(x)
        for cols, row in self.groups:
            xc = x[:, cols]
            gap = np.diff(np.sort(row)).max()
            ell = math.sqrt(w * w / (self.k + 2) + (v / gap) ** 2)
            grid, mK = conv_lattice(float(xc.min()), float(xc.max()), v, row, self.k, w, ell * self.frac)
            S[:, cols] = (np.interp(xc, grid, mK) - xc) / v
            self.lattice_pts += len(grid)
        self.calls += 1
        return S

    def mK(self, x, v):
        """The denoised position x + v s_K at the points x (1-D), by the current mode."""
        return x + v * self(np.asarray(x, float)[:, None], v)[:, 0]

    def _quad_rows(self, x, v, w):
        S = np.empty_like(x)
        for cols, row in self.groups:
            S[:, cols] = kernel_score(x[:, cols], v, row, self.k, w, self.nq)
        return S

    def finish(self, x):
        return None


def smoother(name, k, A, mode="conv", nq=NQ):
    """'ball1', 'ball2': the ball at full coverage with radius rule (i) or (ii); 'box': R1's per-feature box."""
    mu = means(A)
    if name == "box":
        return sim.PerFeature("box", mu)
    return BallKernel(mu, k, int(name[4]), nq=nq, mode=mode)


# ------------------------------------------------------------------ CDF engine
def flow_map(x0, r0, S, spe=100):
    """The 1-D flow map T applied to the starting points x0 (1-D array): integrate with simulator.integrate."""
    x, _ = sim.integrate(np.asarray(x0, float)[:, None], r0, S, spe)
    return x[:, 0]


FEATURE_CLASSES = tuple(sim.STATE_NAMES) + ("other", "off", "near", "mem", "wrong") + tuple(f"interp_{L:g}" for L in r1.LEVELS)


def feature_class(x, A):
    """The per-feature classes of one final position x for a source in the positive group, from
    simulator.feature_states (the one definition of a feature's state; nothing is decided here): one indicator per
    state (settled, in between, displaced, between the groups, off outward, inside the other group), then other
    (source loss), off (validity loss: between the groups or outward), near (settled on either side, 0.05a), mem
    (3 rho), wrong (other side), interp_L (in between at level L). Every feature may count as in between (no pair)."""
    side = np.array([[x > 0]])
    F = sim.feature_states(np.array([[abs(x) - A]]), side)
    st = int(F["state"][0, 0])
    return tuple(int(st == c) for c in range(len(sim.STATE_NAMES))) + \
        (int(st == sim.OTHER), int(F["off"][0, 0]), int(F["settled_any"][0, 0]), int(F["mem"][0, 0]), int(not side[0, 0])) + \
        tuple(int(F["lev"][L][0, 0]) for L in r1.LEVELS)


@functools.lru_cache(maxsize=None)
def class_boundaries(A, step=1e-3):
    """Every position where feature_class changes, found from the scorer alone: a scan of [-(A+a+3), A+a+3] with the
    given step (offset off any round number), then 50 bisections of each change. Returns (taus, classes) with
    classes[i] the class tuple on the interval between taus[i-1] and taus[i] (classes[0] below taus[0], classes[-1]
    above the last). Intervals narrower than the step would be missed; the narrowest the scorer defines is 6 rho."""
    xs = np.arange(-(A + a + 3), A + a + 3, step) + step * 0.3183
    cl = [feature_class(x, A) for x in xs]
    taus, classes = [], [cl[0]]
    for i in range(1, len(xs)):
        if cl[i] != cl[i - 1]:
            lo, hi = xs[i - 1], xs[i]
            for _ in range(50):
                mid = (lo + hi) / 2
                if feature_class(mid, A) == cl[i - 1]:
                    lo = mid
                else:
                    hi = mid
            taus.append((lo + hi) / 2)
            classes.append(cl[i])
    return np.array(taus), tuple(classes)


def preimages(taus, r0, S, A, spe=100, G=2001, sub=65, rounds=2):
    """T^-1(tau) for every tau, T strictly increasing: a grid of G starting points over the sources +- 7.5 r0 (the
    Gaussian mass beyond is below 1e-13), then `rounds` refinements of each bracket with `sub` points (bracket width
    at the end: 15 r0 / (G-1) / (sub-1)^rounds, 2e-5 at r0 = 12), linear inside. +-inf where tau is outside T's
    range on the grid."""
    lo, hi = -(A + a) - 7.5 * r0, (A + a) + 7.5 * r0
    xs = np.linspace(lo, hi, G)
    Ts = np.maximum.accumulate(flow_map(xs, r0, S, spe))
    pre = np.empty(len(taus))
    br = {}
    for i, tau in enumerate(taus):
        if tau <= Ts[0]:
            pre[i] = -np.inf
        elif tau >= Ts[-1]:
            pre[i] = np.inf
        else:
            j = int(np.searchsorted(Ts, tau))
            br[i] = (xs[j - 1], xs[j], Ts[j - 1], Ts[j])
    for _ in range(rounds):
        if not br:
            break
        ids = list(br)
        pts = np.concatenate([np.linspace(br[i][0], br[i][1], sub) for i in ids])
        Tp = flow_map(pts, r0, S, spe).reshape(len(ids), sub)
        for i, row, P in zip(ids, Tp, pts.reshape(len(ids), sub)):
            row = np.maximum.accumulate(row)
            j = int(np.clip(np.searchsorted(row, taus[i]), 1, sub - 1))
            br[i] = (P[j - 1], P[j], row[j - 1], row[j])
    for i, (x1, x2, t1, t2) in br.items():
        pre[i] = x1 if t2 <= t1 else x1 + (taus[i] - t1) / (t2 - t1) * (x2 - x1)
    return pre


def feature_rates(A, r0, S, spe=100):
    """Per-feature class probabilities, averaged over the four source values (by symmetry, the two in the positive
    group): every class of feature_class, and kept = neither other nor off (the feature's share of a loss-free
    sample). The classes and their boundaries come from simulator.score_raw (class_boundaries); this function
    only adds up Gaussian probability over the intervals between the preimages of the boundaries."""
    taus, classes = class_boundaries(A)
    pre = np.concatenate([[-np.inf], preimages(taus, r0, S, A, spe), [np.inf]])
    out = {f: 0.0 for f in FEATURE_CLASSES + ("kept",)}
    for y in (A - a, A + a):
        cdf = ndtr((pre - y) / r0)
        for i, c in enumerate(classes):
            p = float(cdf[i + 1] - cdf[i]) / 2
            d = dict(zip(FEATURE_CLASSES, c))
            for f in FEATURE_CLASSES:
                out[f] += p * d[f]
            out["kept"] += p * (1 - d["other"]) * (1 - d["off"])
            if d["interp_0.5"] != d["in_between"] or (d["interp_0.5"] and (d["other"] or d["off"])):
                raise AssertionError("scorer: in-between count and level 0.5 disagree, or in between with a loss")
    out["preimages"] = dict(zip([float(t) for t in taus], [float(p) for p in pre[1:-1]]))
    return out


def sample_rates(p, k, c=C_HEAD):
    """Sample-level rates for k independent features with per-feature rates p (feature_rates): source loss,
    validity loss, loss-free, P(f >= c and neither loss), P(at least one and neither loss), E[f; neither loss],
    copy (every feature settled; with every combination present any settled sample is a copy)."""
    j = max(1, int(math.ceil(c * k - 1e-9)))
    kept, pi = p["kept"], p["interp_0.5"]
    q = pi / kept if kept > 0 else 0.0
    return dict(source_loss=1 - (1 - p["other"]) ** k, validity_loss=1 - (1 - p["off"]) ** k, loss_free=kept ** k,
                pc=kept ** k * float(binom.sf(j - 1, k, q)), p1=kept ** k * (1 - (1 - q) ** k),
                Ef_lf=pi * kept ** (k - 1), copy_near=p["near"] ** k)


def window_ok(sr):
    return sr["source_loss"] <= EPS and sr["validity_loss"] <= EPS and sr["pc"] >= 0.5


def engine_point(t):
    """One CDF-engine evaluation: (A, k, smoother, r0) -> per-feature and sample-level rates, at the k of the
    smoother and, for box (whose map does not depend on k), at every k in ks."""
    A, k, sm, r0, ks = t
    t0 = time.time()
    p = feature_rates(A, r0, smoother(sm, k, A))
    return dict(A=A, k=k, smoother=sm, r0=r0, feature=p, sample={str(kk): sample_rates(p, kk) for kk in ks},
                sample_any={str(kk): sample_rates(p, kk, c=1e-9)["pc"] for kk in ks}, seconds=round(time.time() - t0, 2))


def _crossing(r_a, r_b, ya, yb, thr):
    """log r0 at which a curve crosses thr between two onsets, linear in log r0."""
    if ya == yb:
        return math.sqrt(r_a * r_b)
    t = min(1.0, max(0.0, (thr - ya) / (yb - ya)))
    return math.exp(math.log(r_a) + t * (math.log(r_b) - math.log(r_a)))


def edges_from_curve(curve):
    """Window edges from a dense curve of sample_rates (sorted by r0): the longest run of onsets passing all three
    criteria, each end placed where the failing criterion crosses its threshold, interpolated linearly in log r0
    (losses on a log scale, P(f >= c, no loss) on a logit scale). Returns dict(lo, hi, open_at_lo, open_at_hi)."""
    ok = [window_ok(c) for c in curve]
    if not any(ok):
        return dict(lo=None, hi=None, open_at_lo=False, open_at_hi=False)
    best, i = (0, 0, 0), 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
            best = max(best, (j - i + 1, i, j))
            i = j + 1
        else:
            i += 1
    _, i0, i1 = best
    lg = lambda p: math.log(max(p, 1e-300))
    lt = lambda p: math.log(max(p, 1e-15) / max(1 - p, 1e-15))
    def cross(fail, good):
        f, g = curve[fail], curve[good]
        xs = []
        if f["source_loss"] > EPS:
            xs.append(_crossing(f["r0"], g["r0"], lg(f["source_loss"]), lg(g["source_loss"]), math.log(EPS)))
        if f["validity_loss"] > EPS:
            xs.append(_crossing(f["r0"], g["r0"], lg(f["validity_loss"]), lg(g["validity_loss"]), math.log(EPS)))
        if f["pc"] < 0.5:
            xs.append(_crossing(f["r0"], g["r0"], lt(f["pc"]), lt(g["pc"]), 0.0))
        return xs
    lo = curve[0]["r0"] if i0 == 0 else max(cross(i0 - 1, i0))
    hi = curve[-1]["r0"] if i1 == len(ok) - 1 else min(cross(i1 + 1, i1))
    return dict(lo=lo, hi=hi, open_at_lo=i0 == 0, open_at_hi=i1 == len(ok) - 1)


def dense_edges(settings, pool, n=36):
    """settings: list of (A, k, smoother, lo, hi, ks). The CDF engine on n onsets geometric in [lo, hi] for every
    setting in one pool.map; for box (k-free map) the sample rates are taken at every k in ks. Returns one entry per
    (setting, k): dict(A, k, smoother, curve, lo, hi, ...)."""
    pts, idx = [], []
    for si, (A, k, sm, lo, hi, ks) in enumerate(settings):
        for r in np.geomspace(lo, hi, n):
            pts.append((A, k, sm, float(r), tuple(ks)))
            idx.append(si)
    order = sorted(range(len(pts)), key=lambda i: -pts[i][1] * math.log(pts[i][3] / RHO))
    res = [None] * len(pts)
    for i, e in zip(order, pool.map(engine_point, [pts[i] for i in order], chunksize=1)):
        res[i] = e
    out = []
    for si, (A, k, sm, lo, hi, ks) in enumerate(settings):
        ev = sorted([res[i] for i in range(len(pts)) if idx[i] == si], key=lambda e: e["r0"])
        for kk in ks:
            curve = [dict(r0=e["r0"], **e["sample"][str(kk)], p1_any=e["sample_any"][str(kk)],
                          interp=e["feature"]["interp_0.5"], other=e["feature"]["other"], off=e["feature"]["off"]) for e in ev]
            out.append(dict(A=A, k=kk, smoother=sm, curve=curve, **edges_from_curve(curve)))
    return out


# ------------------------------------------------------------------ R2b Monte Carlo
def r2b_start(k, A, ir, r0, n):
    """R2a's starting points, call for call (simulator.run_one with stage r2a, N = None, rep = 0)."""
    return sim.start(None, k, A, r0, n, np.random.default_rng([TAG_R2A, k, int(round(10 * A)), 0, 0, ir]))


def run_name(k, A, r0, sm):
    return f"k{k}_A{A:g}_Nall_rep0_r{r0:.4f}_{sm}"


def run_r2b(t):
    stage, k, A, ir, r0, sm, n, spe, raw = t
    t0 = time.time()
    x0, src = r2b_start(k, A, ir, r0, n)
    S = smoother(sm, k, A)
    x, steps = sim.integrate(x0, r0, S, spe)
    res = sim.metrics(x, src, A)
    res.update(stage=stage, k=k, A=A, N=None, rep=0, ir=ir, r0=r0, smoother=sm, n=n, steps=steps,
               seconds=round(time.time() - t0, 1), lattice_mean=(S.lattice_pts / max(S.calls, 1)) if hasattr(S, "calls") else None)
    if raw:
        sim.save_raw(stage, run_name(k, A, r0, sm), x, src, A, None)
    return res


def tasks_r2b(n, spe):
    return [("r2b", k, A, ir, r0, sm, n, spe, True) for A in R2B_AS for k in R2B_KS
            for ir, r0 in enumerate(sim.R0_GRID[A]) for sm in R2B_SMOOTHERS]


def cost(t):
    _, k, A, ir, r0, sm, n, spe, raw = t
    return (k if sm == "box" else 8 + k / 4) * math.log(r0 / RHO)


def rkey(r):
    return (r["k"], r["A"], round(r["r0"], 9), r["smoother"])


def run_grid(args):
    path = os.path.join(OUT, "r2b_runs.json")
    tasks = tasks_r2b(args.n, args.steps_per_efold)
    runs = []
    if os.path.exists(path) and not (args.resume or args.fresh):
        raise SystemExit(f"{path} exists: --resume adds the missing runs, --fresh overwrites it")
    if args.resume and os.path.exists(path):
        prev = json.load(open(path))
        if (prev["config"]["n"], prev["config"]["steps_per_efold"]) != (args.n, args.steps_per_efold):
            raise SystemExit(f"{path} was made with another --n or --steps_per_efold")
        runs = prev["runs"]
        have = {rkey(r) for r in runs}
        tasks = [t for t in tasks if (t[1], t[2], round(t[4], 9), t[5]) not in have]
        print(f"resuming: {len(runs)} runs on file, {len(tasks)} to do", flush=True)
    if args.smoke:
        tasks.sort(key=lambda t: -cost(t))
        tasks = tasks[::max(1, len(tasks) // args.smoke)][:args.smoke]
    tasks.sort(key=lambda t: -cost(t))
    config = dict(a=a, rho=RHO, delta=DELTA, eps=EPS, n=args.n, steps_per_efold=args.steps_per_efold, nq=NQ,
                  table_frac=TABLE_FRAC, r0_grid={str(A): v for A, v in sim.R0_GRID.items()},
                  starts="R2a's (simulator TAG r2a, same seeds)", smoothers=dict(
                      ball1="ball at full coverage, w = h(v), kernel engine (conv)",
                      ball2="ball at full coverage, w = h(v) sqrt((k+2)/3), kernel engine (conv)",
                      box="R1's per-feature box (r1_product.score_box)"))

    def save():
        with open(path + ".tmp", "w") as f:
            json.dump(dict(config=config, runs=runs), f)
        os.replace(path + ".tmp", path)

    t0 = last = time.time()
    try:
        if tasks:
            with Pool(args.procs) as pool:
                for i, r in enumerate(pool.imap_unordered(run_r2b, tasks)):
                    runs.append(r)
                    print(f"[{i + 1}/{len(tasks)}] k={r['k']} A={r['A']:g} r0={r['r0']:.3f} {r['smoother']}: src "
                          f"{r['source_loss']:.3f} val {r['validity_loss']:.3f} Ef_lf {r['Ef_lf']:.4f} copy "
                          f"{r['copy_near']:.3f} ({r['seconds']}s, {time.time() - t0:.0f}s total)", flush=True)
                    if time.time() - last >= 5:
                        save()
                        last = time.time()
    finally:
        save()
    print("wrote", path, flush=True)


def run_engine_r2b(args):
    """The CDF engine at every R2b setting and grid onset, and window edges off the grid from a dense onset scan:
    out/r2b_engine.json."""
    pts = []
    for A in R2B_AS:
        for ir, r0 in enumerate(sim.R0_GRID[A]):
            pts.append((A, 1, "box", r0, tuple(range(1, 65))))
            pts += [(A, k, sm, r0, (k,)) for k in R2B_KS for sm in ("ball1", "ball2")]
    t0 = time.time()
    with Pool(args.procs) as pool:
        grid = pool.map(engine_point, sorted(pts, key=lambda p: -p[1] * math.log(p[3] / RHO)), chunksize=1)
        print(f"engine at grid onsets: {len(grid)} points, {time.time() - t0:.0f}s", flush=True)
        settings = []
        for A in R2B_AS:
            lo, hi = 0.1, 1.3 * r1.r_upper_theory(1, A)
            settings.append((A, 1, "box", lo, hi, tuple(range(1, 65))))
            settings += [(A, k, sm, lo, hi, (k,)) for k in R2B_KS for sm in ("ball1", "ball2")]
        ed = dense_edges(settings, pool, n=args.dense)
        print(f"dense edges: {len(settings)} settings x {args.dense} onsets, {time.time() - t0:.0f}s", flush=True)
    for e in ed:
        if e["smoother"] != "box" or e["k"] in R2B_KS:
            print(f"  A={e['A']:g} k={e['k']} {e['smoother']}: window {e['lo']} .. {e['hi']}", flush=True)
    json.dump(dict(config=dict(nq=NQ, steps_per_efold=args.steps_per_efold, c=C_HEAD, dense=args.dense), grid=grid, edges=ed),
              open(os.path.join(OUT, "r2b_engine.json"), "w"))
    print("wrote", os.path.join(OUT, "r2b_engine.json"), flush=True)


def run_l2(args):
    """L2: at k = 64, A/a in L2_AS, the window by the CDF engine for box and both ball rules, from a dense onset
    scan: out/l2_engine.json. Also the two edges separately: the loss edge (where source or validity loss first
    exceeds 0.05 above the interpolation edge) and the interpolation edge (where P(f >= 0.1, no loss) first
    reaches 1/2)."""
    t0 = time.time()
    settings = [(A, L2_K, sm, 0.04, max(2.0, A), (L2_K,)) for A in L2_AS for sm in ("box", "ball2", "ball1")]
    with Pool(args.procs) as pool:
        out = dense_edges(settings, pool, n=args.dense)
    for e in out:
        cur = e["curve"]
        lg = lambda p: math.log(max(p, 1e-300))
        lt = lambda p: math.log(max(p, 1e-15) / max(1 - p, 1e-15))
        e["r_upper_theory"] = r1.r_upper_theory(L2_K, e["A"])
        e["interp_edge"] = next((_crossing(cur[i - 1]["r0"], cur[i]["r0"], lt(cur[i - 1]["pc"]), lt(cur[i]["pc"]), 0.0)
                                 for i in range(1, len(cur)) if cur[i - 1]["pc"] < 0.5 <= cur[i]["pc"]), None)
        for f in ("source_loss", "validity_loss"):
            e[f + "_edge"] = next((_crossing(cur[i - 1]["r0"], cur[i]["r0"], lg(cur[i - 1][f]), lg(cur[i][f]), math.log(EPS))
                                   for i in range(1, len(cur)) if cur[i - 1][f] <= EPS < cur[i][f]), None)
        e["pc_max"] = max(c["pc"] for c in cur)
        e["Ef_max_in_budget"] = max([c["Ef_lf"] for c in cur if c["source_loss"] <= EPS and c["validity_loss"] <= EPS] or [None])
        print(f"L2 A={e['A']:g} {e['smoother']}: window {e['lo']} .. {e['hi']}; interp edge {e['interp_edge']}, source-loss "
              f"edge {e['source_loss_edge']}, validity-loss edge {e['validity_loss_edge']}, predicted upper "
              f"{e['r_upper_theory']:.3f}; max P(f>=0.1, no loss) {e['pc_max']:.3f}", flush=True)
    print(f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(config=dict(k=L2_K, nq=NQ, steps_per_efold=args.steps_per_efold, c=C_HEAD, dense=args.dense), runs=out),
              open(os.path.join(OUT, "l2_engine.json"), "w"))
    print("wrote", os.path.join(OUT, "l2_engine.json"), flush=True)


# ------------------------------------------------------------------ checks
def _ball_mc(t):
    """simulator.Ball over the explicit list of all 4^k combinations, against the kernel engine (conv) from the
    same starts."""
    k, A, r0, rule, M, n, spe, seed = t
    t0 = time.time()
    L = sim.make_list(k, 4 ** k, 0)
    x0, src = sim.start(L, k, A, r0, n, np.random.default_rng(seed))
    xb, _ = sim.integrate(x0, r0, sim.Ball(means(A)[L], rule, M, [TAG_ENGINE] + list(seed)), spe)
    xd, _ = sim.integrate(x0, r0, BallKernel(means(A), k, rule), spe)
    return dict(k=k, A=A, r0=r0, rule=rule, M=M, n=n, xb=xb, xd=xd, src=src, L=L, seconds=time.time() - t0)


def ref_mK(x, v, mu, k, w):
    """Reference m_K(x) = int K_k(u) m(x + u) du by scipy's adaptive quadrature, split at the cell boundaries and
    at +-30 v/gap around each (where the posterior mean switches)."""
    from scipy.integrate import quad
    import warnings
    gaps = np.diff(mu)
    cuts = {-w, w}
    for b, g in zip((mu[:-1] + mu[1:]) / 2, gaps):
        for c in (b - x, b - x - 30 * v / g, b - x + 30 * v / g):
            if -w < c < w:
                cuts.add(float(c))
    cuts = sorted(cuts)
    f = lambda u: float(kernel_pdf(u, w, k) * posterior(np.array([x + u]), v, mu)[0][0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sum(quad(f, p, q, limit=400, epsabs=1e-14, epsrel=1e-13)[0] for p, q in zip(cuts[:-1], cuts[1:]))


def _pointwise(t):
    """m_K at 41 points by conv (the run setting and 4x finer) and by the surface form (nq 64, 256), against ref_mK."""
    A, k, rule, v = t
    mu = means(A)
    w = radius(v, k, rule)
    xs = np.linspace(-(A + 2.5), A + 2.5, 41) + 0.0137
    ref = np.array([ref_mK(x, v, mu, k, w) for x in xs])
    c1 = BallKernel(mu, k, rule).mK(xs, v)
    c4 = BallKernel(mu, k, rule, frac=TABLE_FRAC / 4).mK(xs, v)
    q64 = xs + v * kernel_score(xs, v, mu, k, w, 64)
    q256 = xs + v * kernel_score(xs, v, mu, k, w, 256)
    e = lambda y: float(np.abs(y - ref).max())
    return A, k, rule, v, e(c1), float(np.abs(c1 - c4).max()), e(q64), e(q256)


def _pair_modes(t):
    """Same starts, one smoother, two settings of the engine: (label, x_a, x_b, src)."""
    label, k, A, r0, sm, kw_a, kw_b, n, spe = t
    x0, src = r2b_start(k, A, 0, r0, n)
    xa, _ = sim.integrate(x0, r0, BallKernel(means(A), k, int(sm[4]), **kw_a), spe)
    xb, _ = sim.integrate(x0, r0, BallKernel(means(A), k, int(sm[4]), **kw_b), spe)
    return label, k, A, r0, sm, xa, xb, src


def _cdf_vs_mc(t):
    A, k, sm, r0, n, spe = t
    x0, src = r2b_start(k, A, 7, r0, n)
    x, _ = sim.integrate(x0, r0, smoother(sm, k, A), spe)
    m = sim.metrics(x, src, A)
    e = engine_point((A, k, sm, r0, (k,)))
    return A, k, sm, r0, m, e


def zrate(p_mc, p_ex, nn):
    se = math.sqrt(max(p_ex * (1 - p_ex), 1 / nn) / nn)
    return (p_mc - p_ex) / se


def check(args):
    ok = True
    lines = []
    say = lambda s: (lines.append(s), print(s, flush=True))
    spe, n = args.steps_per_efold, args.n

    # (i) k = 1 against R1's box
    say("== check (i): the kernel engine at k = 1 (quad; the sphere is {-1, +1}) against r1_product.score_box")
    for A, r0 in ((3.0, 0.6), (10.0, 2.5), (5.0, 1.2)):
        x0, src = sim.start(None, 1, A, r0, n, np.random.default_rng([TAG_ENGINE, 1, int(A)]))
        xk, _ = sim.integrate(x0, r0, BallKernel(means(A), 1, 1, mode="quad"), spe)
        xr, _ = sim.integrate(x0, r0, sim.PerFeature("box", means(A)), spe)
        xs = np.linspace(-20, 20, 2001)[:, None]
        ds = max(float(np.max(np.abs(BallKernel(means(A), 1, 1, mode="quad")(xs, v, None) - r1.score_box(xs, v, means(A)))
                              / np.maximum(1, np.abs(r1.score_box(xs, v, means(A)))))) for v in (1e-4, 0.01, 1.0, 100.0))
        d = float(np.abs(xk - xr).max())
        say(f"  A = {A:g}, r0 = {r0:g}: max |dx| after the flow {d:.1e}; score, max relative difference over x in "
            f"[-20, 20] and v in 1e-4..100: {ds:.1e}; interpolated {sim.metrics(xk, src, A)['pooled']['interp']:.4f} / "
            f"{sim.metrics(xr, src, A)['pooled']['interp']:.4f}")
        ok &= d <= 1e-9 and ds <= 1e-12
    say("  (pass: max |dx| <= 1e-9, score relative difference <= 1e-12: equal to rounding)")

    # (ii) the kernel's variance, and the quadrature rule's moments
    say("== check (ii): variance of K_k numerically (trapezoid on 2e6 points of [-w, w], w = 1) against w^2/(k+2); "
        "second moment of the sphere-marginal rule against 1/k")
    for k in (1, 2, 3, 4, 6, 16, 64):
        if k == 1:
            var = 1 / 3   # the box: K is 1/(2w) on [-w, w]
            note = " (box, closed form)"
        else:
            u = np.linspace(-1, 1, 2_000_001)
            K = kernel_pdf(u, 1.0, k)
            var = float(np.trapezoid(u * u * K, u) / np.trapezoid(K, u))
            note = f" (mass {np.trapezoid(K, u):.6f})"
        t, W = sphere_nodes(k)
        m2 = float(2 * (W * t * t).sum())
        say(f"  k = {k:2d}: Var/w^2 = {var:.6f}, 1/(k+2) = {1 / (k + 2):.6f}, ratio {var * (k + 2):.6f}{note};"
            f" rule: E[t^2] = {m2:.6f}, 1/k = {1 / k:.6f}")
        ok &= abs(var * (k + 2) - 1) < 1e-4 and abs(m2 * k - 1) < 1e-10

    with Pool(args.procs) as pool:
        # (iii) pointwise accuracy of m_K = x + v s_K against an adaptive-quadrature reference
        say("== check (iii): the denoised position m_K = x + v s_K at 41 points in [-(A+2.5), A+2.5], max |error| "
            "against scipy adaptive quadrature of int K_k(u) m(x+u) du (split at the cell boundaries). conv = this "
            f"engine's lattice method at the run spacing (ell/{1 / TABLE_FRAC:g}); conv/4 = the same 4x finer; quad = "
            "the surface form with Gauss nodes")
        say("  A    k   rule v        conv      |conv - conv/4|   quad nq=64   quad nq=256")
        jobs = [(A, k, rule, v) for A in (3.0, 10.0) for k in (3, 4, 16, 64) for rule in (1, 2) for v in (1e-4, 1e-2, 0.25, 4.0)]
        worst = 0.0
        for A, k, rule, v, e1, e14, q64, q256 in pool.map(_pointwise, jobs, chunksize=1):
            say(f"  {A:<4g} {k:<3d} {rule:<4d} {v:<8g} {e1:.1e}   {e14:.1e}           {q64:.1e}      {q256:.1e}")
            worst = max(worst, e1)
        ok &= worst <= 1e-4
        say(f"  (pass: conv within 1e-4 of the reference everywhere; worst {worst:.1e}. The surface form is exact to "
            "rounding where the kernel is narrow against the posterior's transitions and loses accuracy at small v with "
            "a wide kernel (rule (ii), large k), which is why the runs use conv)")

        # (iv) full flows: conv at the run spacing against 4x finer, and against the surface form with 256 nodes
        say("== check (iv): same starts, whole flows, the engine at two settings: conv against conv 4x finer (all k); "
            f"conv against the surface form with nq = 256 (k = 4, 16). n = {args.n_iv}, R2a's starts")
        jobs = []
        for k, A, r0 in ((4, 3.0, 0.6), (16, 3.0, 0.6), (64, 10.0, 1.4), (64, 3.0, 0.45), (16, 10.0, 4.0), (4, 10.0, 2.5)):
            for sm in ("ball1", "ball2"):
                jobs.append((("conv/4", k, A, r0, sm), k, A, r0, sm, dict(), dict(frac=TABLE_FRAC / 4), args.n_iv, spe))
                if k <= 16:
                    jobs.append((("quad256", k, A, r0, sm), k, A, r0, sm, dict(), dict(mode="quad", nq=256), args.n_iv, spe))
        say("  test     k   A    r0     smoother  max |dx|   share of features |dx| > 1e-3   largest metric difference")
        for label, k, A, r0, sm, xa, xb, src in pool.map(_pair_modes, sorted(jobs, key=lambda j: -j[1] - 100 * (j[0][0] == "quad256")), chunksize=1):
            dx = np.abs(xa - xb)
            ma, mb = sim.metrics(xa, src, A), sim.metrics(xb, src, A)
            fl = lambda m: np.array([m["source_loss"], m["validity_loss"], m["pooled"]["interp"], m["Ef_lf"], m["copy_near"],
                                     m["pooled"]["mem"], m["pooled"]["near"], m["pooled"]["off"]])
            dm = float(np.abs(fl(ma) - fl(mb)).max())
            say(f"  {label[0]:<8s} {k:<3d} {A:<4g} {r0:<6g} {sm:<9s} {dx.max():.1e}    {(dx > 1e-3).mean():.1e}"
                f"                       {dm:.4f}")
            ok &= dm <= 0.002 and (dx > 1e-3).mean() <= 1e-3
        say("  (pass: no metric differs by more than 0.002 and at most 0.1% of features move by more than 1e-3)")

        # (v) against simulator.Ball over the explicit list of all 4^k combinations
        say("== check (v): simulator.Ball (Monte Carlo over the explicit list of all 4^k combinations, M antithetic "
            "pairs in random orthonormal frames, redrawn every call) against the kernel engine (conv), same starts")
        jobs = [(4, 3.0, r0, rule, 16, 2000, spe, [TAG_ENGINE, 5, 4, int(100 * r0), rule]) for r0 in (0.45, 0.8) for rule in (1, 2)]
        jobs += [(4, 10.0, 2.0, 2, 16, 2000, spe, [TAG_ENGINE, 5, 4, 200, 2])]
        jobs += [(6, 3.0, 0.6, rule, 12, 600, spe, [TAG_ENGINE, 5, 6, 60, rule]) for rule in (1, 2)]
        say("  k  A    r0    rule M   n     quantity               Ball MC   engine    z      median |dx|  seconds")
        for r in pool.map(_ball_mc, sorted(jobs, key=lambda j: -j[0] * j[5])):
            mb, md = sim.metrics(r["xb"], r["src"], r["A"]), sim.metrics(r["xd"], r["src"], r["A"])
            med = float(np.median(np.abs(r["xb"] - r["xd"])))
            rows = [("per-feature interp 0.5a", mb["pooled"]["interp"], md["pooled"]["interp"], r["n"] * r["k"]),
                    ("per-feature interp 0.95a", mb["pooled"]["levels"]["0.95"], md["pooled"]["levels"]["0.95"], r["n"] * r["k"]),
                    ("per-feature near 0.05a", mb["pooled"]["near"], md["pooled"]["near"], r["n"] * r["k"]),
                    ("per-feature off", mb["pooled"]["off"], md["pooled"]["off"], r["n"] * r["k"]),
                    ("per-feature wrong side", mb["pooled"]["wrong"], md["pooled"]["wrong"], r["n"] * r["k"]),
                    ("validity loss", mb["validity_loss"], md["validity_loss"], r["n"]),
                    ("P(f>=0.1, no loss)", sum(mb["hist_lf"][1:]), sum(md["hist_lf"][1:]), r["n"]),
                    ("copy (0.05a)", mb["copy_near"], md["copy_near"], r["n"])]
            for i, (name, pb, pd, nn) in enumerate(rows):
                z = zrate(pb, pd, nn)
                head = f"  {r['k']:<2d} {r['A']:<4g} {r['r0']:<5g} {r['rule']:<4d} {r['M']:<3d} {r['n']:<5d}" if i == 0 else " " * 31
                say(f"{head} {name:<24s} {pb:.4f}    {pd:.4f}   {z:+5.1f}" + (f"   {med:.1e}      {r['seconds']:.0f}" if i == 0 else ""))
                ok &= abs(z) <= 4 or abs(pb - pd) <= 0.003
        say("  (pass: every |z| <= 4 or difference <= 0.003. z uses the binomial SE of the engine's rate at the MC's "
            "count, treating features as independent: conservative for the paired comparison, loose for pooled "
            "features within a sample)")

        # (vi) CDF engine against Monte Carlo
        say("== check (vi): CDF engine (preimages of the thresholds, no sampling) against Monte Carlo (conv, own "
            f"starts), n = {n}")
        jobs = [(3.0, 16, "ball2", 0.6, n, spe), (3.0, 64, "ball1", 0.45, n, spe), (10.0, 64, "ball2", 2.5, n, spe),
                (10.0, 4, "ball1", 1.4, n, spe), (3.0, 64, "box", 0.6, n, spe), (5.0, 16, "ball2", 1.8, n, spe)]
        say("  A    k   smoother r0     quantity            MC        engine    z")
        for A, k, sm, r0, m, e in pool.map(_cdf_vs_mc, jobs):
            f, s = e["feature"], e["sample"][str(k)]
            rows = [("per-feature interp", m["pooled"]["interp"], f["interp_0.5"], n * k),
                    ("per-feature off", m["pooled"]["off"], f["off"], n * k),
                    ("per-feature other", m["pooled"]["other"], f["other"], n * k),
                    ("per-feature near", m["pooled"]["near"], f["near"], n * k),
                    ("source loss", m["source_loss"], s["source_loss"], n),
                    ("validity loss", m["validity_loss"], s["validity_loss"], n),
                    ("P(f>=0.1, no loss)", sum(m["hist_lf"][max(1, math.ceil(0.1 * k - 1e-9)):]), s["pc"], n),
                    ("E[f; no loss]", m["Ef_lf"], s["Ef_lf"], n * k),
                    ("copy (0.05a)", m["copy_near"], s["copy_near"], n)]
            for i, (name, pm, pe, nn) in enumerate(rows):
                z = zrate(pm, pe, nn)
                head = f"  {A:<4g} {k:<3d} {sm:<8s} {r0:<6g}" if i == 0 else " " * 25
                say(f"{head} {name:<19s} {pm:.5f}   {pe:.5f}   {z:+5.1f}")
                ok &= abs(z) <= 4 or abs(pm - pe) <= 0.002
        say("  (pass: every |z| <= 4 or difference <= 0.002)")
    say("ALL ENGINE CHECKS PASSED" if ok else "AN ENGINE CHECK FAILED")
    open(os.path.join(OUT, "engine_check.txt"), "w").write("\n".join(lines) + "\n")
    return ok


def time_one(args):
    for t in [("r2b", 64, 10.0, 11, sim.R0_GRID[10.0][11], "ball2", args.n, args.steps_per_efold, False),
              ("r2b", 64, 10.0, 11, sim.R0_GRID[10.0][11], "box", args.n, args.steps_per_efold, False),
              ("r2b", 4, 3.0, 0, sim.R0_GRID[3.0][0], "ball1", args.n, args.steps_per_efold, False)]:
        r = run_r2b(t)
        print(f"k={t[1]} A={t[2]:g} r0={t[4]:.3f} {t[5]}: {r['seconds']} s, {r['steps']} steps, lattice "
              f"{r['lattice_mean']}", flush=True)
    t0 = time.time()
    engine_point((10.0, 64, "ball2", sim.R0_GRID[10.0][11], (64,)))
    print(f"engine point k=64 ball2 r0=12: {time.time() - t0:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "time", "r2b", "r2b_engine", "l2"], required=True)
    ap.add_argument("--n", type=int, default=sim.N_SAMPLES)
    ap.add_argument("--steps_per_efold", type=float, default=100)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--no_engine", action="store_true", help="r2b: Monte Carlo runs only, skip the CDF engine")
    ap.add_argument("--n_iv", type=int, default=500, help="check (iv): samples per run (quad mode is slow)")
    ap.add_argument("--dense", type=int, default=28, help="onsets in the dense scan for edges off the grid")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "check":
        raise SystemExit(0 if check(args) else 1)
    if args.stage == "time":
        return time_one(args)
    if args.stage == "l2":
        return run_l2(args)
    if args.stage == "r2b_engine":
        return run_engine_r2b(args)
    run_grid(args)
    if not args.no_engine and not args.smoke:
        run_engine_r2b(args)


if __name__ == "__main__":
    main()
