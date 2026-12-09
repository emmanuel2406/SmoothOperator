"""Experiment A, shared simulator: one run = a training list, a smoother, an onset r0 and a number of features k.

Data and sampler are R1's (r1_product.py). Feature j takes the values mu = {-A-a, -A+a, A-a, A+a}; a training point
is a row of digits in {0, 1, 2, 3} (digit = 2*[coarse sign > 0] + [fine sign > 0]). Pick a source training point y,
set x = y + r0*z, integrate dx/dsigma = -sigma * S_{sigma^2}(x) from sigma = r0 down to rho with Heun on a
log-sigma grid. Every smoother at one setting starts from the same x.

Training list
  N = None   all 4^k combinations, never stored (the source is a uniform random combination)
  N = int    N combinations drawn without replacement (seeded), stored as an (N, k) digit array

Smoothers
  list_exact  exact empirical score over the list: D = sum_n w_n y_n, w_n ~ exp(-|x - y_n|^2 / 2v)
  pair_k*     nearest-pair S-PL (experiments/fmnist/esf.py::spl_denoise): the two nearest training points y1, y2,
              m = (y1+y2)/2, e = (y1-y2)/2, h = |e|, u = <x-m, e>/h^2, delta = kappa*sqrt(v)/h,
              D = lam*y1 + (1-lam)*y2 with lam = (1 + clip(u/(1-delta), -1, 1))/2, and the exact score where
              delta >= 1. With N = None the list is not needed: y1 is the per-coordinate nearest value and y2 flips
              the coordinate whose switch to its second-nearest value adds the least squared distance.
  exact, box, splw_k*   r1_product's scorers applied per coordinate. They never see the list. With N = None,
              `exact` is also the exact score over the list.
  ball<rule>_M<M>   the exact score over the list averaged over a ball (S1b; see class Ball)

Metrics (PLAN.md, "Metrics"; score_raw() has the definitions). Per feature: off the data (more than 0.1a outside
every group's hull: validity loss), inside the other group (source loss), interpolated (within 0.5a of the source
group's centre; also 0.25, 0.75, 0.95), on a training value (3 rho; 0.05a = settled). Per sample: the two losses,
kept separate; histograms of interpolated-feature counts over all samples and over loss-free samples; copy; new
combination from settled features with no rounding (newcomb_settled = newcomb_coarse + newcomb_fine, also at
0.25a), with interp_only and remainder so the shares add up; the earlier rounding-based counts as extra columns.
For nearest pair also: in how many features y1 and y2 differ and how many of those straddle the coarse gap, at the
start and at the end of the flow, how often the pair changes, whether a sample was ever / is finally on the ramp,
and the interpolation and new-combination counts restricted to final pairs that do not straddle groups.

Stages
  check   the checks that must pass before the grids run (see check(), check_r2cd()); writes out/check_report.txt
  s1      sparse data: k in {6, 8, 16} x N in {250, 1000, 4000}, plus k = 64 with N = 4000, plus every combination
          at each k, A in {3, 10}, five smoothers; k = 8, N = 1000 on three random lists
  s1b     the ball average of the exact score over the list (class Ball) at k = 8, N = 1000, A = 3, on S1's list,
          onsets and starting points; radius rule (ii), M = BALL_M antithetic pairs (--ball_rule1 adds rule (i))
  s1b_m   small test that chooses M by doubling; writes out/s1b_mtest.txt
  r2a     nearest pair with every combination present
  r2c     mixed scales: 32 fine features (a = 1, A = R) and 32 coarse (a = s, A = R s), every combination present,
          s in R2C_SS, R in R2C_RS, nearest pair and per-feature box. Scored with every tolerance relative to the
          feature's own a (score_mixed), for all features and for each half.
  r2d     tilt: R1 data at k = 64 rotated by theta in the coordinate pairs (0, 1), (2, 3), ...; per-coordinate box
          on the original axes over each coordinate's 16 projected training values (class TiltBox). Scored in the
          data's own feature axes (positions rotated back).
Runs are checkpointed to out/<stage>_runs.json after every finished run (atomic write, at most once per 5 s), and
again on Ctrl-C or an error. --resume runs only the missing runs and also serves the first launch. Raw final
positions go to out/raw/<stage>/ (git-ignored): g = |x| - A (float32), side = sign(x) == C (packed bits), src digits.
The raw files are the source of truth: the report stage rescores every run from them with score_raw().

  python3 experiments/multifeature/simulator.py --stage check
  caffeinate -i python3 experiments/multifeature/simulator.py --stage s1 --resume
  caffeinate -i python3 experiments/multifeature/simulator.py --stage r2a --resume
  caffeinate -i python3 experiments/multifeature/simulator.py --stage s1b --resume
  caffeinate -i python3 experiments/multifeature/simulator.py --stage r2c --resume
  caffeinate -i python3 experiments/multifeature/simulator.py --stage r2d --resume
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # one BLAS thread per process: the pool supplies the parallelism

import argparse
import functools
import json
import math
import time
from multiprocessing import Pool

import numpy as np

import r1_product as r1
from r1_product import DELTA, EPS, LEVELS, OUT, RHO, a, e_theory, means, r_upper_theory, score_exact

OUT = os.environ.get("MULTIFEATURE_OUT", OUT)   # another output folder, for dry runs
NEAR = 0.05          # "near a training value": the complement of the 0.95a bridge level
N_SAMPLES = 4000
R0_GRID = {3.0: [float(r) for r in np.geomspace(0.15, 3.0, 10)],
           5.0: [float(r) for r in np.geomspace(0.15, 6.0, 11)],
           10.0: [float(r) for r in np.geomspace(0.15, 12.0, 12)]}
S1_KS, S1_NS, S1_AS, S1_KAPPA = (6, 8, 16), (250, 1000, 4000), (3.0, 10.0), 0.5
S1_REPEAT = (8, 1000, 3)                       # (k, N, number of random lists)
R2A_KS, R2A_AS, R2A_KAPPAS = (4, 16, 64), (3.0, 5.0, 10.0), (0.5, 1.2)
S1_EXTRA = ((64, 4000),)                       # (k, N) settings beyond the K x N grid
S1B = dict(k=8, N=1000, A=3.0, rep=0)          # the one S1 setting the ball runs on
BALL_M = 16                                    # antithetic pairs: results are unchanged from M = 8 to 64 (out/s1b_mtest.txt)
R2C_K, R2C_SS, R2C_RS = 64, (1.0, 1.5, 2.0, 3.0, 5.0, 10.0), (3.0, 5.0, 10.0)   # onsets: R0_GRID[R], fine-a units
R2C_SMOOTHERS = ("pair_k0.5", "box")
R2D_K, R2D_AS = 64, (3.0, 10.0)
R2D_THETAS = (0.0, 0.02, 0.05, 0.1, 0.2)       # PLAN.md's grid
R2D_TA_SHARED = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5, 0.6, 1.0, 2.0)
# appended to PLAN.md's thetas: theta = these / A, so both A share one theta*A grid (a timing run broke at theta*A = 0.5)
R2D_R0 = {3.0: (0.4536, 0.5959, 0.6243), 10.0: (0.5959, 1.3516, 2.3330)}   # R1 grid onsets inside R1's k = 64 box window
TAG = {"s1": 11, "r2a": 12, "check": 13, "s1b": 14, "r2c": 15, "r2d": 16, "s1c": 17}
# S1c: a sparse list whose neighbours are siblings. G group patterns, N/G distinct fine patterns under each.
S1C_K, S1C_N, S1C_GS, S1C_SMOOTHERS = 16, 4000, (4, 64, 1000), ("pair_k0.5", "box")


# ------------------------------------------------------------------ training lists
def decode(codes, k):
    return ((np.asarray(codes, dtype=np.uint64)[:, None] >> (2 * np.arange(k, dtype=np.uint64))) & np.uint64(3)).astype(np.uint8)


def encode(L):
    """Digits (n, k) -> one integer per row (k <= 32)."""
    assert L.shape[1] <= 32
    return (L.astype(np.uint64) << (2 * np.arange(L.shape[1], dtype=np.uint64))).sum(1, dtype=np.uint64)


def row_keys(L):
    """One fixed-width byte string per row of digits, for membership tests at any k (digits shifted to 1..4 so no
    key ends in a NUL byte)."""
    return np.ascontiguousarray(L.astype(np.uint8) + 1).view(f"S{L.shape[1]}").ravel()


def make_list(k, N, seed):
    """N distinct combinations of the 4^k, as digits (N, k). N = 4^k gives every combination in index order."""
    total = 4 ** k
    if N > total:
        raise ValueError("N exceeds 4^k")
    rng = np.random.default_rng(seed)
    if total > 1 << 62:  # codes do not fit in 64 bits: draw digit rows directly
        L = np.zeros((0, k), np.uint8)
        while len(L) < N:
            L = np.unique(np.concatenate([L, rng.integers(0, 4, size=(N + 64, k), dtype=np.uint8)]), axis=0)
        return L[rng.permutation(len(L))[:N]]
    if N == total:
        codes = np.arange(total, dtype=np.uint64)
    elif total <= 1 << 24:
        codes = rng.permutation(total)[:N].astype(np.uint64)
    else:
        codes = np.zeros(0, dtype=np.uint64)
        while len(codes) < N:
            codes = np.unique(np.concatenate([codes, rng.integers(0, total, size=N + 64, dtype=np.uint64)]))
        codes = rng.permutation(codes)[:N]
    return decode(codes, k)


@functools.lru_cache(maxsize=4)
def get_list(k, N, A, rep):
    return make_list(k, N, [77, k, int(round(10 * A)), N, rep])


def make_clustered_list(k, N, G, seed):
    """S1c: G distinct group patterns drawn at random, then distinct fine patterns under each (N // G, the first
    N % G groups one more), so the list has exactly G group patterns and N distinct points. Digit = 2 group + fine."""
    if G > 2 ** k or -(-N // G) > 2 ** k:
        raise ValueError("G or N / G exceeds 2^k")
    rng = np.random.default_rng(seed)
    bits = lambda codes: ((np.asarray(codes, np.int64)[:, None] >> np.arange(k)) & 1).astype(np.uint8)
    groups = bits(rng.choice(2 ** k, G, replace=False))
    rows = []
    for i in range(G):
        m = N // G + (i < N % G)
        rows.append(2 * groups[i][None, :] + bits(rng.choice(2 ** k, m, replace=False)))
    L = np.concatenate(rows).astype(np.uint8)
    return L[rng.permutation(len(L))]


@functools.lru_cache(maxsize=4)
def get_clustered_list(k, N, A, G):
    return make_clustered_list(k, N, G, [78, k, int(round(10 * A)), N, G])


def s1c_name(k, A, N, G):
    return f"k{k}_A{A:g}_N{N}_G{G}"


def list_geometry(L, A):
    """Nearest neighbour of every training point: distance, features that differ, features that straddle groups."""
    Y = means(A)[L]
    y2 = (Y ** 2).sum(1)
    d2 = y2[:, None] - 2 * Y @ Y.T + y2[None]
    np.fill_diagonal(d2, np.inf)
    j = d2.argmin(1)
    diff = L != L[j]
    strad = diff & ((L >= 2) != (L[j] >= 2))
    d = np.sqrt(d2[np.arange(len(L)), j])
    return dict(nn_dist_median=float(np.median(d)), nn_dist_min=float(d.min()), nn_dist_max=float(d.max()),
                nn_ndiff_mean=float(diff.sum(1).mean()), nn_nstraddle_mean=float(strad.sum(1).mean()),
                nn_share_straddle=float(strad.any(1).mean()), nn_share_one_fine=float(((diff.sum(1) == 1) & ~strad.any(1)).mean()))


# ------------------------------------------------------------------ smoothers: S(x, v, track) -> score, x is (n, k)
class PerFeature:
    def __init__(self, name, mu):
        self.f, self.mu = r1.scorer(name), mu

    def __call__(self, x, v, track=False):
        return self.f(x, v, self.mu)

    def finish(self, x):
        return None


CHUNK = 1 << 19  # entries of one (rows x N) block, 4 MB: stays in cache when every core runs a process


class ListExact:
    def __init__(self, Y):
        self.Y, self.y2 = Y, (Y ** 2).sum(1)
        self.rows = max(1, CHUNK // len(Y))

    def sqdist(self, x):
        return (x ** 2).sum(1)[:, None] - 2 * x @ self.Y.T + self.y2[None]

    def denoise_from(self, d2, v):
        q = d2 * (-1 / (2 * v))
        q -= q.max(1, keepdims=True)
        np.exp(q, out=q)
        q /= q.sum(1, keepdims=True)
        return q @ self.Y

    def __call__(self, x, v, track=False):
        D = np.empty_like(x)
        for i in range(0, len(x), self.rows):
            D[i:i + self.rows] = self.denoise_from(self.sqdist(x[i:i + self.rows]), v)
        return (D - x) / v

    def finish(self, x):
        return None


class Ball:
    """The exact empirical score averaged over a ball of radius w around x, as a surface average (divergence
    theorem): S(x) = (k/w) E_u[u log p_v(x + w u)], u uniform on the unit sphere, estimated with M antithetic
    pairs: (k/w) mean_m u_m [log p_v(x + w u_m) - log p_v(x - w u_m)] / 2. In one dimension with M = 1 this is
    r1_product.score_box. The M directions of a sample are M/k random orthonormal frames when k divides M (each
    direction is still uniform on the sphere; a frame makes k * mean(u u^T) the identity, so the estimate is
    exact for a locally linear log p), otherwise M independent directions. Directions are redrawn at every call.
    rule 1: w = h(v);  rule 2: w = h(v) sqrt((k+2)/3), the box's per-coordinate variance;  h(v) = a - sqrt(v)/24."""

    def __init__(self, Y, rule, M, seed):
        self.ex, self.rule, self.M, self.rng = ListExact(Y), rule, M, np.random.default_rng(seed)
        self.rows = max(1, 4 * CHUNK // (len(Y) * 2 * M))

    def directions(self, n, k):
        if self.M % k == 0:
            Q, R = np.linalg.qr(self.rng.standard_normal((n * (self.M // k), k, k)))
            Q *= np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
            return Q.transpose(0, 2, 1).reshape(n, self.M, k)
        U = self.rng.standard_normal((n, self.M, k))
        return U / np.sqrt((U ** 2).sum(-1, keepdims=True))

    def logp(self, pts, v):
        q = self.ex.sqdist(pts) * (-1 / (2 * v))
        m = q.max(1)
        q -= m[:, None]
        np.exp(q, out=q)
        return m + np.log(q.sum(1))

    def __call__(self, x, v, track=False):
        n, k = x.shape
        h = a - math.sqrt(v) / 24
        w = h if self.rule == 1 else h * math.sqrt((k + 2) / 3)
        S = np.empty_like(x)
        for i in range(0, n, self.rows):
            xc = x[i:i + self.rows]
            U = self.directions(len(xc), k)
            P = np.concatenate([xc[:, None, :] + w * U, xc[:, None, :] - w * U], 1).reshape(-1, k)
            lp = self.logp(P, v).reshape(len(xc), 2, self.M)
            S[i:i + self.rows] = (k / w) * (U * ((lp[:, 0] - lp[:, 1]) / 2)[..., None]).mean(1)
        return S

    def finish(self, x):
        return None


class Pair:
    """Nearest-pair S-PL. Subclasses supply pair(x, v) -> y1, y2, exact_rows (rows -> exact denoiser there)."""

    def __init__(self, kappa):
        self.kappa = kappa
        self.first = self.last = self.prev = None

    def __call__(self, x, v, track=False):
        y1, y2, exact_rows = self.pair(x, v)
        m, e = (y1 + y2) / 2, (y1 - y2) / 2
        h2 = (e ** 2).sum(1)
        u = ((x - m) * e).sum(1) / h2
        delta = self.kappa * math.sqrt(v) / np.sqrt(h2)
        c = np.clip(u / np.maximum(1 - delta, 1e-6), -1, 1)
        lam = (1 + c) / 2
        D = lam[:, None] * y1 + (1 - lam[:, None]) * y2
        unres = delta >= 1
        if unres.any():  # gap not resolvable at this noise level: exact score there
            D[unres] = exact_rows(unres)
        if track:
            self.track(y1, y2, unres, c)
        return (D - x) / v

    def track(self, y1, y2, unres, c):
        diff = y1 != y2
        st = dict(ndiff=diff.sum(1), nstr=(diff & (np.sign(y1) != np.sign(y2))).sum(1), res=~unres,
                  ramp=(~unres) & (np.abs(c) < 1), lam=(1 + c) / 2,
                  jdiff=np.where(diff.any(1), diff.argmax(1), 65535),   # first coordinate in which y1, y2 differ
                  fine=diff & (np.sign(y1) == np.sign(y2)))              # differ inside one group: may be in between
        if self.first is None:
            n = len(y1)
            self.first = st
            self.nswitch, self.ramp_switch = np.zeros(n, int), np.zeros(n, int)
            self.ever_ramp = np.zeros(n, bool)
        else:
            p1, p2, pramp = self.prev
            same = ((y1 == p1) & (y2 == p2)).all(1) | ((y1 == p2) & (y2 == p1)).all(1)
            self.nswitch += ~same
            self.ramp_switch += (~same) & pramp   # the pair changed while the sample was on the ramp
        self.ever_ramp |= st["ramp"]
        self.prev, self.last = (y1, y2, st["ramp"]), st

    def finish(self, x):
        """Evaluate once more at the end point so `last` describes the final state, and summarise."""
        self(x, RHO * RHO, track=True)
        f, l, k = self.first, self.last, x.shape[1]
        part = lambda st, m: dict(ndiff_mean=float(st["ndiff"][m].mean()) if m.any() else None,
                                  nstr_mean=float(st["nstr"][m].mean()) if m.any() else None,
                                  share_straddle=float((st["nstr"][m] > 0).mean()) if m.any() else None)
        allm = np.ones(len(x), bool)
        summ = dict(
            start=dict(resolved=float(f["res"].mean()), ramp=float(f["ramp"].mean()), **part(f, allm),
                       ndiff_hist=(np.bincount(f["ndiff"], minlength=k + 1) / len(x)).tolist()),
            end=dict(resolved=float(l["res"].mean()), ramp=float(l["ramp"].mean()), **part(l, allm),
                     ndiff_hist=(np.bincount(l["ndiff"], minlength=k + 1) / len(x)).tolist(),
                     on_ramp=part(l, l["ramp"])),
            ever_ramp=float(self.ever_ramp.mean()), switched=float((self.nswitch > 0).mean()),
            nswitch_mean=float(self.nswitch.mean()), ramp_switch=float((self.ramp_switch > 0).mean()),
            lost_ramp=float((self.ever_ramp & ~l["ramp"]).mean()))
        raw = dict(ndiff_end=l["ndiff"].astype(np.uint8), nstr_end=l["nstr"].astype(np.uint8),
                   ramp_end=l["ramp"], lam_end=l["lam"].astype(np.float32), ever_ramp=self.ever_ramp,
                   nswitch=np.minimum(self.nswitch, 65535).astype(np.uint16),
                   ramp_switch=np.minimum(self.ramp_switch, 65535).astype(np.uint16),
                   jdiff_end=l["jdiff"].astype(np.uint16), pair_fine=np.packbits(l["fine"], axis=1))
        return summ, raw


class PairImplicit(Pair):
    """Every combination present: no list needed."""

    def __init__(self, mu, kappa):
        super().__init__(kappa)
        self.mu = mu

    def pair(self, x, v):
        d = np.abs(x[..., None] - self.mu)
        i1 = d.argmin(-1)
        d1 = np.take_along_axis(d, i1[..., None], -1)[..., 0]
        np.put_along_axis(d, i1[..., None], np.inf, -1)
        i2 = d.argmin(-1)
        d2 = np.take_along_axis(d, i2[..., None], -1)[..., 0]
        rows = np.arange(len(x))
        j = (d2 * d2 - d1 * d1).argmin(1)
        if self.mu.ndim == 1:
            y1 = self.mu[i1]
            y2 = y1.copy()
            y2[rows, j] = self.mu[i2[rows, j]]
        else:  # one row of four values per coordinate (mixed scales)
            y1 = self.mu[np.arange(x.shape[1])[None, :], i1]
            y2 = y1.copy()
            y2[rows, j] = self.mu[j, i2[rows, j]]
        return y1, y2, lambda r: x[r] + v * score_exact(x[r], v, self.mu)


class PairList(Pair):
    def __init__(self, Y, kappa):
        super().__init__(kappa)
        self.ex = ListExact(Y)

    def pair(self, x, v):
        Y = self.ex.Y
        y1, y2 = np.empty_like(x), np.empty_like(x)
        Dex = np.full_like(x, np.nan)  # exact denoiser on the rows whose gap is unresolved (same test as __call__)
        for i in range(0, len(x), self.ex.rows):
            sl = slice(i, i + self.ex.rows)
            d2 = self.ex.sqdist(x[sl])
            rows = np.arange(len(d2))
            i1 = d2.argmin(1)
            keep = d2[rows, i1].copy()
            d2[rows, i1] = np.inf
            i2 = d2.argmin(1)
            d2[rows, i1] = keep
            y1[sl], y2[sl] = Y[i1], Y[i2]
            e = (y1[sl] - y2[sl]) / 2
            unres = self.kappa * math.sqrt(v) / np.sqrt((e ** 2).sum(1)) >= 1
            if unres.any():
                Dex[sl][unres] = self.ex.denoise_from(d2[unres], v)
        return y1, y2, lambda r: Dex[r]


def build(smoother, mu, L, seed=None):
    """L: digit list or None (all combinations). seed: extra integers for the ball's direction draws."""
    if smoother.startswith("pair_k"):
        kappa = float(smoother.split("_k")[1])
        return PairImplicit(mu, kappa) if L is None else PairList(mu[L], kappa)
    if smoother == "list_exact":
        return PerFeature("exact", mu) if L is None else ListExact(mu[L])
    if smoother.startswith("ball"):  # ball<rule>_M<M>, over the list
        rule, M = int(smoother[4]), int(smoother.split("_M")[1])
        return Ball(mu[L], rule, M, [TAG["s1b"], rule, M] + list(seed or []))
    return PerFeature(smoother, mu)


# ------------------------------------------------------------------ sampler
def start(L, k, A, r0, n, rng):
    """Source digits and the noised start. With L = None this is r1_product.simulate's draw, call for call."""
    if L is None:
        C = rng.choice([-1.0, 1.0], (n, k))
        J = rng.choice([-1.0, 1.0], (n, k))
        src = (2 * (C > 0) + (J > 0)).astype(np.uint8)
        x = C * A + J * a + r0 * rng.standard_normal((n, k))
    else:
        src = L[rng.integers(0, len(L), n)]
        x = means(A)[src] + r0 * rng.standard_normal((n, k))
    return x, src


def integrate(x, r0, S, steps_per_efold):
    """r1_product.simulate's Heun loop."""
    steps = max(100, int(math.ceil(steps_per_efold * math.log(r0 / RHO))))
    sg = np.exp(np.linspace(math.log(r0), math.log(RHO), steps + 1))
    for s1, s2 in zip(sg[:-1], sg[1:]):
        k1 = -s1 * S(x, s1 * s1, True)
        xe = x + (s2 - s1) * k1
        x = x + (s2 - s1) * 0.5 * (k1 + -s2 * S(xe, s2 * s2))
    return x, steps


# ------------------------------------------------------------------ metrics
def settled_new(pos, fine, settled, valid, L, chunk=512):
    """The headline new combination (PLAN.md, "Metrics"), per sample, with no rounding. A sample is new when no
    feature is off the data (valid) and no training point agrees with it on the group of every feature (pos:
    the feature is on the positive side) and on the fine value (fine: 0 or 1, the digit's low bit) of every
    settled feature. A feature that is not settled is compatible with either fine value of its group.
    L: digit list, or None when every combination is in the list (then nothing is new)."""
    coarse, fine_level = new_split(pos, fine, settled, valid, L, chunk)
    return coarse | fine_level


def new_split(pos, fine, settled, valid, L, chunk=512):
    """settled_new split by level, per sample: (coarse, fine_level). coarse: valid and no training point has the
    sample's pattern of groups. fine_level: valid, the pattern of groups is in the list, but no training point
    with that pattern matches the settled fine values. Their union is settled_new."""
    n, k = pos.shape
    coarse, fine_level = np.zeros(n, bool), np.zeros(n, bool)
    if L is None:
        return coarse, fine_level
    hot = np.zeros((len(L), 4 * k), np.float32)                # one-hot digits of the list
    hot[np.arange(len(L))[:, None], 4 * np.arange(k) + L] = 1
    rows = np.flatnonzero(valid)
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        allow = np.zeros((len(r), k, 4), np.float32)           # digits a matching training point may have
        group = np.zeros((len(r), k, 4), np.float32)           # the same with every feature unsettled: groups only
        for b in (0, 1):
            ok = (~settled[r]) | (fine[r] == b)
            idx = (2 * pos[r].astype(int) + b)[..., None]
            np.put_along_axis(allow, idx, ok[..., None].astype(np.float32), axis=2)
            np.put_along_axis(group, idx, 1.0, axis=2)
        # number of features on which each training point is compatible; a match is all k
        has_pattern = ((group.reshape(len(r), 4 * k) @ hot.T) > k - 0.5).any(1)
        has_match = ((allow.reshape(len(r), 4 * k) @ hot.T) > k - 0.5).any(1)
        coarse[r], fine_level[r] = ~has_pattern, has_pattern & ~has_match
    return coarse, fine_level


# Per-feature states: computed once, in feature_states(), and only aggregated everywhere else (PLAN.md, "Rules for
# metrics and checks"). No other code decides which state a feature is in.
SETTLED, INB, DISPLACED, BETWEEN, OFF, OTHER = range(6)
STATE_NAMES = ("settled", "in_between", "displaced", "between_groups", "off_outside", "other_group")


def feature_states(g, side, allowed=None):
    """The state of every feature, from g = |x| - A (in units of the feature's own a), side = on its source's side,
    and allowed = the features that may count as in between (None: all; nearest pair: the features in which the
    sample's final pair differs inside one group, see pair_fine). States:
      SETTLED    on its side, within NEAR a of a training value
      INB        in between: on its side, within 0.5a of its group's centre, and allowed
      DISPLACED  on its side and inside the data, neither of the above (outer part of a gap, or a feature in the middle
                 band that is not allowed: a nearest-pair blend across groups that stopped there)
      BETWEEN    off the data toward the other group: stopped between the groups (validity loss)
      OFF        off the data, outward (validity loss)
      OTHER      inside the other group (source loss)
    Also returned: central (on its side and within 0.5a of the centre, allowed or not: the unrestricted count, an
    extra column only), lev (in between at the other levels, same rule), dist (distance to the nearest training value
    of the group on its side), mem (within 3 rho), settled_any / settled_wide (within 0.05a / 0.25a of a training
    value on either side: the new-combination and copy counts use these, since a feature that changed group and sits
    on the other group's value is evidence of a coarse-level new combination)."""
    g = np.asarray(g, np.float64)
    ag = np.abs(g)
    ok = np.ones(g.shape, bool) if allowed is None else np.asarray(allowed, bool)
    off = ag > a + DELTA
    dist = np.abs(ag - a)
    central = side & (ag <= 0.5 * a)
    st = np.full(g.shape, DISPLACED, np.int8)
    st[side & (dist <= NEAR * a)] = SETTLED
    st[central & ok] = INB
    st[off & (g < 0)] = BETWEEN
    st[off & (g > 0)] = OFF
    st[(~side) & ~off] = OTHER
    return dict(state=st, central=central, off=off, dist=dist, mem=dist <= 3 * RHO, settled_any=dist <= NEAR * a,
                settled_wide=dist <= 0.25 * a, lev={Lv: side & (ag <= Lv * a) & ok for Lv in LEVELS}, ok=ok)


def pair_fine(y1, y2):
    """Features in which the final pair differs inside one group (fine), and in which it straddles groups."""
    diff = np.abs(y1 - y2) > 1e-9
    strad = diff & (np.sign(y1) != np.sign(y2))
    return diff & ~strad, strad


def final_pair(x, mu=None, Y=None, chunk=256):
    """The nearest pair at the final positions x, as the simulator's Pair smoothers choose it: with every combination
    present (mu: the four values, (4,) or (k, 4)) y1 is the per-coordinate nearest value and y2 flips the cheapest
    coordinate; over a list Y (N, k) the two nearest training points."""
    if Y is None:
        y1, y2, _ = PairImplicit(mu, 0.5).pair(x, RHO * RHO)
        return y1, y2
    y2n = (Y ** 2).sum(1)
    y1, y2 = np.empty_like(x), np.empty_like(x)
    for i in range(0, len(x), chunk):
        xs = x[i:i + chunk]
        d2 = (xs ** 2).sum(1)[:, None] - 2 * xs @ Y.T + y2n[None]
        j = np.argpartition(d2, 1, axis=1)[:, :2]
        o = np.take_along_axis(d2, j, 1).argsort(1)
        j = np.take_along_axis(j, o, 1)
        y1[i:i + chunk], y2[i:i + chunk] = Y[j[:, 0]], Y[j[:, 1]]
    return y1, y2


def x_from_raw(g, side, src, Av):
    """Final positions from a raw file: x = (sign of the side the feature is on) (A_j + g)."""
    C = np.where(np.asarray(src) >= 2, 1.0, -1.0)
    return np.where(side, C, -C) * (np.asarray(Av) + np.asarray(g, np.float64))


def pair_record(g, side, src, Av, d, mu=None, Y=None):
    """The fine-feature mask of a nearest-pair run's final pair: from the raw file's pair_fine if saved, otherwise
    recomputed from the final positions (S1 and R2a saved only the counts). Returns (fine, y1, y2, agree), agree =
    share of samples whose recomputed pair has the recorded numbers of differing and straddling features."""
    x = x_from_raw(g, side, src, Av)
    y1, y2 = final_pair(x, mu, Y)
    fine, strad = pair_fine(y1, y2)
    agree = float(((fine.sum(1) + strad.sum(1) == d["ndiff_end"]) & (strad.sum(1) == d["nstr_end"])).mean())
    if "pair_fine" in d:
        saved = np.unpackbits(d["pair_fine"], axis=1, count=g.shape[1]).astype(bool)
        agree = min(agree, float((saved == fine).all(1).mean()))
        fine = saved
    return fine, y1, y2, agree


def all_or_nothing(x, y1, y2, fine, ramp, ramp_switch, tight=0.05):
    """The all-or-nothing prediction on the quantity it is about: each fine feature's position along the pair's line,
    t = (x - y2) / (y1 - y2). Among samples on the ramp at the end whose final pair differs in two or more fine
    features, a sample violates when its fine features' t differ by more than `tight`. Counts, split by whether the
    pair changed while the sample was on the ramp."""
    multi = np.asarray(ramp, bool) & (fine.sum(1) >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(fine, (x - y2) / (y1 - y2), np.nan)
    t = np.where(multi[:, None], t, np.nan)
    rows = np.flatnonzero(multi)
    spread = np.zeros(len(x))
    if rows.size:
        spread[rows] = np.nanmax(t[rows], 1) - np.nanmin(t[rows], 1)
    wide = multi & (spread > tight)
    rsw = np.asarray(ramp_switch) > 0
    c = lambda m: int(m.sum())
    return dict(multi=c(multi), wide=c(wide), multi_rsw=c(multi & rsw), wide_rsw=c(wide & rsw), multi_norsw=c(multi & ~rsw),
                wide_norsw=c(wide & ~rsw))


def sample_class_arrays(rd, settled, settled_wide, central, valid, L):
    """Per-sample flags of what a sample is, from feature_states(): rd the nearest training value as a digit,
    settled / settled_wide its settled_any / settled_wide masks, and per sample central (some feature in between,
    state INB) and valid (no feature off the data). Every sample is exactly one of: invalid; copy (every feature
    settled, a training point); new (coarse or fine_level); interp_only (valid, neither, some feature in between);
    remainder (valid, neither, no feature in between: features sit in the outer half of a gap, or a nearest-pair
    blend across groups stopped in a group's middle band). wide is `new` with settled meaning within 0.25a."""
    pos, fine = rd >= 2, rd % 2
    coarse, fine_level = new_split(pos, fine, settled, valid, L)
    new = coarse | fine_level
    copy = settled.all(1) & ~new
    return dict(new=new, coarse=coarse, fine_level=fine_level, copy=copy,
                wide=settled_new(pos, fine, settled_wide, valid, L),
                interp_only=valid & ~copy & ~new & central, remainder=valid & ~copy & ~new & ~central)


def test_settled():
    """The cases PLAN.md names. Returns (ok, lines)."""
    A = 10.0
    dig = lambda *v: np.array([[int(np.argmin(np.abs(means(A) - t))) for t in v]], np.uint8)
    L2 = np.concatenate([dig(11, 9, -9), dig(11, 11, -11)])   # two listed points that differ only in fine values
    cases = [("blend 0.5/0.5 of two listed points that differ only in fine values", [11, 10, -10], L2, 0),
             ("blend 0.3/0.7 of the same two points", [11, 10.4, -10.4], L2, 0),
             ("a listed point itself", [11, 9, -9], L2, 0),
             ("settled on (11, 9, -11): a mix of the two parents' fine values, not in the list", [11, 9, -11], L2, 1),
             ("the same mix with one feature off the data", [11, 9, -7.5], L2, 0),
             ("(11, 10, -9) with (11, 9, -9) in the list", [11, 10, -9], dig(11, 9, -9), 0),
             ("(11, 10, -9) with (11, 11, -9) in the list", [11, 10, -9], dig(11, 11, -9), 0),
             ("(11, 10, -9) with neither in the list", [11, 10, -9], dig(11, 9, -11), 1),
             ("valid, groups match no listed point", [-11, 9, -9], L2, 1)]
    for name, x, want in (("coarse-level: (-11, 9, -9), group pattern not listed", [-11, 9, -9], (1, 0)),
                          ("fine-level: (11, 9, -11), group pattern listed", [11, 9, -11], (0, 1))):
        m = metrics(np.array([x], float), L2[:1], A, L2)
        cases_ok = (m["newcomb_coarse"], m["newcomb_fine"]) == want
        cases.append((name + f" -> coarse/fine {m['newcomb_coarse']:g}/{m['newcomb_fine']:g}, expected {want[0]}/{want[1]}"
                      + ("" if cases_ok else " MISMATCH"), x, L2, 1 if cases_ok else -1))
    ok, lines = True, []
    for name, x, L, want in cases:
        x = np.array([x], float)
        m = metrics(x, L[:1], A, L)
        got = m["newcomb_settled"]
        ok &= got == want and abs(m["newcomb_coarse"] + m["newcomb_fine"] - got) < 1e-12
        ok &= abs(m["validity_loss"] + m["copy_near"] + got + m["interp_only"] + m["remainder"] - 1) < 1e-12
        lines.append(f"  {name}: {got:g} (expected {want}); rounding only {m['newcomb']:g}, rounding and valid {m['newcomb_valid']:g}")
    full = metrics(np.array([[11, 9, -11.0]]), L2[:1], A, None)["newcomb_settled"]
    ok &= full == 0
    lines.append(f"  every combination in the list: {full:g} (expected 0)")
    return ok, lines


def test_lookalikes():
    """Hand-built samples for the lookalikes (PLAN.md, "Rules for metrics and checks"), scored as each smoother
    family is scored: per-feature, ball and exact over the list (every feature may be in between) and nearest pair
    (only the final pair's fine features). Returns (ok, lines)."""
    ok, lines = True, []

    def pair_rec(y1, y2):
        fine, strad = pair_fine(np.array([y1], float), np.array([y2], float))
        diff = fine | strad
        return dict(nstr_end=strad.sum(1), pair_fine=np.packbits(fine, axis=1),
                    jdiff_end=np.where(diff.any(1), diff.argmax(1), 65535)), fine

    def score(x, A, src, L=None, rec=None):
        x = np.array([x], float)
        src = np.array([src], np.uint8)
        return score_raw(np.abs(x) - A, np.sign(x) == np.where(src >= 2, 1.0, -1.0), src, L, rec)

    def expect(name, m, want):
        nonlocal ok
        got = {k_: (m[k_] if not isinstance(k_, tuple) else m[k_[0]][k_[1]]) for k_ in want}
        good = all(abs(float(got[k_]) - v) < 1e-12 for k_, v in want.items())
        tot = m["validity_loss"] + m["copy_near"] + m["newcomb_settled"] + m["interp_only"] + m["remainder"]
        good &= abs(tot - 1) < 1e-12 and m["Ef_lf"] <= m["Ef_lf_central"] + 1e-12
        ok &= good
        lines.append(f"  {name}: {'ok' if good else 'MISMATCH ' + str(got)}")

    A = 10.0
    # 1. a blend across groups that stops in a group's middle band: feature 2's pair goes 11 -> -9, it stops at 10
    rec, _ = pair_rec([11, 11], [11, -9])
    m = score([11, 10], A, [3, 3], None, rec)
    expect("cross-group blend stopped in the middle band, nearest pair: in between 0 everywhere", m,
           {("pooled", "interp"): 0, "Ef_lf": 0, "interp_only": 0, "remainder": 1, "validity_loss": 0, "source_loss": 0,
            ("pooled", "central"): 0.5})
    lv = all(v == 0 for v in m["pooled"]["levels"].values()) and m["hist"][0] == 1 and m["hist_lf"][0] == 1
    ok &= lv
    lines.append(f"      every level and both histograms read 0 in between: {'ok' if lv else 'MISMATCH'}")
    av = np.ones(2)
    mm = score_mixed(np.abs(np.array([[11.0, 10.0]])) - A, np.array([[True, True]]), np.array([[3, 3]], np.uint8), av, rec)
    hz = all(mm["halves"][h]["pooled"]["interp"] == 0 and mm["halves"][h]["Ef_lf"] == 0 for h in ("fine", "coarse")) \
        and mm["halves"]["both"]["lf_any"] == 0
    ok &= hz
    lines.append(f"      the same through score_mixed (both halves, every scale): {'ok' if hz else 'MISMATCH'}")
    m = score([11, 10], A, [3, 3])
    expect("the same position scored as a per-feature smoother: in between 1 of 2", m, {("pooled", "interp"): 0.5, "Ef_lf": 0.5, "interp_only": 1})
    # 2. a blend stopped between the groups: validity loss only
    for fam, rec in (("per-feature", None), ("nearest pair", pair_rec([11, 11], [11, -9])[0])):
        expect(f"blend stopped between the groups ({fam}): validity loss only", score([11, 0.0], A, [3, 3], None, rec),
               {"validity_loss": 1, "source_loss": 0, "Ef_lf": 0})
    # 3. fine features at 0.5a plus or minus a hair: all-or-nothing reads t, not the label
    y1, y2 = np.array([[11.0, 11.0]]), np.array([[9.0, 9.0]])
    fine, _ = pair_fine(y1, y2)
    for x, want, name in (([10.49, 10.51], 0, "fine features at 0.49a and 0.51a from the centre (t 0.745, 0.755)"),
                          ([10.0, 10.8], 1, "fine features at t 0.50 and 0.90")):
        r = all_or_nothing(np.array([x]), y1, y2, fine, np.array([True]), np.array([0]))
        good = r["multi"] == 1 and r["wide"] == want
        ok &= good
        lines.append(f"  all-or-nothing, {name}: violation {r['wide']} (expected {want}) {'ok' if good else 'MISMATCH'}")
    m = score([10.49, 10.51], A, [3, 3], None, pair_rec([11, 11], [9, 9])[0])
    expect("      the same samples' labels split (one in between, one not), which the test no longer uses", m, {("pooled", "interp"): 0.5})
    # 4. lookalikes for new combinations: rounding (test_settled) and a blend across groups landing on a training value
    A3 = 3.0
    rec, _ = pair_rec([4, 4], [4, -4])            # feature 2: 4 -> -4 at lambda = 3/4 passes A - a = 2
    L = np.array([[3, 3], [3, 0]], np.uint8)      # (4, 4) and (4, -4) listed; (4, 2) is not
    m = score([4, 2.0], A3, [3, 3], L, rec)
    expect("blend across groups landing on the group's other fine value (A = 3): settled count reads a fine-level new "
           "combination; the nearest-pair headline (final pair not straddling) does not", m,
           {"newcomb_fine": 1, "newcomb_fine_nostr": 0})
    return ok, lines


def metrics(x, src, A, L=None, pair=None):
    """Metrics of final positions x. The same function scores saved raw positions (score_raw)."""
    return score_raw(np.abs(x) - A, np.sign(x) == np.where(src >= 2, 1.0, -1.0), src, L, pair)


def score_raw(g, side, src, L=None, pair=None, allowed=None):
    """Every sample-level metric from what a run saves: g = |x| - A (offset from the centre of the group on x's
    side, in units of a), side = x is on its source's side, src digits; L the digit list or None when every
    combination is in it; pair the per-sample record of a nearest-pair run or None; allowed the features that may
    count as in between (nearest pair: its final pair's fine features, from pair_record or the record's pair_fine;
    None for every other smoother). The report stage calls this on the raw files of every run. Every per-feature
    decision comes from feature_states(); this function only aggregates it.

    Per sample: source loss = some feature OTHER; validity loss = some feature BETWEEN or OFF; loss-free = neither.
    Interpolation (in between, INB) is credited on loss-free samples: hist_lf is the histogram of in-between counts
    over loss-free samples as shares of all samples, so P(f >= c and neither loss) is a tail sum of it, and Ef_lf =
    E[f; loss-free]. hist and pooled.interp are the same over all samples. *_central: the unrestricted count (on its
    side within 0.5a of its centre, whatever the pair) - an extra column, never a headline. For nearest pair the
    *_nostr fields keep the earlier headline (unrestricted count on samples whose final pair does not straddle) as a
    cross-check of the new one. changed_settled: every feature settled and some feature not the source's value;
    changed_settled_new: of those, the share of all samples not in the list (the rate 1 - N/4^k is about these)."""
    g = np.asarray(g, np.float64)
    n, k = g.shape
    if pair is not None and allowed is None:
        if "pair_fine" not in pair:
            raise ValueError("nearest pair: pass allowed (the final pair's fine features; simulator.pair_record)")
        allowed = np.unpackbits(np.asarray(pair["pair_fine"]), axis=1, count=k).astype(bool)
    F = feature_states(g, side, allowed)
    st = F["state"]
    pos = side == (src >= 2)                       # the feature ends on the positive side
    wrong = ~side
    other, off = st == OTHER, F["off"]
    kept = side & ~off                             # R1's "coarse kept"
    inb = st == INB
    rd = (2 * pos + ((g > 0) == pos)).astype(np.uint8)   # nearest training value; g flips sign in the negative group
    dist, mem = F["dist"], F["mem"]
    near = F["settled_any"]
    flip = side & (rd != src)
    changed = (rd != src).any(1)
    inlist = np.ones(n, bool) if L is None else np.isin(row_keys(rd), row_keys(L))
    valid = ~off.any(1)
    loss_free = valid & ~other.any(1)
    cnt, cnt_c = inb.sum(1), F["central"].sum(1)
    hist = lambda c, m=None: (np.bincount(c if m is None else c[m], minlength=k + 1) / n).tolist()
    mean = lambda m: float(np.mean(m))
    cl = sample_class_arrays(rd, near, F["settled_wide"], inb.any(1), valid, L)
    allset = near.all(1)
    out = dict(
        pooled=dict(wrong=mean(wrong), other=mean(other), off=mean(off), wrong_and_off=mean(wrong & off),
                    hull_exit=mean(side & off), loss=mean(~kept), interp=mean(inb), central=mean(F["central"]),
                    levels={str(Lv): mean(m) for Lv, m in F["lev"].items()}, mem=mean(mem), near=mean(near), flip=mean(flip),
                    states={nm: mean(st == c) for c, nm in enumerate(STATE_NAMES)}),
        source_loss=mean(other.any(1)), validity_loss=mean(~valid), coarse_loss=mean((~kept).any(1)),
        source_loss_sign=mean(wrong.any(1)), loss_free=mean(loss_free),
        hist=hist(cnt), hist95=hist(F["lev"][0.95].sum(1)), hist_lf=hist(cnt, loss_free), Ef_lf=mean(cnt * loss_free) / k,
        hist_central=hist(cnt_c), hist_lf_central=hist(cnt_c, loss_free), Ef_lf_central=mean(cnt_c * loss_free) / k,
        all_mem=mean(mem.all(1)), copy=mean(mem.all(1) & inlist), copy_near=mean(allset & inlist),
        copy_src=mean(allset & ~changed), changed=mean(changed), newcomb=mean(~inlist),
        newcomb_valid=mean(~inlist & valid), newcomb_clean=mean(mem.all(1) & ~inlist), newcomb_near=mean(allset & ~inlist),
        changed_settled=mean(allset & changed), changed_settled_new=mean(allset & changed & ~inlist),
        newcomb_settled=mean(cl["new"]), newcomb_coarse=mean(cl["coarse"]), newcomb_fine=mean(cl["fine_level"]),
        newcomb_settled_025=mean(cl["wide"]), interp_only=mean(cl["interp_only"]), remainder=mean(cl["remainder"]))
    if pair is not None:
        ns = np.asarray(pair["nstr_end"]) == 0     # the final pair does not straddle groups
        out.update(straddle=mean(~ns), hist_lf_nostr=hist(cnt_c, loss_free & ns), Ef_lf_nostr=mean(cnt_c * (loss_free & ns)) / k,
                   Ef_nostr=mean(cnt_c * ns) / k, newcomb_fine_nostr=mean(cl["fine_level"] & ns),
                   newcomb_settled_nostr=mean(cl["new"] & ns), interp_only_nostr=mean(cl["interp_only"] & ns))
    return out


def save_raw(stage, name, x, src, A, extra):
    d = os.path.join(OUT, "raw", stage)
    os.makedirs(d, exist_ok=True)
    C = np.where(src >= 2, 1.0, -1.0)
    np.savez_compressed(os.path.join(d, name + ".npz"), g=(np.abs(x) - A).astype(np.float32),
                        side=np.packbits(np.sign(x) == C, axis=1), src=src, **(extra or {}))


# ------------------------------------------------------------------ R2c: mixed scales
def mixed_scales(k, R, s):
    """Per-feature (a_j, A_j): the first k/2 features fine (a = 1, A = R), the rest coarse (a = s, A = R s)."""
    av = np.where(np.arange(k) < k // 2, a, s * a)
    return av, R * av


def mixed_means(av, Av):
    """The four values of every feature, one row per coordinate: (k, 4)."""
    return np.stack([-Av - av, -Av + av, Av - av, Av + av], 1)


def halves_of(k):
    return {"fine": np.arange(k // 2), "coarse": np.arange(k // 2, k)}


def start_mixed(av, Av, r0, n, rng):
    """start(None, ...) with per-feature scales, call for call: at s = 1 it is the same draw."""
    k = len(av)
    C = rng.choice([-1.0, 1.0], (n, k))
    J = rng.choice([-1.0, 1.0], (n, k))
    src = (2 * (C > 0) + (J > 0)).astype(np.uint8)
    x = C * Av + J * av + r0 * rng.standard_normal((n, k))
    return x, src


class BoxMixed:
    """r1_product.score_box per coordinate with that feature's own width: h_j = a_j - sqrt(v)/24, which is R1's box
    rescaled by a_j (every length in the flow scales with the feature). At a_j = 1 it is R1's box."""

    def __init__(self, mu, av):
        self.mu, self.av = mu, av

    def __call__(self, x, v, track=False):
        h = self.av - math.sqrt(v) / 24
        return (r1.logp(x + h, v, self.mu) - r1.logp(x - h, v, self.mu)) / (2 * h)

    def finish(self, x):
        return None


def score_halves(gn, side, src, halves, pair=None, allowed=None):
    """Per-half interpolation and losses, gn = g / a_j (offsets in the feature's own units), states from
    feature_states(). A sample's losses are over all features (a sample with any loss is not loss-free); within a
    half: f_half = share of that half's features in between, hist_lf its histogram over loss-free samples (as shares
    of all samples), Ef_lf = E[f_half; loss-free]; source/validity/coarse loss caused by that half's features;
    atleast1 = P(>= 1 of the half in between) over all samples (r1_mixed_scale.py's criterion). For nearest pair
    also the *_nostr cross-checks (unrestricted count, final pair not straddling) and pair_in (share of samples whose
    final pair differs in this half)."""
    gn = np.asarray(gn, np.float64)
    n, k = gn.shape
    if pair is not None and allowed is None:
        allowed = np.unpackbits(np.asarray(pair["pair_fine"]), axis=1, count=k).astype(bool)
    F = feature_states(gn, side, allowed)
    st = F["state"]
    off, other = F["off"], st == OTHER
    kept = side & ~off
    interp, i95 = st == INB, F["lev"][0.95]
    valid = ~off.any(1)
    loss_free = valid & ~other.any(1)
    ns = None if pair is None else np.asarray(pair["nstr_end"]) == 0
    out = {}
    for name, cols in halves.items():
        m = len(cols)
        cnt, cnt_c = interp[:, cols].sum(1), F["central"][:, cols].sum(1)
        hist = lambda c, msk=None: (np.bincount(c if msk is None else c[msk], minlength=m + 1) / n).tolist()
        d = dict(m=m, hist=hist(cnt), hist_lf=hist(cnt, loss_free), hist95=hist(i95[:, cols].sum(1)),
                 Ef=float(cnt.mean() / m), Ef_lf=float((cnt * loss_free).mean() / m), atleast1=float((cnt > 0).mean()),
                 Ef_lf_central=float((cnt_c * loss_free).mean() / m),
                 source_loss=float(other[:, cols].any(1).mean()), validity_loss=float(off[:, cols].any(1).mean()),
                 coarse_loss=float((~kept[:, cols]).any(1).mean()),
                 pooled=dict(other=float(other[:, cols].mean()), off=float(off[:, cols].mean()),
                             wrong=float((~side[:, cols]).mean()), interp=float(interp[:, cols].mean()),
                             near=float(F["settled_any"][:, cols].mean()),
                             states={nm: float((st[:, cols] == c).mean()) for c, nm in enumerate(STATE_NAMES)}))
        if ns is not None:
            j = np.asarray(pair["jdiff_end"]).astype(int)
            d.update(hist_lf_nostr=hist(cnt_c, loss_free & ns), Ef_lf_nostr=float((cnt_c * (loss_free & ns)).mean() / m),
                     Ef_nostr=float((cnt_c * ns).mean() / m), pair_in=float(np.isin(j, cols).mean()))
        out[name] = d
    # every scale at once: both halves reach the share c (or at least one feature each) on one loss-free sample
    cf, cc = (interp[:, cols].sum(1) for cols in halves.values())
    mf, mc = (len(cols) for cols in halves.values())
    jc = lambda m, c: max(1, int(math.ceil(c * m - 1e-9)))
    both = lambda c, msk: float(((cf >= jc(mf, c)) & (cc >= jc(mc, c)) & msk).mean())
    out["both"] = dict(lf_c01=both(0.1, loss_free), lf_any=both(0, loss_free), all_any=both(0, np.ones(n, bool)))
    return out


def score_mixed(g, side, src, av, pair=None, allowed=None):
    """score_raw with every tolerance relative to the feature's own a (g divided by a_j; score_raw's thresholds are
    multiples of a = 1), plus the per-half breakdown."""
    gn = np.asarray(g, np.float64) / av
    out = score_raw(gn, side, src, None, pair, allowed)
    out["halves"] = score_halves(gn, side, src, halves_of(len(av)), pair, allowed)
    return out


def run_r2c(t):
    stage, k, R, N, rep, ir, r0, sm, n, spe, raw, s = t
    t0 = time.time()
    av, Av = mixed_scales(k, R, s)
    mu = mixed_means(av, Av)
    # common random numbers: the same draw at every s and for both smoothers
    x0, src = start_mixed(av, Av, r0, n, np.random.default_rng([TAG["r2c"], k, int(round(10 * R)), ir]))
    S = PairImplicit(mu, float(sm.split("_k")[1])) if sm.startswith("pair_k") else BoxMixed(mu, av)
    x, steps = integrate(x0, r0, S, spe)
    diag = S.finish(x)
    C = np.where(src >= 2, 1.0, -1.0)
    res = score_mixed(np.abs(x) - Av, np.sign(x) == C, src, av, diag[1] if diag else None)
    if diag is not None:
        res["pair"] = diag[0]
    res.update(stage=stage, k=k, A=R, R=R, s=s, N=None, rep=0, r0=r0, smoother=sm, n=n, steps=steps,
               label=f"R{R:g}_s{s:g}", seconds=round(time.time() - t0, 1))
    if raw:
        save_raw(stage, f"k{k}_R{R:g}_s{s:g}_r{r0:.4f}_{sm}", x, src, Av, diag[1] if diag else None)
    return res


def tasks_r2c(n, spe):
    return [("r2c", R2C_K, R, None, 0, ir, r0, sm, n, spe, True, s)
            for R in R2C_RS for s in R2C_SS for ir, r0 in enumerate(R0_GRID[R]) for sm in R2C_SMOOTHERS]


# ------------------------------------------------------------------ R2d: tilt
def tilt_values(A, theta):
    """The 16 points of one coordinate pair, rotated by theta: their projections on the first and on the second
    original axis (16 values each, one per training point of the block)."""
    mu = means(A)
    Y1, Y2 = np.meshgrid(mu, mu, indexing="ij")
    c, s = math.cos(theta), math.sin(theta)
    return (c * Y1 - s * Y2).ravel(), (s * Y1 + c * Y2).ravel()


def rot_pairs(x, theta, inverse=False):
    """Rotate every coordinate pair (0, 1), (2, 3), ... by theta (or back). At theta = 0 the identity, bit for bit."""
    c, s = math.cos(theta), math.sin(theta)
    if inverse:
        s = -s
    out = np.empty_like(x)
    out[:, 0::2] = c * x[:, 0::2] - s * x[:, 1::2]
    out[:, 1::2] = s * x[:, 0::2] + c * x[:, 1::2]
    return out


def start_tilt(k, A, theta, r0, n, rng):
    """start(None, ...) with the clean point rotated: x = R_theta y + r0 z. At theta = 0 it is R1's draw exactly."""
    C = rng.choice([-1.0, 1.0], (n, k))
    J = rng.choice([-1.0, 1.0], (n, k))
    src = (2 * (C > 0) + (J > 0)).astype(np.uint8)
    x = rot_pairs(C * A + J * a, theta) + r0 * rng.standard_normal((n, k))
    return x, src


class TiltBox:
    """Per-coordinate box on the original axes over the tilted data. Each coordinate sees only its own marginal: an
    equal-weight mixture over the projections of its block's 16 training points on that axis (the block-local
    construction of Davin's rerun/theory_tilt.py, with blocks of one coordinate). With every combination present
    that marginal is exact. Values that coincide (theta = 0: four of each) are merged; with equal multiplicities
    the weights drop out, so at theta = 0 this is r1_product.score_box bit for bit."""

    def __init__(self, A, theta, k):
        rows = []
        for p in tilt_values(A, theta):
            u, cnt = np.unique(np.round(p, 12), return_counts=True)
            if not (cnt == cnt[0]).all():
                raise ValueError("projected values coincide unevenly at this theta; use weights")
            rows.append(np.sort(p)[::cnt[0]])   # unrounded values, ascending (R1's order at theta = 0)
        self.mu = np.stack([rows[j % 2] for j in range(k)])   # (k, m): even coordinates first axis, odd second

    def __call__(self, x, v, track=False):
        h = a - math.sqrt(v) / 24
        return (r1.logp(x + h, v, self.mu) - r1.logp(x - h, v, self.mu)) / (2 * h)

    def finish(self, x):
        return None


def run_r2d(t, seed=None):
    stage, k, A, N, rep, ir, r0, sm, n, spe, raw, theta = t
    t0 = time.time()
    seed = seed if seed is not None else [TAG["r2d"], k, int(round(10 * A)), ir]   # the same draw at every theta
    x0, src = start_tilt(k, A, theta, r0, n, np.random.default_rng(seed))
    x, steps = integrate(x0, r0, TiltBox(A, theta, k), spe)
    xf = rot_pairs(x, theta, inverse=True)        # the data's own feature axes: where the sample is scored
    res = metrics(xf, src, A)
    ax = metrics(x, src, A)                       # the original axes, for reference only
    res["axes_frame"] = dict(source_loss=ax["source_loss"], validity_loss=ax["validity_loss"], Ef_lf=ax["Ef_lf"],
                             interp=ax["pooled"]["interp"])
    res.update(stage=stage, k=k, A=A, theta=theta, N=None, rep=0, r0=r0, smoother=sm, n=n, steps=steps,
               label=f"A{A:g}_th{theta:.4f}", seconds=round(time.time() - t0, 1))
    if raw:
        save_raw(stage, f"k{k}_A{A:g}_th{theta:.4f}_r{r0:.4f}", xf, src, A, {"x_axes": x.astype(np.float32)})
    return res, x, xf


def r2d_thetas(A):
    return sorted(set(R2D_THETAS) | {round(ta / A, 9) for ta in R2D_TA_SHARED})


def run_s1c(t):
    """S1c: as an S1 run, on a clustered list (task field 11 = G)."""
    stage, k, A, N, rep, ir, r0, smoother, n, spe, raw, G = t
    t0 = time.time()
    mu = means(A)
    L = get_clustered_list(k, N, A, G)
    x0, src = start(L, k, A, r0, n, np.random.default_rng([TAG["s1c"], k, int(round(10 * A)), N, G, ir]))
    S = build(smoother, mu, L, seed=[ir])
    x, steps = integrate(x0, r0, S, spe)
    diag = S.finish(x)
    res = metrics(x, src, A, L, diag[1] if diag else None)
    if diag is not None:
        res["pair"] = diag[0]
    res.update(stage=stage, k=k, A=A, N=N, rep=rep, G=G, r0=r0, smoother=smoother, n=n, steps=steps,
               label=f"A{A:g}_G{G}", seconds=round(time.time() - t0, 1))
    if raw:
        save_raw(stage, f"{s1c_name(k, A, N, G)}_r{r0:.4f}_{smoother}", x, src, A, diag[1] if diag else None)
    return res


def tasks_s1c(n, spe):
    return [("s1c", S1C_K, A, S1C_N, 0, ir, r0, sm, n, spe, True, G)
            for A in S1_AS for G in S1C_GS for ir, r0 in enumerate(R0_GRID[A]) for sm in S1C_SMOOTHERS]


def tasks_r2d(n, spe):
    return [("r2d", R2D_K, A, None, 0, ir, r0, "tiltbox", n, spe, True, th)
            for A in R2D_AS for th in r2d_thetas(A) for ir, r0 in enumerate(R2D_R0[A])]


# ------------------------------------------------------------------ one run
def setting_name(k, A, N, rep):
    return f"k{k}_A{A:g}_N{'all' if N is None else N}_rep{rep}"


def run_one(t):
    if t[0] == "r2c":
        return run_r2c(t)
    if t[0] == "r2d":
        return run_r2d(t)[0]
    if t[0] == "s1c":
        return run_s1c(t)
    stage, k, A, N, rep, ir, r0, smoother, n, spe, raw = t
    t0 = time.time()
    mu = means(A)
    L = None if N is None else get_list(k, N, A, rep)
    tag = TAG["s1" if stage == "s1b" else stage]   # S1b starts from S1's points
    x0, src = start(L, k, A, r0, n, np.random.default_rng([tag, k, int(round(10 * A)), N or 0, rep, ir]))
    S = build(smoother, mu, L, seed=[ir])
    x, steps = integrate(x0, r0, S, spe)
    diag = S.finish(x)
    res = metrics(x, src, A, L, diag[1] if diag else None)
    if diag is not None:
        res["pair"] = diag[0]
    res.update(stage=stage, k=k, A=A, N=N, rep=rep, r0=r0, smoother=smoother, n=n, steps=steps,
               seconds=round(time.time() - t0, 1))
    if raw:
        save_raw(stage, f"{setting_name(k, A, N, rep)}_r{r0:.4f}_{smoother}", x, src, A, diag[1] if diag else None)
    return res


def key(r):
    """Identity of a finished run; r2c adds s, r2d adds theta."""
    return (r["k"], r["A"], r["N"], r["rep"], round(r["r0"], 9), r["smoother"]) + tuple(
        round(r[f], 9) for f in ("s", "theta", "G") if f in r)


def tkey(t):
    """key() of the run a task will produce (task fields after the 11th are r2c's s, r2d's theta or s1c's G)."""
    return (t[1], t[2], t[3], t[4], round(t[6], 9), t[7]) + tuple(round(v, 9) for v in t[11:])


def tasks_s1(n, spe):
    pair = f"pair_k{S1_KAPPA:g}"
    listed = ["list_exact", pair, "exact", "box", f"splw_k{S1_KAPPA:g}"]
    out = []
    for A in S1_AS:
        for k in sorted(set(S1_KS) | {kn[0] for kn in S1_EXTRA}):
            for N in (S1_NS if k in S1_KS else [n_ for k_, n_ in S1_EXTRA if k_ == k]):
                for rep in range(S1_REPEAT[2] if (k, N) == S1_REPEAT[:2] else 1):
                    out += [("s1", k, A, N, rep, ir, r0, sm, n, spe, True) for ir, r0 in enumerate(R0_GRID[A]) for sm in listed]
            # full coverage, the end point of the coverage axis: list_exact is per-feature exact there
            out += [("s1", k, A, None, 0, ir, r0, sm, n, spe, True) for ir, r0 in enumerate(R0_GRID[A]) for sm in listed[1:]]
    return out


def tasks_s1b(n, spe, M, rules=(2,)):
    c = S1B
    return [("s1b", c["k"], c["A"], c["N"], c["rep"], ir, r0, f"ball{rule}_M{M}", n, spe, True)
            for rule in rules for ir, r0 in enumerate(R0_GRID[c["A"]])]


def tasks_r2a(n, spe):
    return [("r2a", k, A, None, 0, ir, r0, f"pair_k{kap:g}", n, spe, True)
            for A in R2A_AS for kap in R2A_KAPPAS for k in R2A_KS for ir, r0 in enumerate(R0_GRID[A])]


def cost(t):  # rough relative run time, to start the longest runs first
    _, k, A, N, rep, ir, r0, sm, n, spe, raw = t[:11]
    per = (N if (N and (sm == "list_exact" or sm.startswith("pair") or sm.startswith("ball"))) else 4) * (1 + k / 16)
    if sm.startswith("ball"):
        per *= 2 * int(sm.split("_M")[1])
    return per * math.log(r0 / RHO)


def run_grid(stage, tasks, args):
    path = os.path.join(OUT, f"{stage}_runs.json")
    runs = []
    if os.path.exists(path) and not (args.resume or args.fresh):
        raise SystemExit(f"{path} exists. Use --resume to keep its runs and add the missing ones, or --fresh to "
                         "start over and overwrite it.")
    if args.resume and os.path.exists(path):
        prev = json.load(open(path))
        if (prev["config"]["n"], prev["config"]["steps_per_efold"]) != (args.n, args.steps_per_efold):
            raise SystemExit(f"{path} was made with another --n or --steps_per_efold; move it away or match them")
        runs = prev["runs"]
        have = {key(r) for r in runs}
        tasks = [t for t in tasks if tkey(t) not in have]
        print(f"resuming: {len(runs)} runs on file, {len(tasks)} to do", flush=True)
    tasks.sort(key=lambda t: -cost(t))
    lists = {}
    for t in tasks + [(stage, r["k"], r["A"], r["N"], r["rep"]) + ((None,) * 6 + (r["G"],) if "G" in r else ()) for r in runs]:
        k, A, N, rep = t[1:5]
        G = t[11] if stage == "s1c" else None
        name = setting_name(k, A, N, rep) if G is None else s1c_name(k, A, N, G)
        if N is not None and name not in lists:
            L = get_list(k, N, A, rep) if G is None else get_clustered_list(k, N, A, G)
            lists[name] = dict(k=k, A=A, N=N, rep=rep, coverage=N / 4 ** k, **({} if G is None else dict(G=G)),
                               **list_geometry(L, A))
            d = os.path.join(OUT, "raw", stage)
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, f"list_{name}.npz"), L=L)
    config = dict(a=a, rho=RHO, delta=DELTA, eps=EPS, levels=LEVELS, near=NEAR, n=args.n,
                  steps_per_efold=args.steps_per_efold, r0_grid={str(A): v for A, v in R0_GRID.items()})
    if stage == "r2c":
        config.update(k=R2C_K, ss=R2C_SS, Rs=R2C_RS, smoothers=R2C_SMOOTHERS, layout="first k/2 fine (a = 1, A = R), "
                      "rest coarse (a = s, A = R s); raw g = |x| - A_j in absolute units", tolerances="relative to a_j")
    if stage == "s1c":
        config.update(k=S1C_K, N=S1C_N, Gs=S1C_GS, smoothers=S1C_SMOOTHERS,
                      list="G random group patterns, N // G distinct fine patterns under each (the first N % G one more)")
    if stage == "r2d":
        config.update(k=R2D_K, As=R2D_AS, thetas={str(A): r2d_thetas(A) for A in R2D_AS}, r0s={str(A): v for A, v in R2D_R0.items()},
                      frame="raw g, side scored in the feature axes (rotated back); x_axes = positions on the original axes")
    def save():  # atomic: a kill during the write leaves the previous file intact
        with open(path + ".tmp", "w") as f:
            json.dump(dict(config=config, lists=lists, runs=runs), f)
        os.replace(path + ".tmp", path)

    if not tasks:
        print(f"nothing to do: all {len(runs)} runs are in {path}", flush=True)
        return
    t0 = last = time.time()
    try:
        _run_pool(tasks, runs, save, args, t0, last)
    finally:
        save()  # also on Ctrl-C or an error in one run: everything finished so far is kept
    print("wrote", path, flush=True)


def _run_pool(tasks, runs, save, args, t0, last):
    with Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks)):
            runs.append(r)
            print(f"[{i + 1}/{len(tasks)}] {r.get('label') or setting_name(r['k'], r['A'], r['N'], r['rep'])} r0={r['r0']:.2f} "
                  f"{r['smoother']}: src {r['source_loss']:.3f} val {r['validity_loss']:.3f} Ef "
                  f"{r['pooled']['interp']:.3f} copy {r['copy_near']:.3f} new {r['newcomb_settled']:.3f} "
                  f"({r['seconds']}s, {time.time() - t0:.0f}s total)", flush=True)
            if time.time() - last >= 5:  # checkpoint after every finished run, at most once per 5 s
                save()
                last = time.time()


# ------------------------------------------------------------------ checks
def _check_r1(t):
    """One R1 grid point with R1's seed and 64 columns (must reproduce the stored run exactly), and an independent
    k = 16 run with this simulator's own seed (must agree within Monte Carlo error)."""
    A, r0, seed, sm, spe = t
    mu = means(A)
    x0, src = start(None, r1.KMAX, A, r0, N_SAMPLES, np.random.default_rng(seed))
    x, _ = integrate(x0, r0, build(sm, mu, None), spe)
    same = metrics(x, src, A)
    x0, src = start(None, 16, A, r0, N_SAMPLES, np.random.default_rng([TAG["check"], 1, seed]))
    x, _ = integrate(x0, r0, build(sm, mu, None), spe)
    return A, r0, sm, same, metrics(x, src, A)


def _check_pair(t):
    """Final positions for one smoother from a fixed start: (label, x, metrics, pair summary)."""
    label, k, A, N, r0, sm, implicit_list, spe, seed = t
    mu = means(A)
    L = None if N is None else make_list(k, N, [TAG["check"], 2, k, N])
    x0, src = start(None if (N is None or N == 4 ** k) else L, k, A, r0, N_SAMPLES, np.random.default_rng(seed))
    S = build(sm, mu, None if implicit_list else L)
    x, steps = integrate(x0, r0, S, spe)
    diag = S.finish(x)
    return label, x, metrics(x, src, A, L), diag[0] if diag else None, steps


def check(args):
    ok = True
    lines = []
    sel = None if args.checks == "all" else set(args.checks.split(","))
    want = lambda c: sel is None or c in sel
    say = lambda s: (lines.append(s), print(s, flush=True))
    r1runs = json.load(open(os.path.join(OUT, "r1_runs.json")))
    spe1 = r1runs["config"]["steps_per_efold"]
    stored = {(r["A"], r["r0"], r["smoother"]): r for r in r1runs["runs"]}
    # three R1 grid points (one per A), nearest stored onset to the target, both group-respecting smoothers
    pts = []
    for A, target in ((3.0, 0.5), (5.0, 1.0), (10.0, 2.5)):
        r0, seed = min(r1.grid(A), key=lambda rs: abs(math.log(rs[0] / target)))
        pts += [(A, r0, seed, sm, spe1) for sm in ("box", "splw_k0.5")]
    with Pool(args.procs) as pool:
        if want("i"):
            res1 = pool.map(_check_r1, pts)
            say(f"== check (i): R1 grid points, steps per e-fold {spe1:g}")
            say("  A    r0     smoother    quantity         R1 stored   same seed, k=64   own seed, k=16   z")
            for A, r0, sm, same, own in res1:
                ref = stored[(A, r0, sm)]
                rows = [("wrong", ref["pooled"]["wrong"], same["pooled"]["wrong"], own["pooled"]["wrong"], 64, 16),
                        ("hull_exit", ref["pooled"]["hull_exit"], same["pooled"]["hull_exit"], own["pooled"]["hull_exit"], 64, 16),
                        ("interp 0.5a", ref["pooled"]["interp"], same["pooled"]["interp"], own["pooled"]["interp"], 64, 16),
                        ("interp 0.95a", ref["pooled"]["levels"]["0.95"], same["pooled"]["levels"]["0.95"], own["pooled"]["levels"]["0.95"], 64, 16),
                        ("mem", ref["pooled"]["mem"], same["pooled"]["mem"], own["pooled"]["mem"], 64, 16),
                        ("coarse loss k=16", ref["per_k"]["16"]["coarse_loss"], None, own["coarse_loss"], 1, 1),
                        ("P(>=1 interp) k=16", 1 - ref["per_k"]["16"]["hist"][0], None, 1 - own["hist"][0], 1, 1),
                        ("coarse loss k=64", ref["per_k"]["64"]["coarse_loss"], same["coarse_loss"], None, 1, 1)]
                for name, p_ref, p_same, p_own, m1, m2 in rows:
                    z = None
                    if p_own is not None:
                        p = (p_ref + p_own) / 2
                        se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / (N_SAMPLES * m1) + 1 / (N_SAMPLES * m2)))
                        z = (p_own - p_ref) / se
                        if abs(z) > 3.5 and abs(p_own - p_ref) > 1e-4:
                            ok = False
                    if p_same is not None and abs(p_same - p_ref) > 1e-12:
                        ok = False
                    f = lambda v: "      -   " if v is None else f"{v:10.5f}"
                    say(f"  {A:<4g} {r0:<6.3f} {sm:<11s} {name:<18s} {f(p_ref)}   {f(p_same)}        {f(p_own)}   "
                        + ("" if z is None else f"{z:+.1f}"))
                if same["hist"] != ref["per_k"]["64"]["hist"]:
                    ok = False
                    say("  histogram of interpolated counts at k = 64 differs from the stored run")
            say("  (same seed must match to 1e-12 and the k = 64 histogram exactly; own seed within |z| <= 3.5)")

        if want("ii"):
            # (ii) k = 6, all 4096 combinations listed: list-based == implicit
            say("== check (ii): k = 6, all 4096 combinations listed explicitly against the implicit versions")
            jobs = []
            for A, r0 in ((3.0, 0.4), (3.0, 1.1), (10.0, 2.5)):
                seed = [TAG["check"], 2, int(A), int(100 * r0)]
                for sm in ("pair_k0.5", "list_exact"):
                    jobs += [(("list", A, r0, sm), 6, A, 4096, r0, sm, False, args.steps_per_efold, seed),
                             (("implicit", A, r0, sm), 6, A, 4096, r0, sm, True, args.steps_per_efold, seed)]
            res2 = {r[0]: r for r in pool.map(_check_pair, jobs)}
            say("  A    r0    smoother     max |dx|   samples with |dx| > 1e-6   largest metric difference")
            for A, r0 in ((3.0, 0.4), (3.0, 1.1), (10.0, 2.5)):
                for sm in ("pair_k0.5", "list_exact"):
                    _, xl, ml, dl, _ = res2[("list", A, r0, sm)]
                    _, xi, mi, di, _ = res2[("implicit", A, r0, sm)]
                    dx = np.abs(xl - xi).max(1)
                    flat = lambda m: np.array([m["source_loss"], m["validity_loss"], m["pooled"]["interp"], m["copy"],
                                               m["copy_near"], m["newcomb"], m["pooled"]["mem"], m["pooled"]["wrong"]])
                    dm = float(np.abs(flat(ml) - flat(mi)).max())
                    bad = int((dx > 1e-6).sum())
                    say(f"  {A:<4g} {r0:<5g} {sm:<12s} {dx.max():.2e}   {bad:5d} of {len(dx)}"
                        f"              {dm:.5f}")
                    if bad > 0.002 * len(dx) or dm > 0.002:
                        ok = False
                    if sm.startswith("pair"):
                        say(f"       pair at the end: differing features list {dl['end']['ndiff_mean']:.4f} / implicit "
                            f"{di['end']['ndiff_mean']:.4f}; on ramp {dl['end']['ramp']:.4f} / {di['end']['ramp']:.4f}; "
                            f"E[f] {ml['pooled']['interp']:.4f} / {mi['pooled']['interp']:.4f}")
            say("  (pass: at most 0.2% of samples differ by more than 1e-6 and no metric differs by more than 0.002)")

        if want("iii"):
            # (iii) 50 vs 100 steps per e-fold on nearest-pair runs: one sparse list, one implicit
            say("== check (iii): nearest pair, 50 against 100 steps per e-fold (same starts)")
            jobs = []
            cases = (("sparse k=8 N=1000 A=3 r0=1.1", 8, 3.0, 1000, 1.1), ("sparse k=16 N=4000 A=10 r0=3.6", 16, 10.0, 4000, 3.6),
                     ("implicit k=16 A=3 r0=0.8", 16, 3.0, None, 0.8))
            for label, k, A, N, r0 in cases:
                for spe in (50, 100):
                    jobs.append(((label, spe), k, A, N, r0, "pair_k0.5", N is None, spe, [TAG["check"], 3, k, int(A)]))
            res3 = {r[0]: r for r in pool.map(_check_pair, jobs)}
            agree = True
            for label, k, A, N, r0 in cases:
                _, x50, m50, d50, s50 = res3[(label, 50)]
                _, x100, m100, d100, s100 = res3[(label, 100)]
                dx = np.abs(x50 - x100).max(1)
                say(f"  {label}: steps {s50} / {s100}; samples moved by more than 0.05a: {(dx > 0.05).mean():.4f}, "
                    f"median |dx| {np.median(dx):.1e}")
                for name, f in (("source loss", lambda m: m["source_loss"]), ("validity loss", lambda m: m["validity_loss"]),
                                ("E[f]", lambda m: m["pooled"]["interp"]), ("P(f>=0.1)", lambda m: sum(m["hist"][int(math.ceil(0.1 * k - 1e-9)):])),
                                ("copy (0.05a)", lambda m: m["copy_near"]), ("new combination", lambda m: m["newcomb"])):
                    say(f"      {name:<16s} {f(m50):.4f} / {f(m100):.4f}")
                    if abs(f(m50) - f(m100)) > 0.01:
                        agree = False
                if (dx > 0.05).mean() > 0.01:
                    agree = False
            say(f"  50 and 100 steps per e-fold {'agree' if agree else 'do NOT agree'} (metrics within 0.01 and at most 1% of "
                f"samples moved by more than 0.05a). The grids use 100 either way, as R1 does.")
    if want("iv"):
        # (iv) the ball in one dimension with one antithetic pair is R1's box
        say("== check (iv): ball over the list at k = 1 (the four values, M = 1) against r1_product's box")
        for A, r0 in ((3.0, 0.6), (10.0, 2.5)):
            mu = means(A)
            x0, src = start(None, 1, A, r0, N_SAMPLES, np.random.default_rng([TAG["check"], 4, int(A)]))
            xb, _ = integrate(x0, r0, build("ball2_M1", mu, make_list(1, 4, 0)), args.steps_per_efold)
            xr, _ = integrate(x0, r0, build("box", mu, None), args.steps_per_efold)
            d = float(np.abs(xb - xr).max())
            say(f"  A = {A:g}, r0 = {r0:g}: max |dx| {d:.2e}; interpolated {metrics(xb, src, A)['pooled']['interp']:.4f} / "
                f"{metrics(xr, src, A)['pooled']['interp']:.4f}")
            if d > 1e-6:
                ok = False
        say("  (pass: max |dx| <= 1e-6)")
    if want("v"):
        say("== check (v): the settled new-combination metric on the cases PLAN.md names (A = 10, three features)")
        t_ok, t_lines = test_settled()
        for line in t_lines:
            say(line)
        ok = ok and t_ok
    if want("xi"):
        say("== check (xi): lookalikes, scored per smoother family (PLAN.md, Rules for metrics and checks)")
        t_ok, t_lines = test_lookalikes()
        for line in t_lines:
            say(line)
        ok = ok and t_ok
    if want("xii"):
        say("== check (xii): S1c clustered lists: exactly G group patterns and N distinct points")
        L = make_clustered_list(3, 8, 2, [1])      # hand-sized: 2 group patterns, 4 of the 8 fine patterns under each
        g_, c_ = np.unique(L >> 1, axis=0, return_counts=True)
        good = len(g_) == 2 and (c_ == 4).all() and len(np.unique(L, axis=0)) == 8
        ok &= good
        say(f"  k = 3, N = 8, G = 2: group patterns {len(g_)}, points per group {c_.tolist()}, distinct "
            f"{len(np.unique(L, axis=0))}: {'ok' if good else 'NO'}")
        for A in S1_AS:
            for G in S1C_GS:
                L = get_clustered_list(S1C_K, S1C_N, A, G)
                g_, c_ = np.unique(L >> 1, axis=0, return_counts=True)
                nd = len(np.unique(L, axis=0))
                good = (len(g_) == G and nd == S1C_N and len(L) == S1C_N and c_.min() == S1C_N // G
                        and c_.max() == -(-S1C_N // G) and L.max() <= 3)
                ok &= good
                geo = list_geometry(L, A)
                say(f"  A = {A:g}, G = {G}: group patterns {len(g_)}, distinct points {nd} of {len(L)}, points per group "
                    f"{c_.min()}-{c_.max()}: {'ok' if good else 'NO'}; nearest neighbour crosses groups "
                    f"{geo['nn_share_straddle']:.3f}, differs in {geo['nn_ndiff_mean']:.2f} features, distance {geo['nn_dist_median']:.2f}")
    ok = check_r2cd(args, want, say) and ok
    say("ALL CHECKS PASSED" if ok else "A CHECK FAILED")
    if sel is not None:
        say(f"(subset of checks: {', '.join(sorted(sel))})")
    open(os.path.join(OUT, "check_report.txt" if sel is None else "check_report_partial.txt"), "w").write("\n".join(lines) + "\n")
    return ok


def _job_r2c(t):
    """One mixed-scale run from a given seed: (label, x, src, pair raw record or None, score_mixed result)."""
    label, R, s, r0, sm, seed, n, spe = t
    av, Av = mixed_scales(R2C_K, R, s)
    mu = mixed_means(av, Av)
    x0, src = start_mixed(av, Av, r0, n, np.random.default_rng(seed))
    S = PairImplicit(mu, float(sm.split("_k")[1])) if sm.startswith("pair_k") else BoxMixed(mu, av)
    x, _ = integrate(x0, r0, S, spe)
    diag = S.finish(x)
    C = np.where(src >= 2, 1.0, -1.0)
    return label, x, src, diag[1] if diag else None, score_mixed(np.abs(x) - Av, np.sign(x) == C, src, av, diag[1] if diag else None)


def _job_1d(t):
    """One feature (a_j, A_j) alone with n samples: its per-feature rates (in between, coarse loss), the exact
    per-feature reference for check (vii) at that onset, with no interpolation between R1's onsets."""
    label, aj, Aj, r0, seed, n, spe = t
    av, Av = np.array([aj]), np.array([Aj])
    x0, src = start_mixed(av, Av, r0, n, np.random.default_rng(seed))
    x, _ = integrate(x0, r0, BoxMixed(mixed_means(av, Av), av), spe)
    C = np.where(src >= 2, 1.0, -1.0)
    m = score_mixed(np.abs(x) - Av, np.sign(x) == C, src, av)
    return label, m["pooled"]["interp"], m["pooled"]["loss"]


def _job_r2d(t):
    label, A, theta, r0, seed, n, spe = t
    res, x, xf = run_r2d(("r2d", R2D_K, A, None, 0, 0, r0, "tiltbox", n, spe, False, theta), seed=seed)
    x0, src = start(None, R2D_K, A, r0, n, np.random.default_rng(seed))
    return label, res, x, xf, src


def _z(p1, p2, n1, n2):
    p = (p1 + p2) / 2
    se = math.sqrt(max(p * (1 - p), 1e-12) * (1 / n1 + 1 / n2))
    return (p2 - p1) / se, se


def _zmean(h1, h2, k):
    """z of the difference of E[f] between two runs from their histograms of interpolated counts (shares)."""
    c = np.arange(len(h1)) / k
    m1, m2 = float((np.array(h1) * c).sum()), float((np.array(h2) * c).sum())
    v1 = float((np.array(h1) * c ** 2).sum()) - m1 ** 2
    v2 = float((np.array(h2) * c ** 2).sum()) - m2 ** 2
    se = math.sqrt(max(v1 + v2, 1e-12) / N_SAMPLES)
    return m1, m2, (m2 - m1) / se


def brute_tilt_block(A, theta, xs, vs, axis):
    """Brute force on one 16-point 2D block: integrate the 2D mixture over the other coordinate on a fine grid, and
    return the box score and the posterior mean of the projected value along `axis` at each (x, v)."""
    Y = np.array([[y1, y2] for y1 in means(A) for y2 in means(A)])
    c, s = math.cos(theta), math.sin(theta)
    RY = Y @ np.array([[c, s], [-s, c]])            # rows: R_theta y
    t = np.arange(-A - 40, A + 40, 0.002)            # the other coordinate
    out_s, out_m = [], []
    for v in vs:
        h = a - math.sqrt(v) / 24
        lw = np.log(np.full_like(t, t[1] - t[0]))      # trapezoid weights, in logs (densities underflow far out)
        lw[[0, -1]] -= math.log(2)
        def marg(x):
            pt = np.stack([np.full_like(t, x), t], 1) if axis == 0 else np.stack([t, np.full_like(t, x)], 1)
            q = -((pt[:, None, :] - RY[None]) ** 2).sum(-1) / (2 * v) - math.log(2 * math.pi * v) + lw[:, None]
            m = q.max(0)
            ld = m + np.log(np.exp(q - m).sum(0))      # log of each component's marginal at x
            w = np.exp(ld - ld.max())
            return ld.max() + math.log(w.sum() / 16), (w * RY[:, axis]).sum() / w.sum()
        for x in xs:
            lpp, _ = marg(x + h)
            lpm, _ = marg(x - h)
            out_s.append((lpp - lpm) / (2 * h))
            out_m.append(marg(x)[1])
    return np.array(out_s), np.array(out_m)


def check_r2cd(args, want, say):
    ok = True
    spe = args.steps_per_efold
    r1runs = json.load(open(os.path.join(OUT, "r1_runs.json")))
    stored = {(r["A"], r["r0"], r["smoother"]): r for r in r1runs["runs"]}
    r1pt = lambda A, target: min(r1.grid(A), key=lambda rs: abs(math.log(rs[0] / target)))
    jobs, djobs = [], []
    PAIR_PTS = ((3.0, 4), (10.0, 6))                      # (R, index into R0_GRID[R])
    BOX_PTS = ((3.0, 0.5959), (10.0, 1.3516))             # R1 grid onsets
    MIX_PTS = ((3.0, 2.0, (3, 4, 5)), (5.0, 3.0, (4, 6, 7)), (10.0, 5.0, (6, 7, 8)))
    if want("vi"):
        for R, ir in PAIR_PTS:
            r0 = R0_GRID[R][ir]
            jobs += [(("pair_same", R, ir), R, 1.0, r0, "pair_k0.5", [TAG["r2a"], R2C_K, int(round(10 * R)), 0, 0, ir], N_SAMPLES, spe),
                     (("pair_own", R, ir), R, 1.0, r0, "pair_k0.5", [TAG["check"], 6, int(round(10 * R)), ir], N_SAMPLES, spe)]
        for R, target in BOX_PTS:
            r0, seed = r1pt(R, target)
            jobs += [(("box_same", R, r0), R, 1.0, r0, "box", seed, N_SAMPLES, r1runs["config"]["steps_per_efold"]),
                     (("box_own", R, r0), R, 1.0, r0, "box", [TAG["check"], 7, int(round(10 * R))], N_SAMPLES, spe)]
    ojobs = []
    N1 = 100000
    if want("vii"):
        for R, s, irs in MIX_PTS:
            jobs += [(("mix", R, s, ir), R, s, R0_GRID[R][ir], "box", [TAG["check"], 8, int(round(10 * R)), int(s), ir], N_SAMPLES, spe)
                     for ir in irs]
            for ir in irs:
                for half, aj in (("fine", 1.0), ("coarse", s)):
                    ojobs.append(((half, R, s, ir), aj, R * aj, R0_GRID[R][ir], [TAG["check"], 9, int(round(10 * R)), int(s), ir,
                                                                              int(aj)], N1, spe))
    if want("viii"):
        for A, target in BOX_PTS:
            r0, seed = r1pt(A, target)
            djobs.append((("tilt0", A, r0), A, 0.0, r0, seed, N_SAMPLES, r1runs["config"]["steps_per_efold"]))
    with Pool(args.procs) as pool:
        res = {r[0]: r for r in pool.map(_job_r2c, sorted(jobs, key=lambda j: j[4]))} if jobs else {}
        dres = {r[0]: r for r in pool.map(_job_r2d, djobs)} if djobs else {}
        ores = {r[0]: r for r in pool.map(_job_1d, ojobs)} if ojobs else {}

    if want("vi"):
        say("== check (vi): R2c at s = 1 against R2a (nearest pair) and R1 (box), k = 64")
        for R, ir in PAIR_PTS:
            r0 = R0_GRID[R][ir]
            _, x, src, pr, m = res[("pair_same", R, ir)]
            f = np.load(os.path.join(OUT, "raw", "r2a", f"{setting_name(64, R, None, 0)}_r{r0:.4f}_pair_k0.5.npz"))
            C = np.where(src >= 2, 1.0, -1.0)
            same = (np.array_equal((np.abs(x) - R).astype(f["g"].dtype), f["g"]) and np.array_equal(src, f["src"])
                    and np.array_equal(np.packbits(np.sign(x) == C, axis=1), f["side"])
                    and np.array_equal(pr["nstr_end"], f["nstr_end"]))
            ok &= same
            say(f"  pair, R2a's seed, R = {R:g}, r0 = {r0:.3f}: final positions, sides and final pairs equal R2a's raw file "
                f"({f['g'].dtype}): {'yes' if same else 'NO'}")
            fg, fside = f["g"].astype(np.float64), np.unpackbits(f["side"], axis=1, count=64).astype(bool)
            frec = {q: f[q] for q in f.files if q not in ("g", "side", "src")}
            ffine = pair_record(fg, fside, f["src"], R, frec, mu=means(R))[0]   # R2a saved only the counts
            ref = score_raw(fg, fside, f["src"], None, frec, ffine)
            mo = res[("pair_own", R, ir)][4]
            for name, p1, p2 in (("source loss", ref["source_loss"], mo["source_loss"]),
                                 ("validity loss", ref["validity_loss"], mo["validity_loss"]),
                                 ("P(>= 1 interp)", 1 - ref["hist"][0], 1 - mo["hist"][0]),
                                 ("straddle", ref["straddle"], mo["straddle"])):
                z, _ = _z(p1, p2, N_SAMPLES, N_SAMPLES)
                ok &= abs(z) <= 3.5 or abs(p1 - p2) < 1e-4
                say(f"      own seed: {name:<15s} R2a {p1:.4f}  R2c {p2:.4f}  z {z:+.1f}")
            m1, m2, z = _zmean(ref["hist_lf"], mo["hist_lf"], 64)
            ok &= abs(z) <= 3.5
            say(f"      own seed: E[f] loss-free  R2a {m1:.4f}  R2c {m2:.4f}  z {z:+.1f}")
        for R, target in BOX_PTS:
            r0, _ = r1pt(R, target)
            _, x, src, _, m = res[("box_same", R, r0)]
            C = np.where(src >= 2, 1.0, -1.0)
            sr = r1.score_run(x, C, means(R), R)
            ref = stored[(R, r0, "box")]
            same = sr["per_k"]["64"]["hist"] == ref["per_k"]["64"]["hist"] and all(
                abs(sr["pooled"][q] - ref["pooled"][q]) <= 1e-12 for q in ("wrong", "hull_exit", "interp", "mem"))
            ok &= same
            say(f"  box, R1's seed, R = {R:g}, r0 = {r0:.4f}: R1's stored k = 64 histogram and pooled rates reproduced "
                f"exactly: {'yes' if same else 'NO'}")
            mo = res[("box_own", R, r0)][4]
            for name, p1, p2 in (("coarse loss", ref["per_k"]["64"]["coarse_loss"], mo["coarse_loss"]),
                                 ("P(>= 1 interp)", 1 - ref["per_k"]["64"]["hist"][0], 1 - mo["hist"][0])):
                z, _ = _z(p1, p2, N_SAMPLES, N_SAMPLES)
                ok &= abs(z) <= 3.5 or abs(p1 - p2) < 1e-4
                say(f"      own seed: {name:<15s} R1 {p1:.4f}  R2c {p2:.4f}  z {z:+.1f}")
            m1, m2, z = _zmean(ref["per_k"]["64"]["hist"], mo["hist"], 64)
            ok &= abs(z) <= 3.5
            say(f"      own seed: E[f] (all)      R1 {m1:.4f}  R2c {m2:.4f}  z {z:+.1f}")
        say("  (pass: same seed reproduces the stored run exactly; own seed within |z| <= 3.5)")

    if want("vii"):
        import r1_mixed_scale as rms
        say("== check (vii): R2c box against single-feature references at the same onset (n = 100000 each, combined by")
        say("   independence: the exact form of r1_mixed_scale.py's argument), and against r1_mixed_scale.py itself (R1's rates")
        say("   interpolated linearly in log r0 between R1's onsets; information only, see the note below)")
        say("  R    s    r0      quantity                  reference  simulated  diff     z      | r1_mixed_scale  diff")
        r1r = r1runs["runs"]
        for R, s, irs in MIX_PTS:
            cur = rms.curves(r1r, R, "box", "0.5")
            for ir in irs:
                r0 = R0_GRID[R][ir]
                m = res[("mix", R, s, ir)][4]
                _, pf, lf = ores[("fine", R, s, ir)]
                _, pc, lc = ores[("coarse", R, s, ir)]
                ilf, ipf = cur(np.array([r0]))
                ilc, ipc = cur(np.array([r0 / s]))
                b = lambda P, n_: P * (1 - P) / n_                      # binomial variance of a share
                d32 = lambda p_: (32 * (1 - p_) ** 31) ** 2 * b(p_, N1)  # delta method: variance of 1 - (1 - p)^32
                Pl, Pf, Pc = 1 - (1 - lf) ** 32 * (1 - lc) ** 32, 1 - (1 - pf) ** 32, 1 - (1 - pc) ** 32
                rows = [("coarse loss, all 64", Pl, m["coarse_loss"], 1 - (1 - ilf[0]) ** 32 * (1 - ilc[0]) ** 32,
                         b(Pl, N_SAMPLES) + d32(lf) + d32(lc)),
                        ("P(>= 1 in between), fine", Pf, m["halves"]["fine"]["atleast1"], 1 - (1 - ipf[0]) ** 32, b(Pf, N_SAMPLES) + d32(pf)),
                        ("P(>= 1 in between), coarse", Pc, m["halves"]["coarse"]["atleast1"], 1 - (1 - ipc[0]) ** 32, b(Pc, N_SAMPLES) + d32(pc)),
                        ("E[f], fine half", pf, m["halves"]["fine"]["Ef"], ipf[0], b(pf, 32 * N_SAMPLES) + b(pf, N1)),
                        ("E[f], coarse half", pc, m["halves"]["coarse"]["Ef"], ipc[0], b(pc, 32 * N_SAMPLES) + b(pc, N1))]
                for name, p, q, pi, var in rows:
                    z = (q - p) / math.sqrt(max(var, 1e-12))
                    good = abs(z) <= 3.5 or abs(q - p) < 1e-3
                    ok &= good
                    say(f"  {R:<4g} {s:<4g} {r0:<7.3f} {name:<27s} {p:.4f}     {q:.4f}     {q - p:+.4f}  {z:+5.1f}  | {pi:.4f}          "
                        f"{q - pi:+.4f}" + ("" if good else "  FAIL"))
        say("  (pass: |z| <= 3.5 against the reference; s.e. from both sample sizes. The r1_mixed_scale column differs most where")
        say("   the per-feature rate rises steeply between two of R1's onsets: its log-linear interpolation overstates it there)")

    if want("viii"):
        say("== check (viii): R2d at theta = 0 against R1 box with R1's seed, k = 64")
        for A, target in BOX_PTS:
            r0, seed = r1pt(A, target)
            _, mres, x, xf, src = dres[("tilt0", A, r0)]
            C = np.where(src >= 2, 1.0, -1.0)
            sr = r1.score_run(x, C, means(A), A)
            ref = stored[(A, r0, "box")]
            x0, _ = start(None, R2D_K, A, r0, N_SAMPLES, np.random.default_rng(seed))
            xr, _ = integrate(x0, r0, build("box", means(A), None), r1runs["config"]["steps_per_efold"])
            dx = float(np.abs(x - xr).max())
            same = (sr["per_k"]["64"]["hist"] == ref["per_k"]["64"]["hist"] and dx == 0.0 and all(
                abs(sr["pooled"][q] - ref["pooled"][q]) <= 1e-12 for q in ("wrong", "hull_exit", "interp", "mem")))
            frame = np.array_equal(x, xf) and json.dumps(metrics(x, src, A), sort_keys=True) == json.dumps(mres_strip(mres), sort_keys=True)
            ok &= same and frame
            say(f"  A = {A:g}, r0 = {r0:.4f}: max |x - x_R1box| = {dx:.1e}; R1's stored histogram and pooled rates "
                f"reproduced exactly: {'yes' if same else 'NO'}; scoring rotated back = scoring on the original axes: "
                f"{'yes' if frame else 'NO'}")
        say("  (pass: bit-identical positions, identical stored rates, and the scoring frame changes nothing at theta = 0)")

    if want("ix"):
        say("== check (ix): TiltBox's per-coordinate marginal against brute force on one 16-point 2D block")
        worst = 0.0
        for A, theta in ((3.0, 0.1), (10.0, 0.05), (3.0, 0.5)):
            tb = TiltBox(A, theta, 2)
            xs = np.linspace(-A - 2.5, A + 2.5, 9)
            vs = (0.04, 0.25, 1.0, 4.0)
            for axis in (0, 1):
                bs, bm = brute_tilt_block(A, theta, xs, vs, axis)
                an_s = np.concatenate([tb(np.c_[xs, xs], v)[:, axis] for v in vs])
                an_m = []
                for v in vs:
                    q = -((xs[:, None] - tb.mu[axis][None]) ** 2) / (2 * v)
                    w = np.exp(q - q.max(1, keepdims=True))
                    an_m.append((w * tb.mu[axis]).sum(1) / w.sum(1))
                an_m = np.concatenate(an_m)
                es = float(np.max(np.abs(an_s - bs) / np.maximum(1, np.abs(bs))))
                em = float(np.max(np.abs(an_m - bm)))
                worst = max(worst, es, em) if np.isfinite([es, em]).all() else np.inf
                say(f"  A = {A:g}, theta = {theta:g}, axis {axis}: box score max rel. diff {es:.1e}; posterior mean of "
                    f"the projected value max |diff| {em:.1e} (36 points, v = 0.04 to 4)")
        ok &= worst <= 1e-6
        say("  (pass: <= 1e-6)")

    if want("x"):
        say("== check (x): mixed-scale metric on hand-built samples (fine a = 1, A = 3; coarse a = 5, A = 15; source digits 3, 3)")
        av, Av = np.array([1.0, 5.0]), np.array([3.0, 15.0])
        src = np.array([[3, 3]], np.uint8)
        cases = [  # x, expected: (validity, source, fine interp, coarse interp, copy_near, interp_only, remainder)
            ("fine in between at its centre, coarse settled 0.2 off a value (0.04 a_coarse)", [3.0, 20.2], (0, 0, 1, 0, 0, 1, 0)),
            ("fine settled, coarse 0.4 beyond its hull (< 0.1 a_coarse: not off)", [4.0, 20.4], (0, 0, 0, 0, 0, 0, 1)),
            ("fine settled, coarse 2.0 from its group centre (<= 0.5 a_coarse: interpolated)", [4.0, 17.0], (0, 0, 0, 1, 0, 1, 0)),
            ("both settled, coarse 0.2 off (a copy in its own units)", [4.0, 20.2], (0, 0, 0, 0, 1, 0, 0)),
            ("fine 0.2 beyond its hull (> 0.1 a_fine: off the data)", [4.2, 20.0], (1, 0, 0, 0, 0, 0, 0)),
            # source loss is not validity loss: the shares (copy / new / interp_only / remainder) partition valid samples.
            # A feature at the other group's centre is in state "other group", not "in between" (feature_states), so
            # this valid sample is remainder, not interp_only
            ("fine inside the other group", [-3.0, 20.0], (0, 1, 0, 0, 0, 0, 1))]
        for name, x, want_ in cases:
            x = np.array([x])
            m = score_mixed(np.abs(x) - Av, np.sign(x) == 1.0, src, av)
            got = (m["validity_loss"], m["source_loss"], m["halves"]["fine"]["pooled"]["interp"],
                   m["halves"]["coarse"]["pooled"]["interp"], m["copy_near"], m["interp_only"], m["remainder"])
            good = tuple(float(v) for v in want_) == tuple(float(v) for v in got)
            ok &= good
            say(f"  {name}: {'ok' if good else 'MISMATCH ' + str(got)}")
        absm = score_raw(np.abs(np.array([[3.0, 20.2]])) - Av, np.array([[True, True]]), src)
        say(f"  (for contrast, the first sample scored with absolute tolerances: coarse feature settled "
            f"{int(absm['pooled']['near'] * 2)} of 1, i.e. it would not count as on a training value)")
    return ok


def mres_strip(res):
    """A run_r2d result without the fields metrics() does not produce."""
    return {k: v for k, v in res.items() if k not in ("axes_frame", "stage", "k", "A", "theta", "N", "rep", "r0", "smoother",
                                                      "n", "steps", "label", "seconds")}


def mtest(args):
    """Choose the ball's M: double it on a small test (S1b's setting and list, fewer samples, two onsets, the same
    starts for every M) until the metrics stop changing. Writes out/s1b_mtest.txt."""
    c, n = S1B, args.n_mtest
    grid = R0_GRID[c["A"]]
    irs = [int(np.argmin(np.abs(np.log(np.array(grid) / t)))) for t in (0.6, 1.5)]
    Ms = [8, 16, 32, 64]
    tasks = [("s1b", c["k"], c["A"], c["N"], c["rep"], ir, grid[ir], f"ball2_M{M}", n, args.steps_per_efold, False)
             for ir in irs for M in Ms]
    tasks += [("s1b", c["k"], c["A"], c["N"], c["rep"], ir, grid[ir], sm, n, args.steps_per_efold, False)
              for ir in irs for sm in ("list_exact", "box")]
    with Pool(args.procs) as pool:
        res = {(r["r0"], r["smoother"]): r for r in pool.map(run_one, sorted(tasks, key=lambda t: -cost(t)))}
    lines = [f"S1b: choice of M. k = {c['k']}, N = {c['N']}, A = {c['A']:g}, n = {n} samples, rule (ii), same starts for every M.",
             f"Binomial standard error of a rate p at this n: sqrt(p(1-p)/{n}) <= {0.5 / math.sqrt(n):.3f}.",
             "  r0      smoother       source   validity  E[f]     P(>=1)   copy5    new comb.  per-feature: mem    off      seconds"]
    for ir in irs:
        for sm in [f"ball2_M{M}" for M in Ms] + ["list_exact", "box"]:
            r = res[(grid[ir], sm)]
            lines.append(f"  {grid[ir]:<7.3f} {sm:<14s} {r['source_loss']:.3f}    {r['validity_loss']:.3f}     {r['pooled']['interp']:.4f}   "
                         f"{sum(r['hist'][1:]):.3f}    {r['copy_near']:.3f}    {r['newcomb_settled']:.3f}                   "
                         f"{r['pooled']['mem']:.4f} {r['pooled']['off']:.4f}   {r['seconds']}")
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "s1b_mtest.txt"), "w").write(txt)
    print(txt, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check", "s1", "s1b", "s1b_m", "s1c", "r2a", "r2c", "r2d", "test_metric"], required=True)
    ap.add_argument("--checks", default="all", help="check: comma-separated subset of i..x (a subset writes "
                    "out/check_report_partial.txt instead of out/check_report.txt)")
    ap.add_argument("--ball_M", type=int, default=BALL_M, help="s1b: antithetic pairs per score evaluation")
    ap.add_argument("--ball_rule1", action="store_true", help="s1b: also run radius rule (i), w = h(v)")
    ap.add_argument("--n_mtest", type=int, default=500, help="s1b_m: samples per run")
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--steps_per_efold", type=float, default=100)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--resume", action="store_true", help="keep the runs already in out/<stage>_runs.json and run "
                    "only the missing ones; also fine on the first launch")
    ap.add_argument("--fresh", action="store_true", help="start over: overwrite an existing out/<stage>_runs.json")
    ap.add_argument("--smoke", type=int, default=0, help="smoke test: run only this many tasks, spread over the grid "
                    "(use with a small --n and MULTIFEATURE_OUT pointing at a scratch folder)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.stage == "check":
        raise SystemExit(0 if check(args) else 1)
    if args.stage == "s1b_m":
        return mtest(args)
    if args.stage == "test_metric":   # checks (v) and (xi) alone: a second, no simulation
        t_ok, t_lines = test_settled()
        l_ok, l_lines = test_lookalikes()
        t_ok = t_ok and l_ok
        print("\n".join(t_lines + l_lines + ["PASSED" if t_ok else "FAILED"]))
        raise SystemExit(0 if t_ok else 1)
    tasks = dict(s1=lambda: tasks_s1(args.n, args.steps_per_efold), r2a=lambda: tasks_r2a(args.n, args.steps_per_efold),
                 r2c=lambda: tasks_r2c(args.n, args.steps_per_efold), r2d=lambda: tasks_r2d(args.n, args.steps_per_efold),
                 s1c=lambda: tasks_s1c(args.n, args.steps_per_efold),
                 s1b=lambda: tasks_s1b(args.n, args.steps_per_efold, args.ball_M, (2, 1) if args.ball_rule1 else (2,)))[args.stage]()
    if args.smoke:
        tasks.sort(key=lambda t: -cost(t))
        tasks = tasks[::max(1, len(tasks) // args.smoke)][:args.smoke]
    if args.resume and args.fresh:
        raise SystemExit("--resume and --fresh contradict each other")
    run_grid(args.stage, tasks, args)


if __name__ == "__main__":
    main()
