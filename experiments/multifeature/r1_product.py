"""Experiment A, regime R1: does the onset window of timed score smoothing survive k independent features?

Data: k features, one per coordinate. Feature j takes the values {-A-a, -A+a, A-a, A+a} (a = 1 is the fine
half-gap, A the coarse half-separation), each a Gaussian of width rho = 0.01. All 4^k combinations are present with
equal weights, so the mixture is a product distribution and its exact score factorises over coordinates.

Sampler (noise-then-denoise, as rerun/check_proposal.py on davin-rerun): pick a source training point (coarse sign C
and fine sign J per coordinate), set x = C*A + J*a + r0*z, then integrate the smoothed probability-flow ODE
dx/dsigma = -sigma * S_{sigma^2}(x) from sigma = r0 down to rho (Heun on a log-sigma grid). Starting from the onset
marginal stands in for the exact-score prefix above r0. sigma is the total standard deviation, so the reference
mixture at time sigma has component variance v = sigma^2 (it is rho^2 at the end).

R1 = the smoother is applied per coordinate (it knows the features):
  box      Kitty's box-averaged score, S_v(x) = [log p_v(x+h) - log p_v(x-h)] / (2h), h(v) = a - sqrt(v)/24
  spl_k*   Chen's smoothed piecewise-linear score per gap (experiments/pl_gmm_particles.py::spl), tau = v.
           It smooths the coarse gap between the two groups too.
  splw_k*  the same, but only the two fine gaps inside each group are smoothed; the coarse gap keeps the exact score

Because coordinates are independent, one run with KMAX = 64 columns gives every k <= 64 from its first k columns.

Per coordinate j, with z = x_j - C_j*A:
  wrong       sign(x_j) != C_j
  coarse kept sign right and |z| <= a + 0.1a  (hull exits are the right sign but outside the source hull)
  interpolated |z| <= 0.5a   (central half of the fine gap, as in toy E2; this sets the window)
  levels       |z| <= L*a for L in LEVELS: the same count at other thresholds. 0.95 is check_proposal's bridge B_C
               and the proposal theorem's definition (>= 0.05a from both training values; the first R1 run's metric)
  memorised   within 3 rho of a training value
Per sample: all coarse kept over the first k features, and n_k = number of those features interpolated (f = n_k/k).

Onset grid: 22 log-spaced onsets in [0.02, 12] shared by every A, plus a fine grid (step ratio about 1.07) around
the predicted coarse-loss edges r0_max(k) for k in KS at each A, so the measured edges are not limited by
interpolation between coarse grid points.

Predictions checked (see README.md):
  per-feature wrong-group rate = e(r0) = Phi(-(A-a)/r0)/2 + Phi(-(A+a)/r0)/2
  total coarse loss L_k = 1 - (1 - l1)^k, l1 = per-feature loss
  n_k ~ Binomial(k, p1(r0)), p1 = per-feature interpolation rate
  window: onsets with L_k <= eps (an upper edge, since L_k grows with r0) and P(n_k >= 1) >= 1/2 (a band)

Run:
  python3 experiments/multifeature/r1_product.py --stage sim       # numpy + scipy, ~20 min on 10 cores
  uv run --no-project --with numpy --with scipy --with matplotlib \
      python experiments/multifeature/r1_product.py --stage report  # tables + figures
"""
import argparse
import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import binom

a, RHO, DELTA, EPS = 1.0, 0.01, 0.1, 0.05
INTERP = 0.5                    # interpolated: |z| <= INTERP*a (the main window and the binomial checks)
LEVELS = (0.25, 0.5, 0.75, 0.95)  # a simulation records all of these; the report uses those present in the run file
# (0.5: toy E2 and theory_timing; 0.95: the proposal theorem and Davin's 1D checks)
FINE_RATIO = 1.07
KMAX = 64
KS = [1, 2, 4, 8, 16, 32, 64]
AS = [3.0, 5.0, 10.0]
R0S = [float(r) for r in np.geomspace(0.2, 12.0, 16)]
R0S += [float(r) for r in np.geomspace(0.02, 0.2, 7)[:-1]]  # added later to find the lower edge; appended so
# the seeds of the first 16 onsets (seed = 1000*iA + index) are unchanged. Analysis sorts by r0.


def fine_r0s(A):
    """Fine onsets covering the predicted coarse-loss edges for k = 1..64 at this A, with 8% margin each side."""
    lo, hi = 0.92 * r_upper_theory(max(KS), A), 1.08 * r_upper_theory(min(KS), A)
    return [float(r) for r in np.geomspace(lo, hi, int(math.ceil(math.log(hi / lo) / math.log(FINE_RATIO))) + 1)]


def grid(A):
    """(r0, seed) pairs for this A. Base onsets keep their original seeds (1000*iA + index); fine onsets use
    1000*iA + 100 + index."""
    iA = AS.index(A)
    return [(r, 1000 * iA + i) for i, r in enumerate(R0S)] + [(r, 1000 * iA + 100 + i) for i, r in enumerate(fine_r0s(A))]


SMOOTHERS = ["box", "spl_k0.5", "spl_k1.2", "splw_k0.5", "splw_k1.2"]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


# ------------------------------------------------------------------ scores (elementwise over any array shape)
def means(A):
    return np.array([-A - a, -A + a, A - a, A + a])


def logp(x, v, mu):
    q = -((x[..., None] - mu) ** 2) / (2 * v)
    m = q.max(-1)
    return m + np.log(np.exp(q - m[..., None]).sum(-1))


def score_exact(x, v, mu):
    d = x[..., None] - mu
    q = -(d**2) / (2 * v)
    q -= q.max(-1, keepdims=True)
    w = np.exp(q)
    w /= w.sum(-1, keepdims=True)
    return -(w * d).sum(-1) / v


def score_box(x, v, mu):
    h = a - math.sqrt(v) / 24
    return (logp(x + h, v, mu) - logp(x - h, v, mu)) / (2 * h)


def score_spl(x, v, mu, kappa, within=False):
    """Vectorised pl_gmm_particles.spl: exact single-mode score near a mode or outside the hull, linear ramp in the
    middle of each gap whose half-width h exceeds delta = kappa*sqrt(v), exact mixture score in unresolved gaps.
    within=True smooths only the two fine (within-group) gaps; the coarse gap keeps the exact mixture score
    (Davin's spl_within in rerun/theory_classaware.py)."""
    delta = kappa * math.sqrt(v)
    gaps = [(mu[j], mu[j + 1]) for j in range(len(mu) - 1)]
    if within:
        gaps = [gaps[0], gaps[2]]
    s = np.zeros_like(x)
    if within or any(delta >= (hi - lo) / 2 for lo, hi in gaps):
        # the exact mixture score survives only off the hull ends and off the ramped gap interiors, so compute it
        # there only (elementwise, so the values are the same as computing it everywhere)
        need = (x > mu[0]) & (x < mu[-1])
        for lo, hi in gaps:
            if delta < (hi - lo) / 2:
                need &= ~((x > lo) & (x < hi))
        s[need] = score_exact(x[need], v, mu)
    s = np.where(x <= mu[0], (mu[0] - x) / v, s)
    s = np.where(x >= mu[-1], (mu[-1] - x) / v, s)
    for lo, hi in gaps:
        m, h = (lo + hi) / 2, (hi - lo) / 2
        if delta >= h:
            continue
        sj = np.where(x - lo <= delta, (lo - x) / v,
                      np.where(hi - x <= delta, (hi - x) / v, (x - m) * delta / ((h - delta) * v)))
        s = np.where((x > lo) & (x < hi), sj, s)
    return s


def scorer(name):
    if name == "box":
        return score_box
    if name == "exact":
        return score_exact
    kappa = float(name.split("_k")[1])
    return lambda x, v, mu: score_spl(x, v, mu, kappa, within=name.startswith("splw"))


# ------------------------------------------------------------------ one run
def simulate(A, r0, smoother, n, seed, steps_per_efold, kmax=KMAX):
    rng = np.random.default_rng(seed)  # same seed for every smoother at (A, r0): common random numbers
    mu = means(A)
    C = rng.choice([-1.0, 1.0], (n, kmax))
    J = rng.choice([-1.0, 1.0], (n, kmax))
    x = C * A + J * a + r0 * rng.standard_normal((n, kmax))
    S = scorer(smoother)
    steps = max(100, int(math.ceil(steps_per_efold * math.log(r0 / RHO))))
    sg = np.exp(np.linspace(math.log(r0), math.log(RHO), steps + 1))
    f = lambda x, s: -s * S(x, s * s, mu)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s1)
        xe = x + (s2 - s1) * k1
        x = x + (s2 - s1) * 0.5 * (k1 + f(xe, s2))
    return x, C, mu, steps


def score_run(x, C, mu, A):
    z = x - C * A
    wrong = np.sign(x) != C
    kept = (~wrong) & (np.abs(z) <= a + DELTA)
    interp = np.abs(z) <= INTERP * a
    lev = {L: np.abs(z) <= L * a for L in LEVELS}
    mem = np.abs(x[..., None] - mu).min(-1) <= 3 * RHO
    n = x.shape[0]
    out = dict(pooled=dict(wrong=float(wrong.mean()), hull_exit=float(((~wrong) & ~kept).mean()),
                           loss=float((~kept).mean()), interp=float(interp.mean()),
                           levels={str(L): float(m.mean()) for L, m in lev.items()}, mem=float(mem.mean())),
               per_k={})
    for k in KS:
        if k > x.shape[1]:
            continue
        cnt = interp[:, :k].sum(1)
        out["per_k"][str(k)] = dict(coarse_loss=float(1 - kept[:, :k].all(1).mean()),
                                    all_mem=float(mem[:, :k].all(1).mean()),
                                    hist=(np.bincount(cnt, minlength=k + 1) / n).tolist(),
                                    atleast1_levels={str(L): float(m[:, :k].any(1).mean()) for L, m in lev.items()})
    return out


def task(args):
    A, r0, seed, smoother, n, spe, raw = args
    t0 = time.time()
    x, C, mu, steps = simulate(A, r0, smoother, n, seed=seed, steps_per_efold=spe)
    res = score_run(x, C, mu, A)
    res.update(A=A, r0=r0, smoother=smoother, n=n, steps=steps, seconds=round(time.time() - t0, 1), backend="numpy")
    if raw:
        save_raw(x, C, A, r0, smoother)
    return res


def save_raw(x, C, A, r0, smoother):
    """Oriented offset w = C*x - A per feature (positive = away from 0), float16: wrong sign is w < -A, interpolated
    |w| <= INTERP*a, memorised |w -+ a| <= 3 rho. Enough to rescore any metric without simulating again."""
    d = os.path.join(OUT, "raw")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, f"A{A:g}_r{r0:.6f}_{smoother}.npz"), w=(C * x - A).astype(np.float16))


# ------------------------------------------------------------------ batched torch backend (GPU)
def torch_sim(smoother, rows, n, steps_per_efold, device, dtype, kmax=KMAX):
    """Every (A, r0, seed) in rows as one batch of shape (R, n, kmax). Starting points come from the same numpy
    generator calls as simulate(), and each row keeps simulate()'s own log-sigma grid (shorter grids are padded with
    zero-length steps at rho), so in float64 this reproduces the numpy backend up to rounding."""
    import torch
    R = len(rows)
    x0, Cs = np.empty((R, n, kmax)), np.empty((R, n, kmax))
    grids = []
    for i, (A, r0, seed) in enumerate(rows):
        rng = np.random.default_rng(seed)
        C = rng.choice([-1.0, 1.0], (n, kmax))
        J = rng.choice([-1.0, 1.0], (n, kmax))
        x0[i], Cs[i] = C * A + J * a + r0 * rng.standard_normal((n, kmax)), C
        steps = max(100, int(math.ceil(steps_per_efold * math.log(r0 / RHO))))
        grids.append(np.exp(np.linspace(math.log(r0), math.log(RHO), steps + 1)))
    S = max(len(g) for g in grids) - 1
    sg = np.stack([np.concatenate([g, np.full(S + 1 - len(g), RHO)]) for g in grids])
    T = lambda v: torch.as_tensor(v, dtype=dtype, device=device)
    x, sg = T(x0), T(sg).view(R, S + 1, 1, 1)
    As = T([A for A, _, _ in rows]).view(R, 1, 1)
    mu = torch.stack([-As - a, -As + a, As - a, As + a], -1)  # (R, 1, 1, 4)

    def exact(x, v):
        d = x[..., None] - mu
        return -(torch.softmax(-(d * d) / (2 * v[..., None]), -1) * d).sum(-1) / v

    def box(x, v):
        h = a - v.sqrt() / 24
        lp = lambda y: torch.logsumexp(-((y[..., None] - mu) ** 2) / (2 * v[..., None]), -1)
        return (lp(x + h) - lp(x - h)) / (2 * h)

    def spl(x, v, kappa, within):
        # Same as score_spl, per row. The exact mixture score is the base everywhere; score_spl uses 0 instead when
        # every gap is resolved, but then every point except the modes themselves is overwritten below.
        delta = kappa * v.sqrt()
        m0, m3 = mu[..., 0], mu[..., -1]
        s = exact(x, v)
        s = torch.where(x <= m0, (m0 - x) / v, s)
        s = torch.where(x >= m3, (m3 - x) / v, s)
        for j in ([0, 2] if within else [0, 1, 2]):
            lo, hi = mu[..., j], mu[..., j + 1]
            m, h = (lo + hi) / 2, (hi - lo) / 2
            sj = torch.where(x - lo <= delta, (lo - x) / v,
                             torch.where(hi - x <= delta, (hi - x) / v, (x - m) * delta / ((h - delta) * v)))
            s = torch.where((delta < h) & (x > lo) & (x < hi), sj, s)
        return s

    if smoother == "box":
        Sf = box
    else:
        kappa, within = float(smoother.split("_k")[1]), smoother.startswith("splw")
        Sf = lambda x, v: spl(x, v, kappa, within)
    f = lambda x, s: -s * Sf(x, s * s)
    with torch.no_grad():
        for i in range(S):
            s1, s2 = sg[:, i], sg[:, i + 1]
            k1 = f(x, s1)
            x = x + (s2 - s1) * 0.5 * (k1 + f(x + (s2 - s1) * k1, s2))
    return x.cpu().double().numpy(), Cs, [len(g) - 1 for g in grids]


def run_torch(tasks, n, steps_per_efold, chunk, raw):
    import torch
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float64
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float32  # MPS has no float64
        print("warning: MPS runs in float32", flush=True)
    else:
        device, dtype = "cpu", torch.float64
    print(f"torch backend on {device}, {dtype}", flush=True)
    runs = []
    for sm in SMOOTHERS:
        # longest first, so each batch holds onsets with similar step counts (less padding with zero-length steps)
        rows = sorted([(A, r0, seed) for A, r0, seed, s, *_ in tasks if s == sm], key=lambda t: -t[1])
        for c in range(0, len(rows), chunk):
            t0 = time.time()
            part = rows[c:c + chunk]
            xs, Cs, steps = torch_sim(sm, part, n, steps_per_efold, device, dtype)
            dt = (time.time() - t0) / len(part)
            for (A, r0, _), x, C, st in zip(part, xs, Cs, steps):
                res = score_run(x, C, means(A), A)
                res.update(A=A, r0=r0, smoother=sm, n=n, steps=st, seconds=round(dt, 2), backend=f"torch-{device}")
                runs.append(res)
                if raw:
                    save_raw(x, C, A, r0, sm)
            print(f"{sm}: rows {c + 1}-{c + len(part)} of {len(rows)} in {time.time() - t0:.0f}s", flush=True)
    return runs


# ------------------------------------------------------------------ predictions and window edges
def e_theory(r, A):
    return 0.5 * ndtr(-(A - a) / r) + 0.5 * ndtr(-(A + a) / r)


def r_upper_theory(k, A, eps=EPS):
    return brentq(lambda r: 1 - (1 - e_theory(r, A)) ** k - eps, 1e-3, 1e4)


def crossing(rs, vals, thr):
    """First r (scanning upward) where vals crosses thr from below; log-r linear interpolation.
    Returns (r, flag): flag 'below' if already above thr at the first grid point, 'above' if never crosses."""
    vals = np.asarray(vals)
    if vals[0] >= thr:
        return rs[0], "below"
    for i in range(1, len(rs)):
        if vals[i] >= thr:
            t = (thr - vals[i - 1]) / (vals[i] - vals[i - 1])
            return float(math.exp(math.log(rs[i - 1]) + t * (math.log(rs[i]) - math.log(rs[i - 1])))), "ok"
    return rs[-1], "above"


def band(rs, vals, thr):
    """Range of r where vals >= thr, assuming one interval; ends log-interpolated. (None, None) if empty."""
    ok = np.asarray(vals) >= thr
    if not ok.any():
        return None, None
    i0, i1 = int(np.argmax(ok)), len(ok) - 1 - int(np.argmax(ok[::-1]))
    lr = np.log(rs)

    def interp(i, j):  # point between grid i (fails) and j (passes) where vals = thr
        t = (thr - vals[i]) / (vals[j] - vals[i])
        return float(math.exp(lr[i] + t * (lr[j] - lr[i])))
    lo = rs[0] if i0 == 0 else interp(i0 - 1, i0)
    hi = rs[-1] if i1 == len(ok) - 1 else interp(i1 + 1, i1)
    return lo, hi


def levels_of(runs):
    """Thresholds recorded in every run (older run files hold only 0.5 and 0.95)."""
    return sorted(set.intersection(*(set(map(float, r["pooled"]["levels"])) for r in runs)))


def analyse(runs):
    """Window edges and prediction checks for every (A, smoother, k)."""
    levs = levels_of(runs)
    summ = {}
    for A in AS:
        for sm in SMOOTHERS:
            rr = sorted([r for r in runs if r["A"] == A and r["smoother"] == sm], key=lambda r: r["r0"])
            if not rr:
                continue
            rs = [r["r0"] for r in rr]
            key = f"A={A:g} {sm}"
            summ[key] = dict(per_r0=[], per_k={})
            for r in rr:
                p = r["pooled"]
                p1 = p["interp"]
                row = dict(r0=r["r0"], wrong=p["wrong"], e_theory=float(e_theory(r["r0"], A)),
                           hull_exit=p["hull_exit"], loss=p["loss"], interp=p1, levels=p["levels"], mem=p["mem"],
                           binom={})
                for k in KS:
                    h = np.array(r["per_k"][str(k)]["hist"])
                    pb = binom.pmf(np.arange(k + 1), k, p1)
                    mean, var = (np.arange(k + 1) * h).sum(), ((np.arange(k + 1) ** 2) * h).sum()
                    var -= mean**2
                    row["binom"][str(k)] = dict(tv=float(0.5 * np.abs(h - pb).sum()),
                                                var_ratio=float(var / (k * p1 * (1 - p1))) if 0 < p1 < 1 else None,
                                                loss_direct=r["per_k"][str(k)]["coarse_loss"],
                                                loss_indep=float(1 - (1 - p["loss"]) ** k),
                                                loss_theory=float(1 - (1 - row["e_theory"]) ** k))
                summ[key]["per_r0"].append(row)
            for k in KS:
                direct = [r["per_k"][str(k)]["coarse_loss"] for r in rr]
                indep = [1 - (1 - r["pooled"]["loss"]) ** k for r in rr]
                wrong_only = [1 - (1 - r["pooled"]["wrong"]) ** k for r in rr]
                atleast1 = [1 - r["per_k"][str(k)]["hist"][0] for r in rr]
                up_d, fd = crossing(rs, direct, EPS)
                up_i, fi = crossing(rs, indep, EPS)
                up_w, fw = crossing(rs, wrong_only, EPS)
                i_lo, i_hi = band(rs, atleast1, 0.5)          # where P(f >= 1/k) >= 1/2
                c_hi = up_d if fd != "below" else None         # coarse-loss condition holds for r0 <= c_hi
                lev = {}
                for L in levs:  # the same window with interpolation counted at other thresholds
                    l_lo, l_hi = band(rs, [r["per_k"][str(k)]["atleast1_levels"][str(L)] for r in rr], 0.5)
                    ok = l_lo is not None and c_hi is not None and l_lo < c_hi
                    lev[str(L)] = dict(interp_lo=l_lo, interp_hi=l_hi, window_lo=l_lo if ok else None,
                                       window_hi=min(l_hi, c_hi) if ok else None)
                if i_lo is None or c_hi is None or i_lo >= c_hi:
                    w_lo = w_hi = None
                else:
                    w_lo, w_hi = i_lo, min(i_hi, c_hi)
                good = [r["r0"] for r, d, p in zip(rr, direct, atleast1) if d <= EPS and p >= 0.5]
                summ[key]["per_k"][str(k)] = dict(
                    upper_direct=up_d, upper_direct_flag=fd, upper_indep=up_i, upper_indep_flag=fi,
                    upper_wrong_only=up_w, upper_wrong_only_flag=fw, upper_theory=r_upper_theory(k, A),
                    interp_lo=i_lo, interp_hi=i_hi, window_lo=w_lo, window_hi=w_hi, good_grid=good,
                    levels=lev)
    return summ


# ------------------------------------------------------------------ figures
def figures(runs, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"box": "#0b1f4b", "spl_k0.5": "#e0115f", "spl_k1.2": "#f28c28", "splw_k0.5": "#2e8b57", "splw_k1.2": "#7b3fbf"}

    def get(A, sm, r0):
        return next(r for r in runs if r["A"] == A and r["smoother"] == sm and r["r0"] == r0)

    # 1. survival curves of f at A = 5
    A, iris = 5.0, [R0S[int(np.argmin(np.abs(np.array(R0S) - t)))] for t in (0.35, 1.0, 2.5)]
    fig, ax = plt.subplots(len(SMOOTHERS), 3, figsize=(12, 3 * len(SMOOTHERS)), sharey=True)
    for i, sm in enumerate(SMOOTHERS):
        for j, k in enumerate([4, 16, 64]):
            a_ = ax[i, j]
            for ir, ls in zip(iris, ["-", "--", ":"]):
                r = get(A, sm, ir)
                h = np.array(r["per_k"][str(k)]["hist"])
                surv = h[::-1].cumsum()[::-1]
                xs = np.arange(k + 1) / k
                p1 = r["pooled"]["interp"]
                a_.step(xs, surv, where="post", ls=ls, color=cols[sm], lw=2, label=f"r0 = {r['r0']:.2f}  (p1 = {p1:.2f})")
                a_.plot(xs, binom.sf(np.arange(k + 1) - 1, k, p1), "o", ms=3, color="k", alpha=.5)
            a_.set_title(f"{sm}, k = {k}")
            a_.set_xlabel("x (fraction of features interpolated)")
            if j == 0:
                a_.set_ylabel("P(f >= x)")
            a_.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"R1, A = {A:g}: survival curve of f (lines: simulation; dots: Binomial(k, p1) prediction)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_survival.png"), dpi=130)
    plt.close(fig)

    # 2. heatmap r0 x f for k = 16, coarse loss on top
    k = 16
    fig, ax = plt.subplots(len(AS), len(SMOOTHERS), figsize=(4.6 * len(SMOOTHERS), 10), sharex=True)
    edges_f = (np.arange(k + 2) - 0.5) / k
    for i, A in enumerate(AS):
        order = sorted(r for r, _ in grid(A))
        lr = np.log(order)
        mids = np.exp((lr[1:] + lr[:-1]) / 2)
        edges_r = np.concatenate([[order[0] ** 2 / mids[0]], mids, [order[-1] ** 2 / mids[-1]]])
        rsort = order
        for j, sm in enumerate(SMOOTHERS):
            a_ = ax[i, j]
            M = np.array([get(A, sm, ir)["per_k"][str(k)]["hist"] for ir in order]).T
            pc = a_.pcolormesh(edges_r, edges_f, M, cmap="Blues", vmin=0, vmax=0.5)
            a_.set_xscale("log")
            a2 = a_.twinx()
            L = [get(A, sm, ir)["per_k"][str(k)]["coarse_loss"] for ir in order]
            a2.plot(rsort, L, color="#e0115f", lw=2)
            a2.axhline(EPS, color="#e0115f", ls=":", lw=1)
            a2.set_ylim(0, 1)
            if j == len(SMOOTHERS) - 1:
                a2.set_ylabel("total coarse loss (magenta)")
            else:
                a2.set_yticklabels([])
            ed = summ[f"A={A:g} {sm}"]["per_k"][str(k)]
            a_.axvline(ed["upper_theory"], color="k", ls="--", lw=1)
            a_.set_title(f"A = {A:g}, {sm}")
            if j == 0:
                a_.set_ylabel(f"f (fraction of 16 features with |z| <= {INTERP:g}a)")
            if i == len(AS) - 1:
                a_.set_xlabel("onset r0 (units of a)")
    fig.suptitle("R1, k = 16: share of samples by f and onset (blue, capped at 0.5); total coarse loss (magenta), "
                 "eps = 0.05 (dotted); predicted coarse-loss edge (dashed)")
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    fig.colorbar(pc, cax=fig.add_axes((0.955, 0.25, 0.012, 0.5)), label="share of samples")
    fig.savefig(os.path.join(OUT, "fig2_heatmap_k16.png"), dpi=130)
    plt.close(fig)

    # 3. window vs k: rows = smoothers that respect the groups, cols = A
    rows = ["box", "splw_k0.5", "splw_k1.2"]
    fig, ax = plt.subplots(len(rows), len(AS), figsize=(14, 10), sharex=True, sharey=True)
    kk = np.geomspace(1, 1024, 60)
    nan = lambda v: np.nan if v is None else v
    for i, sm in enumerate(rows):
        for j, A in enumerate(AS):
            a_ = ax[i, j]
            pk = summ[f"A={A:g} {sm}"]["per_k"]
            a_.plot(kk, [r_upper_theory(k, A) for k in kk], "k--", lw=1.2, label="coarse-loss edge, predicted")
            up = [pk[str(k)]["upper_direct"] if pk[str(k)]["upper_direct_flag"] == "ok" else np.nan for k in KS]
            a_.plot(KS, up, "o-", color=cols[sm], lw=2, label="coarse-loss edge, measured")
            ilo = [nan(pk[str(k)]["interp_lo"]) for k in KS]
            ihi = [nan(pk[str(k)]["interp_hi"]) if pk[str(k)]["interp_hi"] != max(R0S) else np.nan for k in KS]
            a_.plot(KS, ilo, "v:", color="0.35", lw=1.2, label="interpolation band, lower end")
            a_.plot(KS, ihi, "^:", color="0.35", lw=1.2, label="interpolation band, upper end")
            others = [L for L in sorted(map(float, pk["1"]["levels"]), reverse=True) if L != INTERP]
            for L, mk in zip(others, ["x", "D", "s"]):
                a_.plot(KS, [nan(pk[str(k)]["levels"][str(L)]["window_lo"]) for k in KS], mk, color="0.45", ms=4,
                        mfc="none", label=f"window lower end if interpolated = |z| <= {L:g}a")
            a_.fill_between(KS, [nan(pk[str(k)]["window_lo"]) for k in KS], [nan(pk[str(k)]["window_hi"]) for k in KS],
                            color=cols[sm], alpha=.2, label="window")
            a_.set_xscale("log", base=2)
            a_.set_yscale("log")
            a_.set_ylim(min(R0S) * 0.9, max(R0S) * 1.1)
            a_.set_title(f"{sm}, A = {A:g}", fontsize=11)
            if i == len(rows) - 1:
                a_.set_xlabel("number of features k")
            if j == 0:
                a_.set_ylabel("onset r0 (units of a)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"R1: onset window (shaded) vs number of features. Window = total coarse loss <= {EPS} and "
                 f"P(f >= 1/k) >= 1/2, interpolated = |z| <= {INTERP:g}a.\nspl_k0.5 and spl_k1.2 (coarse gap smoothed too) are not shown: their window is "
                 f"empty at every k because of hull exits.", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(OUT, "fig3_window_vs_k.png"), dpi=130)
    plt.close(fig)


def report(summ):
    lines = []
    for key, s in summ.items():
        levs = sorted(map(float, s["per_k"]["1"]["levels"]))
        lines.append(f"\n== {key}")
        lines.append("   r0    wrong  e(r0)  hull   p1 at |z|<=" + "/".join(f"{L:g}a" for L in levs) +
                     "   mem   | k=64: loss direct/indep/theory   TV    var-ratio")
        for row in s["per_r0"]:
            b = row["binom"]["64"]
            vr = f"{b['var_ratio']:.2f}" if b["var_ratio"] is not None else "  - "
            p1s = "/".join(f"{row['levels'][str(L)]:.3f}" for L in levs)
            lines.append(f"  {row['r0']:5.2f}  {row['wrong']:.4f} {row['e_theory']:.4f} {row['hull_exit']:.4f} "
                         f"{p1s}  {row['mem']:.3f} | {b['loss_direct']:.3f}/{b['loss_indep']:.3f}/"
                         f"{b['loss_theory']:.3f}   {b['tv']:.3f}  {vr}")
        lines.append("   k   coarse-loss edge: direct / indep / wrong-only / theory   interp band     window")
        rng_ = lambda lo, hi: "  empty     " if lo is None else f"[{lo:5.2f},{hi:5.2f}]"
        for k in KS:
            e = s["per_k"][str(k)]
            fmt = lambda v, f: (f"{v:6.2f}" if f == "ok" else (f"<{v:5.2f}" if f == "below" else f">{v:5.2f}"))
            lines.append(f"  {k:3d}   {fmt(e['upper_direct'], e['upper_direct_flag'])} / "
                         f"{fmt(e['upper_indep'], e['upper_indep_flag'])} / "
                         f"{fmt(e['upper_wrong_only'], e['upper_wrong_only_flag'])} / {e['upper_theory']:6.2f}   "
                         f"{rng_(e['interp_lo'], e['interp_hi'])}  {rng_(e['window_lo'], e['window_hi'])}")
        lines.append("   k   window with interpolated = |z| <= " + "  /  ".join(f"{L:g}a" for L in levs))
        for k in KS:
            lv = s["per_k"][str(k)]["levels"]
            lines.append(f"  {k:3d}   " + " ".join(rng_(lv[str(L)]["window_lo"], lv[str(L)]["window_hi"]) for L in levs))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["sim", "report", "all", "check"], default="all")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--steps_per_efold", type=float, default=200)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--resume", action="store_true", help="keep runs already in out/r1_runs.json, run only missing ones")
    ap.add_argument("--backend", choices=["numpy", "torch"], default="numpy",
                    help="torch: all onsets of a smoother in one batch, on CUDA (float64) or MPS (float32) if present")
    ap.add_argument("--chunk", type=int, default=1000, help="torch backend: rows per batch (lower it if memory runs out)")
    ap.add_argument("--save_raw", action="store_true", help="save per-feature final offsets to out/raw/ (float16, "
                                                            "about 0.5 MB per run before compression)")
    ap.add_argument("--runs_file", default="r1_runs.json", help="file in out/ for raw per-run results")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, args.runs_file)

    if args.stage == "check":
        # step-count check against rerun/out/check_proposal.json (box flow, n = 200k, 4000 steps there)
        ref = {(10.0, 1.0): (0.5108, 0.0), (3.0, 2.0): (0.4937, 0.0910), (5.0, 5.0): (0.4522, 0.1625)}
        for (A, r0), (pb, pw) in ref.items():
            for spe in (100, 200, 400):
                x, C, mu, steps = simulate(A, r0, "box", 4000, seed=7, steps_per_efold=spe, kmax=16)
                z = x - C * A
                print(f"A={A:g} r0={r0:g} steps/e-fold {spe} ({steps} steps): bridge {np.mean(np.abs(z) <= .95):.4f} "
                      f"(ref {pb})  wrong {np.mean(np.sign(x) != C):.4f} (ref {pw}, e(r0) {e_theory(r0, A):.4f})",
                      flush=True)
        return

    if args.stage in ("sim", "all"):
        tasks = [(A, r0, seed, sm, args.n, args.steps_per_efold, args.save_raw)
                 for A in AS for r0, seed in grid(A) for sm in SMOOTHERS]
        runs = []
        if args.resume and os.path.exists(path):
            prev = json.load(open(path))
            if (prev["config"].get("interp"), prev["config"].get("n"), prev["config"].get("levels")) != (INTERP, args.n, list(LEVELS)):
                raise SystemExit(f"{path} was made with other settings (interp, n, levels); use another --runs_file")
            runs = prev["runs"]
            have = {(r["A"], r["r0"], r["smoother"]) for r in runs}
            tasks = [t for t in tasks if (t[0], t[1], t[3]) not in have]
            print(f"resuming: {len(runs)} runs on file, {len(tasks)} to do", flush=True)
        tasks.sort(key=lambda t: -t[1])  # longest first
        config = dict(a=a, rho=RHO, delta=DELTA, eps=EPS, interp=INTERP, levels=LEVELS, kmax=KMAX, ks=KS, As=AS,
                      r0s=R0S, r0s_fine={str(A): fine_r0s(A) for A in AS}, smoothers=SMOOTHERS, n=args.n,
                      steps_per_efold=args.steps_per_efold, backend=args.backend)
        save = lambda: json.dump(dict(config=config, runs=runs), open(path, "w"))
        t0 = time.time()
        if args.backend == "torch":
            runs += run_torch(tasks, args.n, args.steps_per_efold, args.chunk, args.save_raw)
            print(f"torch backend: {time.time() - t0:.0f}s total", flush=True)
        else:
            with Pool(args.procs) as pool:
                for i, r in enumerate(pool.imap_unordered(task, tasks)):
                    runs.append(r)
                    print(f"[{i + 1}/{len(tasks)}] A={r['A']:g} r0={r['r0']:.2f} {r['smoother']}: wrong "
                          f"{r['pooled']['wrong']:.4f} interp {r['pooled']['interp']:.3f} loss64 "
                          f"{r['per_k']['64']['coarse_loss']:.3f} ({r['seconds']}s, {time.time() - t0:.0f}s total)",
                          flush=True)
                    if (i + 1) % 25 == 0:
                        save()  # checkpoint, so --resume can pick up after an interruption
        save()
        print("wrote", path)

    if args.stage in ("report", "all"):
        runs = json.load(open(path))["runs"]
        summ = analyse(runs)
        json.dump(summ, open(os.path.join(OUT, "r1_summary.json"), "w"), indent=1)
        txt = report(summ)
        open(os.path.join(OUT, "r1_report.txt"), "w").write(txt)
        print(txt)
        try:
            figures(runs, summ)
            print("figures written to", OUT)
        except ImportError:
            print("matplotlib not available: figures skipped (use uv run --with matplotlib)")


if __name__ == "__main__":
    main()
