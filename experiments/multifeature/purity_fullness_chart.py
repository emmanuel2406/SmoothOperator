"""Experiment A, the purity-by-fullness chart (OVERVIEW_experiment_A.md, "To test, once the above lines up").

Question. Put the onset before a whole cluster, so that timing leaves every member open. Which members end up
blended, as a function of the cluster's purity and of how full the list is for it?

Data. One example is k + 1 = 13 numbers, each one of two values +-size:
  feature 0         the parent, one level above the cluster, size P = 10 S. It is meant to be kept.
  features 1..12    the cluster, member i of size S q^-(i-1), S = 10.
Purity: q in 1.0, 1.02, 1.05, 1.1, 1.2, 1.41, 2.0 (q = 1 is the ideal cluster; q = 2 is the control, a tree).
Fullness: under each parent value, a share f of the 2^12 cluster patterns, drawn at random without repeats, with
f in 1/64, 1/16, 1/4, 1/2, 1. So N = 2 f 4096, and no two examples are equal. 3 list seeds per cell.

Sampler. As ladder_sampler_check.py: draw 400 start examples (with repeats only when N < 400), 2 noise draws each,
x0 = y + r0 z with r0 = S = 10 in every cell, and integrate simulator.integrate's Heun loop (100 steps per
e-fold) down to rho = 1e-4, not simulator's 0.01: the smallest members at q = 2 (size 0.005) are below 0.01, and
a smoke run showed even the exact sampler leaving them in between there. The sample is read at its end point x.
Smoothers:
  exact       the exact score over the list: the no-smoothing reference
  pair_k0.5   nearest-pair blending (simulator.PairList), kappa = 0.5
  pair_k0.25  the same, kappa = 0.25
  pair_k0.5_cut12  nearest-pair blending, kappa = 0.5, with a limit on its range (PairCut, this script's own):
              where the pair's half-distance is above 1.2 S = 12 it uses the exact score. A partner that differs
              in one member is within range; at q = 1 one that differs in two (half-distance 14.1) is not.
              Added after the first full run was started, to test: a range limit turns the far blends of a
              sparse list into copies and leaves the full list alone.
  ball_w10    the ball average (simulator.Ball) with its radius fixed at w = S. Ball ties its radius to the fine
              size a, so it is subclassed here (BallFixed) with w fixed; M = 13 directions, one orthonormal frame
              per sample per call (Ball's own rule when k divides M).

Read-out, per cell and smoother, with t = (1 - x_i / y_i) / 2 the fraction of the way from the start value y_i to
the other value (0 = on the start value, 1 = on the other), and the tolerance TOL = 0.05 that
ladder_sampler_check.py uses for "moved":
  between_i  share of samples with TOL < t_i < 1 - TOL (the "blended" share)
  other_i    share with |t_i - 1| <= TOL (ends sharp on the other value)
  off        share of member values outside [-TOL, 1 + TOL] (should be about zero)
  copy       share with |t_i| <= TOL on all 13 features
  parent     share with |t_0| > TOL (the parent ended anywhere but sharp on its start value)
  nearest pair only: the number of members the pair differs in, at the first step where it smoothed
  (delta = kappa sigma / h < 1) and at the end; the median sigma of that first step, and the share that never
  smoothed.
  count      pi_i = share of list examples whose nearest neighbour differs in member i (ladder_count's count).

Predictions, written before the run. From the overview's "To test" section (reasoning, not results):
  P1  Nearest-pair blending. A sample moves towards one partner, so it blends only what that partner differs in.
      On the ideal cluster (q = 1) the curve is flat. On a sparse list the partner differs in several members
      (about 3.5 of 24 in the count of step 5); on a fuller list in fewer, so the curve falls as the list fills,
      not rises. With sizes that spread, the curve becomes a step at the list line. A sparse list does not blend
      less: it moves several members at once, picked by the list.
  P2  The ball average. With its radius tied to the fine size it would copy; here the radius is chosen for the
      cluster (w = S), and what it then does is open.
  P3  The control, q = 2: no cluster. A sparse list costs only the smallest levels, the ones the onset blends
      anyway: a step at the list line that moves with the list size, and no level before it touched.
  P4  The level above: the parent (size 10 S, onset S) is untouched by every smoother.
Added by this script's author, also before the run:
  P5  At f = 1 every one-member change is in the list, so the final nearest pair differs in exactly one member,
      and the pair never differs in the parent.
  P6  With no smoothing (exact) every sample ends sharp on a list example: between_i = 0 and off = 0.

  .venv/bin/python experiments/multifeature/purity_fullness_chart.py --smoke     # reduced grid, a few minutes
  caffeinate -i .venv/bin/python experiments/multifeature/purity_fullness_chart.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulator as sim          # first: it pins BLAS to one thread per process before numpy loads

import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

import ladder_count as lc

OUT = sim.OUT
K, S, P = 12, 10.0, 100.0
QS = (1.0, 1.02, 1.05, 1.1, 1.2, 1.41, 2.0)
FS = (1 / 64, 1 / 16, 1 / 4, 1 / 2, 1.0)
SEEDS, N_START, DRAWS = 3, 400, 2
R0, RHO, SPE, TOL = S, 1e-4, 100, 0.05
BALL_W, BALL_M = S, K + 1
SMOOTHERS = ("exact", "pair_k0.5", "pair_k0.25", "ball_w10", "pair_k0.5_cut12")
TAG = 23


def sizes(q):
    return np.concatenate([[P], S * q ** -np.arange(K)])


def make_list(q, f, seed):
    """(N, K+1) examples, column 0 the parent; the 2 f 4096 rows in random order (so ties break at random)."""
    rng = np.random.default_rng([TAG, 1, seed, int(round(1 / f))])
    n = int(round(f * 2 ** K))
    rows = []
    for p in (1.0, -1.0):
        codes = rng.choice(2 ** K, n, replace=False).astype(np.int64)
        sign = 2.0 * lc.bits(codes, K) - 1
        rows.append(np.concatenate([np.full((n, 1), p), sign], 1))
    sign = np.concatenate(rows)[rng.permutation(2 * n)]
    return sign * sizes(q)


def nearest_count(Y):
    """pi_i over all K+1 features: share of examples whose nearest other example differs at feature i."""
    j = np.empty(len(Y), np.int64)
    y2 = (Y ** 2).sum(1)
    for i in range(0, len(Y), 1024):
        d2 = y2[i:i + 1024, None] - 2 * Y[i:i + 1024] @ Y.T + y2[None]
        d2[np.arange(len(d2)), np.arange(i, i + len(d2))] = np.inf
        j[i:i + 1024] = d2.argmin(1)
    return (np.sign(Y) != np.sign(Y[j])).mean(0)


class PairRec(sim.PairList):
    """PairList that records, per sample, the first sigma at which it smoothed (delta < 1) and the pair's
    differences then and at the last call."""

    def __call__(self, x, v, track=False):
        self.v = v
        return super().__call__(x, v, track)

    def track(self, y1, y2, unres, c):
        diff = y1 != y2
        if self.first is None:
            self.first = np.full(len(y1), np.nan)
            self.first_diff = np.zeros_like(diff)
        new = ~unres & np.isnan(self.first)
        self.first[new] = math.sqrt(self.v)
        self.first_diff[new] = diff[new]
        self.last_diff = diff


class PairCut(PairRec):
    """PairRec with a range limit: where the pair's half-distance exceeds cut, the exact score is used."""

    def __init__(self, Y, kappa, cut):
        super().__init__(Y, kappa)
        self.cut, self.far0 = cut, None

    def __call__(self, x, v, track=False):
        self.v = v
        y1, y2, exact_rows = self.pair(x, v)
        m, e = (y1 + y2) / 2, (y1 - y2) / 2
        h2 = (e ** 2).sum(1)
        u = ((x - m) * e).sum(1) / h2
        delta = self.kappa * math.sqrt(v) / np.sqrt(h2)
        c = np.clip(u / np.maximum(1 - delta, 1e-6), -1, 1)
        lam = (1 + c) / 2
        D = lam[:, None] * y1 + (1 - lam[:, None]) * y2
        unres = delta >= 1
        if unres.any():
            D[unres] = exact_rows(unres)
        far = ~unres & (np.sqrt(h2) > self.cut)
        idx = np.flatnonzero(far)
        for i in range(0, len(idx), self.ex.rows):
            j = idx[i:i + self.ex.rows]
            D[j] = self.ex.denoise_from(self.ex.sqdist(x[j]), v)
        if self.far0 is None:
            self.far0 = far.copy()                                # beyond the range at the onset
        if track:
            self.track(y1, y2, unres | far, c)
        return (D - x) / v


class BallFixed(sim.Ball):
    """simulator.Ball with the radius fixed at w (Ball sets it from the fine size a)."""

    def __init__(self, Y, w, M, seed):
        super().__init__(Y, 2, M, seed)
        self.w = w

    def __call__(self, x, v, track=False):
        n, k = x.shape
        w = self.w
        out = np.empty_like(x)
        for i in range(0, n, self.rows):
            xc = x[i:i + self.rows]
            U = self.directions(len(xc), k)
            Pts = np.concatenate([xc[:, None, :] + w * U, xc[:, None, :] - w * U], 1).reshape(-1, k)
            lp = self.logp(Pts, v).reshape(len(xc), 2, self.M)
            out[i:i + self.rows] = (k / w) * (U * ((lp[:, 0] - lp[:, 1]) / 2)[..., None]).mean(1)
        return out


def integrate(x, r0, S):
    """simulator.integrate's Heun loop, down to this script's RHO."""
    steps = max(100, int(math.ceil(SPE * math.log(r0 / RHO))))
    sg = np.exp(np.linspace(math.log(r0), math.log(RHO), steps + 1))
    for s1, s2 in zip(sg[:-1], sg[1:]):
        k1 = -s1 * S(x, s1 * s1, True)
        xe = x + (s2 - s1) * k1
        x = x + (s2 - s1) * 0.5 * (k1 + -s2 * S(xe, s2 * s2))
    return x, steps


def make_smoother(name, Y, seed):
    if name == "exact":
        return sim.ListExact(Y)
    if name.startswith("pair_k") and "_cut" in name:
        kappa, cut = name.split("_k")[1].split("_cut")
        return PairCut(Y, float(kappa), float(cut))
    if name.startswith("pair_k"):
        return PairRec(Y, float(name.split("_k")[1]))
    if name == "ball_w10":
        return BallFixed(Y, BALL_W, BALL_M, [TAG, 2] + list(seed))
    raise ValueError(name)


def run_task(task):
    qi, fi, seed, name, n_start = task
    q, f = QS[qi], FS[fi]
    t0 = time.time()
    Y = make_list(q, f, seed)
    N = len(Y)
    rng = np.random.default_rng([TAG, 3, qi, fi, seed])          # the same starts for every smoother of a cell
    s_pos = np.repeat(rng.choice(N, n_start, replace=N < n_start), DRAWS)
    x0 = Y[s_pos] + R0 * rng.standard_normal((len(s_pos), K + 1))
    sm = make_smoother(name, Y, (qi, fi, seed))
    x, steps = integrate(x0, R0, sm)
    if isinstance(sm, PairRec):
        sm(x, RHO * RHO, track=True)                              # the pair at the end point
    y0 = Y[s_pos]
    t = (1 - x / y0) / 2
    between = (t > TOL) & (t < 1 - TOL)
    other = np.abs(t - 1) <= TOL
    sharp = (np.abs(t) <= TOL) | other
    on_list = sharp.all(1)
    if on_list.any():                                             # sharp everywhere: is the pattern in the list?
        keys = {r.tobytes() for r in np.sign(Y).astype(np.int8)}
        pat = np.sign(y0) * np.where(other, -1, 1)
        on_list[on_list] = [r.tobytes() in keys for r in pat[on_list].astype(np.int8)]
    r = dict(q=q, f=f, seed=seed, smoother=name, N=N, n=len(s_pos), steps=steps,
             between=between[:, 1:].mean(0).tolist(), other=other[:, 1:].mean(0).tolist(),
             off=float(((t[:, 1:] < -TOL) | (t[:, 1:] > 1 + TOL)).mean()),
             copy=float((np.abs(t) <= TOL).all(1).mean()), parent=float((np.abs(t[:, 0]) > TOL).mean()),
             on_list=float(on_list.mean()), any_between=float(between.any(1).mean()),
             n_between=float(between[:, 1:].sum(1).mean()))
    if isinstance(sm, PairRec):
        acted = ~np.isnan(sm.first)
        r.update(never=float(1 - acted.mean()),
                 first_sigma=float(np.median(sm.first[acted])) if acted.any() else None,
                 ndiff_first=float(sm.first_diff[acted][:, 1:].sum(1).mean()) if acted.any() else None,
                 ndiff_end=float(sm.last_diff[:, 1:].sum(1).mean()),
                 ndiff_end_one=float((sm.last_diff[:, 1:].sum(1) == 1).mean()),
                 parent_diff_end=float(sm.last_diff[:, 0].mean()),
                 parent_diff_first=float(sm.first_diff[acted][:, 0].mean()) if acted.any() else None)
    if isinstance(sm, PairCut):
        r["far_onset"] = float(sm.far0.mean())
    if name == "exact":
        r["count"] = nearest_count(Y).tolist()
    r["secs"] = time.time() - t0
    return r


def mean_over(rs, key):
    vals = [r[key] for r in rs if r.get(key) is not None]
    return np.mean(vals, 0) if vals else None


def fmt_row(v):
    return " ".join(f"{x:5.3f}"[1:] if x < 1 else " 1.00" for x in v)


def report(res, qs, fs, args, say):
    say(f"Experiment A, purity by fullness. Cluster of k = {K} two-way members, sizes S q^-(i-1), S = {S:g}; parent "
        f"of size P = {P:g} above it. Onset r0 = {R0:g} in every cell; rho = {RHO}, {SPE} steps per e-fold.")
    say(f"{args.n_start} starts x {DRAWS} noise draws per run, {args.seeds} list seed(s) per cell, means over seeds. "
        f"Tolerance TOL = {TOL} of the way between a feature's two values (ladder_sampler_check.py's 'moved').")
    say(f"Ball: radius w = {BALL_W:g}, M = {BALL_M} directions (one orthonormal frame). Read-out at the end point x.")
    say("Columns: f = share of the 4096 cluster patterns present under each parent value; N = list size;")
    say("  copy = sample is its start example; parent = parent not sharp on its start value; onlist = sharp on every")
    say("  feature and the pattern is in the list; off = share of member values outside the two values;")
    say("  nb = mean number of members in between; pair: members the pair differs in at its first smoothing step and")
    say("  at the end, share of end pairs differing in exactly one, median sigma of the first smoothing step, share")
    say("  never smoothed. Member rows, largest member first: 'betw' = ends in between (TOL < t < 1 - TOL), 'othr' =")
    say("  ends sharp on its other value, 'count' = share of list examples whose nearest neighbour differs in it.")
    by = {}
    for r in res:
        by.setdefault((r["smoother"], r["q"], r["f"]), []).append(r)
    for name in SMOOTHERS:
        if not any(k[0] == name for k in by):
            continue
        say(f"\n== {name}")
        for q in qs:
            sz = sizes(q)[1:]
            say(f"   q = {q:g}: member sizes {sz[0]:.3g} to {sz[-1]:.3g} (span {sz[0] / sz[-1]:.3g} times)")
            for f in fs:
                rs = by.get((name, q, f))
                if not rs:
                    continue
                g = lambda k: mean_over(rs, k)
                line = (f"     f = 1/{round(1 / f):<3d} N = {rs[0]['N']:<5d} copy {g('copy'):.3f}  parent {g('parent'):.3f}  "
                        f"onlist {g('on_list'):.3f}  off {g('off'):.4f}  nb {g('n_between'):.2f}")
                if name.startswith("pair"):
                    fsig = g("first_sigma")
                    line += (f"  | pair {g('ndiff_first'):.2f} -> {g('ndiff_end'):.2f} (one: {g('ndiff_end_one'):.3f}), "
                             f"first sigma {fsig:.3g}, never {g('never'):.3f}" if fsig is not None else
                             f"  | pair never smoothed")
                    if "_cut" in name:
                        line += f", beyond range at onset {g('far_onset'):.3f}"
                say(line)
                say(f"         betw  {fmt_row(g('between'))}")
                say(f"         othr  {fmt_row(g('other'))}")
                cnt = mean_over(by.get(("exact", q, f), []), "count")
                if cnt is not None:
                    say(f"         count {fmt_row(cnt[1:])}   (parent {cnt[0]:.3f})")
    secs = sum(r["secs"] for r in res)
    say(f"\nCPU time over all runs: {secs:.0f} s; by smoother: " +
        ", ".join(f"{n} {sum(r['secs'] for r in res if r['smoother'] == n):.0f} s" for n in SMOOTHERS))


def checks(res, say):
    """The smoke-run sanity checks. Returns True when all hold."""
    ok = True

    def expect(cond, text):
        nonlocal ok
        ok &= bool(cond)
        say(f"   {'ok  ' if cond else 'FAIL'} {text}")

    ex = [r for r in res if r["smoother"] == "exact"]
    expect(all(r["on_list"] == 1.0 for r in ex),
           f"exact: every sample ends sharp on a list example (lowest share {min(r['on_list'] for r in ex):.3f})")
    expect(all(max(r["between"]) == 0 and r["off"] == 0 for r in ex), "exact: no member in between or off")
    expect(all(r["parent"] == 0 for r in res),
           f"parent untouched by every smoother (largest share {max(r['parent'] for r in res):.3f})")
    full = [r for r in res if r["smoother"].startswith("pair") and r["f"] == 1.0]
    if full:
        expect(all(r["ndiff_end_one"] == 1.0 for r in full),
               "f = 1: every final nearest pair differs in exactly one member (lowest share "
               f"{min(r['ndiff_end_one'] for r in full):.3f})")
    pr = [r for r in res if r["smoother"].startswith("pair")]
    expect(all(r["parent_diff_end"] == 0 for r in pr), "no final nearest pair differs in the parent")
    np_ = [r for r in res if r["smoother"] != "ball_w10"]
    expect(all(r["off"] < 0.01 for r in np_), f"exact and nearest pair: member values outside the two values, "
           f"largest share {max(r['off'] for r in np_):.4f} (< 0.01)")
    expect(all(r["count"][0] == 0 for r in ex),
           "count: no example's nearest neighbour differs in the parent")
    return ok


def figure(res, qs, fs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "savefig.facecolor": "white"})
    names = [n for n in SMOOTHERS if n != "exact" and any(r["smoother"] == n for r in res)]
    nq, nf = len(qs), len(fs)
    rows = len(names) * nq
    fig, axs = plt.subplots(rows, nf, figsize=(1.9 * nf + 0.6, 1.25 * rows + 1.0), squeeze=False, sharex=True)
    m = np.arange(1, K + 1)
    by = {}
    for r in res:
        by.setdefault((r["smoother"], r["q"], r["f"]), []).append(r)
    for b, name in enumerate(names):
        for i, q in enumerate(qs):
            for j, f in enumerate(fs):
                ax = axs[b * nq + i, j]
                rs = by.get((name, q, f), [])
                cnt = mean_over(by.get(("exact", q, f), []), "count")
                if cnt is not None:
                    ax.plot(m, cnt[1:], color=INK2, ls=":", lw=1, label="count: nearest neighbour differs")
                if rs:
                    for r in rs if len(rs) > 1 else []:
                        ax.plot(m, r["between"], color=BLUE, lw=0.6, alpha=0.35)
                    ax.plot(m, mean_over(rs, "between"), color=BLUE, lw=1.6, marker="o", ms=2.5,
                            label="ends in between")
                    ax.plot(m, mean_over(rs, "other"), color=ORANGE, lw=1.2, ls="--", label="ends on its other value")
                    ax.text(0.98, 0.95, f"copy {mean_over(rs, 'copy'):.2f}\nparent {mean_over(rs, 'parent'):.2f}",
                            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK2)
                ax.set_ylim(0, 1.02)
                ax.set_yticks([0, 0.5, 1])
                ax.set_xticks([1, 4, 8, 12])
                if i == 0:
                    ax.set_title(f"f = 1/{round(1 / f)}", fontsize=7, loc="left", fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f"{name}\nq = {q:g}", fontsize=6.5)
        axs[(b + 1) * nq - 1, 0].set_xlabel("member, largest first")
    H = 1.25 * rows + 1.0
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.5 / H), ncol=3, frameon=False, fontsize=7)
    fig.suptitle(f"Share of samples in which each cluster member ends blended, onset r0 = {R0:g} before the cluster\n"
                 "rows: smoother and size ratio q; columns: share f of the cluster's patterns in the list",
                 x=0.01, y=1 - 0.08 / H, ha="left", va="top", fontsize=8, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / H))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="q 1 and 2, f 1/16 and 1, one seed, 50 starts")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--resume", action="store_true", help="take finished cells from the partial file")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--smoothers", default=",".join(SMOOTHERS), help="comma-separated subset of " + ",".join(SMOOTHERS))
    args = ap.parse_args()
    if args.smoke:
        qs, fs, args.seeds, args.n_start, tag = (1.0, 2.0), (1 / 16, 1.0), 1, 50, "_smoke"
    else:
        qs, fs, args.seeds, args.n_start, tag = QS, FS, SEEDS, N_START, ""
    tasks = [(QS.index(q), FS.index(f), s, name, args.n_start) for q in qs for f in fs for s in range(args.seeds)
             for name in SMOOTHERS if name in args.smoothers.split(",")]
    cost = {"exact": 2, "pair_k0.5": 1, "pair_k0.25": 1, "ball_w10": 2 * BALL_M, "pair_k0.5_cut12": 2}
    tag += args.tag
    partial = os.path.join(OUT, f"purity_fullness_chart{tag}_partial.jsonl")
    prior = {}
    if args.resume and os.path.exists(partial):                      # cells an earlier run already finished
        for line in open(partial):
            r = json.loads(line)
            prior[(QS.index(r["q"]), FS.index(r["f"]), r["seed"], r["smoother"], r["n"] // DRAWS)] = r
    res = [prior[t] for t in tasks if t in prior]
    tasks = [t for t in tasks if t not in prior]
    tasks.sort(key=lambda t: -FS[t[1]] * cost[t[3]])                 # longest first
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    print(f"{len(res)} cells taken from {partial}, {len(tasks)} to run", flush=True)
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_task, tasks):
            res.append(r)
            with open(partial, "a") as fh:
                fh.write(json.dumps(r) + "\n")                       # kept if the run stops early
            print(f"   done {len(res)}/{len(tasks)}: q {r['q']:g} f 1/{round(1 / r['f'])} seed {r['seed']} "
                  f"{r['smoother']} in {r['secs']:.0f} s", flush=True)
    res.sort(key=lambda r: (SMOOTHERS.index(r["smoother"]), r["q"], r["f"], r["seed"]))
    lines.clear()
    report(res, qs, fs, args, say)
    say(f"Wall time {time.time() - t0:.0f} s on {args.workers} workers.")
    say("\n== checks")
    ok = checks(res, say)
    with open(os.path.join(OUT, f"purity_fullness_chart{tag}.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, f"purity_fullness_chart{tag}.json"), "w") as fh:
        json.dump(dict(K=K, S=S, P=P, r0=R0, rho=RHO, spe=SPE, tol=TOL, ball_w=BALL_W, ball_M=BALL_M,
                       n_start=args.n_start, draws=DRAWS, runs=res), fh)
    figure(res, qs, fs, os.path.join(OUT, f"figR5_purity_fullness{tag}.png"))
    if not ok:
        raise SystemExit("checks failed")


if __name__ == "__main__":
    main()
