"""How the Lemma 1 picture changes with the scale ratio A/a (theorem: A >= 30a).

Same 1D four-mode model, exact vs smoothed flow, h(v) = a - sqrt(v)/24, from onset r down to rho.  For every
(A/a, r/a) we split the endpoint of a C-labelled sample into four outcomes:

  I  interpolation   |X - CA| <= 0.95a                       (inside the bridge of its own group; the goal)
  G  ghost           |X| < (A - a)/2                         (closer to the midpoint between the groups than to
                                                             either inner mode: a cross-group blend)
  W  wrong group     C X <= -(A - a)/2                       (a sample of the other group); <= e(r)
  mode / tails       the rest (at or near its own fine modes)

G is reported as the excess over the exact flow (whose gap mass is a Gaussian tail).  Summary score

  Q = I - G - W        (interpolated fraction minus the fraction that is wrong at the coarse level)

and for each A/a the onset r* = argmax_r Q.  We also mark whether the forward feature-localisation window of the
theorem exists: fine ambiguous, TV(P^{c,j}, Q^c) = Phi(a/r) - 1/2 <= eps, and coarse decided, 1 - 2e(r) >= 1 - eps,
with eps = 0.08.  This needs 4.95a <= r <= r_coarse(A) ~ A / 1.75.

Probabilities by quadrature through the monotone flow map (as in lemma1_four_mode.py).

Run:  python experiments/lemma1_ratio_sweep.py   -> experiments/lemma1/ratio_*.{png,json}
"""

import argparse
import json
import math
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr as Phi
from scipy.special import ndtri

from lemma1_four_mode import AQUA, BLUE, GRAY, ORANGE, OUT, Mixture, e_coarse, flow, group_cdf, steps_for, style

A_LIST = [1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30]
R_LIST = [0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15]
EPS = 0.08


def window(A, a=1.0, eps=EPS):
    r_fine = a / ndtri(0.5 + eps)  # TV_fine <= eps  <=>  r >= r_fine
    f = lambda r: e_coarse(A, a, r) - eps / 2
    r_coarse = brentq(f, 1e-3, 1e4) if f(1e-3) < 0 else 0.0  # coarse decided <=> r <= r_coarse
    return r_fine, r_coarse


def case(job):
    A, r, rho, n_grid, per_unit = job
    a = 1.0
    mix = Mixture(A, a)
    grid = np.linspace(A - a - 10 * r, A + a + 10 * r, n_grid)
    grid = grid[grid != 0.0]
    T = flow(grid, mix.smoothed, r, rho, steps_for(r, rho, per_unit))
    Q = lambda x0: group_cdf(x0, A, a, r)

    # exact pushforward of each grid cell: weight = onset mass of the cell, location = image of its midpoint
    mid = 0.5 * (grid[1:] + grid[:-1])
    Tm = 0.5 * (T[1:] + T[:-1])
    w = Q(grid[1:]) - Q(grid[:-1])
    w_out = 1 - w.sum()  # mass beyond the grid (~1e-23): far outer tail

    gap = 0.5 * (A - a)  # ghost: closer to the midpoint between the groups than to either inner mode
    I = float(w[np.abs(Tm - A) <= 0.95 * a].sum())
    G = float(w[np.abs(Tm) < gap].sum())
    # wrong group: ends on the far side of the gap (all such starts had x0 < 0: the flow is odd and no path
    # crosses 0, checked below, so W <= e(r) with the difference = negative-side ghosts)
    W = float(w[Tm <= -gap].sum())
    sign_ok = bool(np.all(np.sign(T) == np.sign(grid)))

    # exact flow: quantile map; gap mass of p_{rho^2} for a C=+1 start = preimage of (-gap, gap) intersected with x0 > 0
    pre = lambda y: float(mix.quantile(mix.cdf(np.array([y]), rho**2), r**2)[0])
    G_exact = float(Q(pre(gap)) - Q(pre(-gap))) if gap > 0 else 0.0
    I_exact = float(Q(pre(A + 0.95 * a)) - Q(pre(A - 0.95 * a)))
    G_ex = max(G - G_exact, 0.0)

    # endpoint histogram (pushforward) for the figure
    edges = np.linspace(-A - 2.5 * a, A + 2.5 * a, 401)
    hist, _ = np.histogram(Tm, bins=edges, weights=w)
    return dict(A=A, r=r, I=I, G=G, G_exact=G_exact, G_excess=G_ex, W=W, I_exact=I_exact,
                Q=I - G_ex - W, monotone=bool(np.all(np.diff(T) > 0)), sign_preserved=sign_ok,
                mass_off_grid=float(w_out), tv_fine=float(Phi(a / r) - 0.5),
                hist=hist.tolist(), edges=[float(edges[0]), float(edges[-1]), len(edges) - 1])


def main(args):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(A, r, args.rho, args.n_grid, args.per_unit) for A in args.A_list for r in args.r_list]
    with Pool(args.workers) as pool:
        rows = pool.map(case, jobs, chunksize=1)

    summary = []
    for A in args.A_list:
        rs = [d for d in rows if d["A"] == A]
        best = max(rs, key=lambda d: d["Q"])
        rf, rc = window(A)
        at5 = next(d for d in rs if d["r"] == 5)
        summary.append(dict(A=A, r_star=best["r"], Q_star=best["Q"], I_star=best["I"], G_star=best["G_excess"],
                            W_star=best["W"], window_lo=rf, window_hi=rc, window_exists=bool(rc > rf),
                            r_star_in_window=bool(rf <= best["r"] <= rc),
                            at_r5=dict(I=at5["I"], G=at5["G_excess"], W=at5["W"], Q=at5["Q"])))
        s = summary[-1]
        print(f"A/a={A:5.1f}  window [{rf:.2f}, {rc:.2f}] {'exists' if s['window_exists'] else 'EMPTY '} | "
              f"r*={best['r']:<4g}  Q*={best['Q']:.3f} (I={best['I']:.3f} G={best['G_excess']:.2e} W={best['W']:.2e}) | "
              f"at r=5: Q={at5['Q']:.3f} I={at5['I']:.3f} G={at5['G_excess']:.2e} W={at5['W']:.2e}", flush=True)
    bad = [d for d in rows if not (d["monotone"] and d["sign_preserved"])]
    print(f"checks: {len(rows) - len(bad)}/{len(rows)} cases monotone and sign-preserving", flush=True)

    with open(os.path.join(OUT, "ratio_results.json"), "w") as f:
        json.dump(dict(config=vars(args), summary=summary,
                       grid=[{k: v for k, v in d.items() if k not in ("hist", "edges")} for d in rows]), f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    plots(rows, summary, args)


def plots(rows, summary, args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    As, rs = args.A_list, args.r_list
    M = lambda key: np.array([[next(d[key] for d in rows if d["A"] == A and d["r"] == r) for A in As] for r in rs])

    # (a) heatmaps over (A/a, r/a)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    panels = [("I", "I: interpolation  Pr{X in B_C}", "Oranges", None),
              ("G_excess", "G: cross-group ghosts (excess over exact)", "Purples", "log"),
              ("W", "W: wrong group  e(r)", "Blues", "log"),
              ("Q", "Q = I − G − W", "RdBu", "div")]
    for ax, (key, title, cmap, kind) in zip(axes, panels):
        Z = M(key)
        if kind == "log":
            im = ax.imshow(np.clip(Z, 1e-8, 1), origin="lower", aspect="auto", cmap=cmap, norm=LogNorm(1e-8, 1))
        elif kind == "div":
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=-0.6, vmax=0.6)
        else:
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=0.6)
        for i in range(len(rs)):
            for j in range(len(As)):
                v = Z[i, j]
                s = f"{v:.2f}" if kind != "log" else ("0" if v < 1e-8 else f"{v:.0e}".replace("e-0", "e-"))
                ax.text(j, i, s, ha="center", va="center", fontsize=5.5, color="#111")
        # forward window: fine ambiguous (r >= r_fine) and coarse decided (r <= r_coarse)
        lo = np.interp([s["window_lo"] for s in summary], rs, np.arange(len(rs)))
        hi = np.interp([s["window_hi"] for s in summary], rs, np.arange(len(rs)), right=len(rs) - 0.5)
        ok = np.array([s["window_exists"] for s in summary])
        ax.plot(np.arange(len(As))[ok], lo[ok], color="#111", lw=1.2, ls="--")
        ax.plot(np.arange(len(As))[ok], hi[ok], color="#111", lw=1.2, ls="--")
        ax.scatter([j for j, s in enumerate(summary)], [rs.index(s["r_star"]) for s in summary], marker="*",
                   s=60, facecolor="none", edgecolor="#111", lw=0.9)
        ax.set_xticks(range(len(As)))
        ax.set_xticklabels([f"{A:g}" for A in As], fontsize=8)
        ax.set_yticks(range(len(rs)))
        ax.set_yticklabels([f"{r:g}" for r in rs], fontsize=8)
        ax.set_xlabel("A / a")
        ax.set_title(title, fontsize=10, loc="left")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    axes[0].set_ylabel("onset r / a")
    fig.suptitle(f"Smoothed flow vs scale ratio (ρ = {args.rho:g}a).  Dashed: forward window (ε = {EPS}) where fine is "
                 "ambiguous and coarse decided.  ☆ = best onset r* = argmax Q", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ratio_heatmaps.png"), dpi=150)
    plt.close(fig)

    # (b) best-onset summary vs A/a
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.array([s["A"] for s in summary])
    ax = axes[0]
    ax.plot(x, [s["Q_star"] for s in summary], color="#222", lw=2, marker="o", ms=5, label="Q* = I − G − W at r*")
    ax.plot(x, [s["I_star"] for s in summary], color=ORANGE, lw=1.6, marker="o", ms=4, label="I at r*")
    ax.plot(x, [s["at_r5"]["Q"] for s in summary], color=GRAY, lw=1.4, ls="--", marker="s", ms=3,
            label="Q at the theorem's onset r = 5a")
    ok = np.array([s["window_exists"] for s in summary])
    A_min = brentq(lambda A: window(A)[1] - window(A)[0], 1.2, 1e3)
    ax.axvspan(A_min, x.max(), color=AQUA, alpha=0.08, lw=0)
    ax.axvline(A_min, color="#00896e", lw=0.8, ls=":")
    ax.text(A_min * 1.03, 0.05, f"window exists\nfor A/a > {A_min:.2f}", fontsize=8, color="#00896e")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel("A / a   (shaded: forward window exists)")
    ax.set_title("net within-group interpolation at the best onset", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    ax = axes[1]
    ax.semilogy(x, [max(s["G_star"], 1e-12) for s in summary], color="#7b4fb8", lw=1.6, marker="o", ms=4,
                label="G at r* (ghosts)")
    ax.semilogy(x, [max(s["W_star"], 1e-12) for s in summary], color=BLUE, lw=1.6, marker="o", ms=4,
                label="W at r* (wrong group)")
    ax.semilogy(x, [max(s["at_r5"]["G"], 1e-12) for s in summary], color="#7b4fb8", lw=1.2, ls="--",
                label="G at r = 5a")
    ax.semilogy(x, [max(s["at_r5"]["W"], 1e-12) for s in summary], color=BLUE, lw=1.2, ls="--", label="W at r = 5a")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_ylim(1e-12, 1)
    ax.set_xlabel("A / a")
    ax.set_title("coarse-level failures", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ratio_summary.png"), dpi=150)
    plt.close(fig)

    # (b2) the blending metric alone: cross-group ghost fraction G vs A/a
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x = np.array([s["A"] for s in summary])
    G_star = np.array([s["G_star"] for s in summary])
    G_r5 = np.array([s["at_r5"]["G"] for s in summary])
    G_r1 = np.array([next(d["G_excess"] for d in rows if d["A"] == A and d["r"] == 1) for A in x])
    ax.axvline(2, color=GRAY, lw=0.8, ls=":")
    ax.text(2.04, 0.36, "box width h → a\nspans the gap\n(A − a ≤ a)", fontsize=8, color="#555", va="top")
    ax.plot(x, G_r5, color=ORANGE, lw=1.8, marker="s", ms=4, label="onset r = 5a (theorem)")
    ax.plot(x, G_r1, color=BLUE, lw=1.8, marker="^", ms=4, label="onset r = a")
    ax.plot(x, G_star, color="#222", lw=2.2, marker="o", ms=5, label="best onset r* (max Q)")
    ax.axhline(0.01, color=GRAY, lw=0.8, ls="--")
    ax.text(x.max(), 0.013, "1%", fontsize=8, color="#555", ha="right")
    ax.set_xscale("log")
    ax.set_xticks([1.25, 1.5, 2, 3, 4, 6, 10, 15, 20, 30])
    ax.set_xticklabels(["1.25", "1.5", "2", "3", "4", "6", "10", "15", "20", "30"])
    ax.set_ylim(-0.01, 0.6)
    ax.set_xlabel("A / a   (coarse separation / fine separation)")
    ax.set_ylabel("cross-group blend fraction G")
    ax.set_title("Does the smoothed flow blend the two coarse groups?\n"
                 "G = Pr{endpoint closer to the gap midpoint than to either group}, excess over the exact flow",
                 fontsize=9.5, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ratio_blending.png"), dpi=150)
    plt.close(fig)

    # (c) endpoint densities for a few ratios at r = 5a and at r*
    show = [A for A in (2, 3, 6, 30) if A in As]
    fig, axes = plt.subplots(len(show), 1, figsize=(10, 2.0 * len(show)))
    for ax, A in zip(np.atleast_1d(axes), show):
        rstar = next(s["r_star"] for s in summary if s["A"] == A)
        for r, col, lab in ((5, ORANGE, "r = 5a"), (rstar, "#222", f"r* = {rstar:g}a")):
            d = next(d for d in rows if d["A"] == A and d["r"] == r)
            lo, hi, n = d["edges"]
            e = np.linspace(lo, hi, n + 1)
            h = np.array(d["hist"]) / np.diff(e)  # density per unit a
            ax.stairs(h, e, color=col, lw=1.2 if r == 5 else 1.0, ls="-" if r == 5 else "--", label=lab)
        for c in (-1, 1):
            ax.axvspan(c * A - 0.95, c * A + 0.95, color=AQUA, alpha=0.15, lw=0)
        ax.axvspan(-(A - 1) / 2, (A - 1) / 2, color="#7b4fb8", alpha=0.08, lw=0)
        ax.set_ylim(0, 0.6)
        ax.set_xlim(-A - 2.5, A + 2.5)
        ax.set_title(f"A/a = {A:g}: endpoint law of C=+1 samples (density per a; spikes at modes clipped); "
                     "teal = bridges, purple = ghost zone", fontsize=9, loc="left")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        style(ax)
    np.atleast_1d(axes)[-1].set_xlabel("x / a")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ratio_endpoints.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--A_list", type=float, nargs="+", default=A_LIST)
    p.add_argument("--r_list", type=float, nargs="+", default=R_LIST)
    p.add_argument("--rho", type=float, default=0.01)
    p.add_argument("--n_grid", type=int, default=6001)
    p.add_argument("--per_unit", type=int, default=320)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.A_list, args.r_list, args.n_grid, args.per_unit = [2, 3, 30], [2, 5, 8], 1501, 120
    main(args)
