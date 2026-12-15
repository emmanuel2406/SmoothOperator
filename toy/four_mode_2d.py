"""2D picture of the paper's Theorem 3.1 (misc/theory/Lemma1.pdf): the four modes in a plane.

Layout: the four means sit at mu_{c,j} = (c A, j a), so Euclidean distance encodes closeness: the two fine modes of a
group are 2a apart (vertical), the two coarse groups 2A apart (horizontal).  Data X0 = mu_{C,J} + rho G, G ~ N(0, I_2);
p_v is the mixture with isotropic component variance v.

  exact flow     dX/dv = -1/2 grad log p_v(X)
  smoothed flow  dX/dv = -1/2 S_v(X),  S_v = average of grad log p_v over the square [x-h, x+h] x [y-h, y+h],
                 h(v) = a - sqrt(v)/24  (the lemma's schedule).
  Each component of S_v is a 1D box average of a log-density difference, averaged over the perpendicular side:
      S_x(x, y) = < (log p_v(x+h, y+t) - log p_v(x-h, y+t)) / 2h >_{t in [-h, h]}      (Gauss-Legendre in t)

Projection to the theorem.  For this layout p_v(x, y) = p^coarse_v(x) p^fine_v(y) factorises, so the square average
is a box average per coordinate and the 2D flow splits into two independent 1D flows:
  * y (fine axis)   follows exactly the lemma's within-group dynamics s^+_v(A + z) = -z/v + (a/v) tanh(a z / v)
                    with z = y: the 1D theorem's z = x - C A is the projection onto the fine axis;
  * x (coarse axis) follows a two-mode flow at +-A that the smoothing (h <= a << A) cannot move across groups.
We check this numerically: the y endpoints of the 2D flows are compared with the 1D flows of
toy/four_mode_check.py started at x = C A + y0 (the 1D model includes the far group; its effect is < 1e-18a).
Only the coarse error changes slightly: Pr{wrong group} = Phi(-A/r) in 2D instead of the 1D e(r).

Run:  python toy/four_mode_2d.py           -> toy/out/2d_*.{png,gif}, 2d_results.json
"""

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.special import ndtr as Phi

from four_mode_check import AQUA, BLUE, GRAY, ORANGE, OUT, Mixture, flow, steps_for, style


class Mixture2D:
    def __init__(self, A, a=1.0, n_nodes=8):
        self.A, self.a = A, a
        self.mu = np.array([[c * A, j * a] for c in (-1, 1) for j in (-1, 1)], dtype=float)
        self.t, self.w = np.polynomial.legendre.leggauss(n_nodes)  # nodes on [-1, 1], weights sum to 2

    def logp(self, X, v):
        d2 = ((X[..., None, :] - self.mu) ** 2).sum(-1)
        e = -d2 / (2 * v)
        m = e.max(-1)
        return m + np.log(np.exp(e - m[..., None]).sum(-1)) - math.log(4) - math.log(2 * math.pi * v)

    def score(self, X, v):
        d = X[..., None, :] - self.mu
        e = -(d**2).sum(-1) / (2 * v)
        w = np.exp(e - e.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        return -(w[..., None] * d).sum(-2) / v

    def h(self, v):
        return self.a - math.sqrt(v) / 24

    def smoothed(self, X, v):
        h = self.h(v)
        x, y = X[..., 0], X[..., 1]
        Sx = np.zeros_like(x)
        Sy = np.zeros_like(y)
        for tk, wk in zip(self.t, self.w):
            off = h * tk
            Sx += 0.5 * wk * (self.logp(np.stack([x + h, y + off], -1), v) - self.logp(np.stack([x - h, y + off], -1), v))
            Sy += 0.5 * wk * (self.logp(np.stack([x + off, y + h], -1), v) - self.logp(np.stack([x + off, y - h], -1), v))
        return np.stack([Sx, Sy], -1) / (2 * h)


def run(args):
    os.makedirs(OUT, exist_ok=True)
    a, A, r, rho = 1.0, args.A, args.r, args.rho
    m2 = Mixture2D(A, a, args.n_nodes)
    rng = np.random.default_rng(0)
    N = args.n
    C = rng.choice([-1, 1], N)
    J = rng.choice([-1, 1], N)
    X0 = np.c_[C * A, J * a] + r * rng.standard_normal((N, 2))
    n_steps = steps_for(r, rho, args.per_unit)
    n_steps -= n_steps % args.n_frames

    t0 = time.time()
    Xe, Fe, sig = flow(X0, m2.score, r, rho, n_steps, args.n_frames)
    print(f"exact 2D flow done [{time.time() - t0:.0f}s]", flush=True)
    Xs, Fs, _ = flow(X0, m2.smoothed, r, rho, n_steps, args.n_frames)
    print(f"smoothed 2D flow done [{time.time() - t0:.0f}s]", flush=True)

    # 1D theorem flows on the projected starts x = C A + y0 (reflected to the C = +1 group by symmetry)
    m1 = Mixture(A, a)
    x1 = A + C * X0[:, 1]  # z0 = C * y0 has the law of J a + r g for the C = +1 group after reflection
    z1e = flow(x1, m1.score, r, rho, n_steps) - A
    z1s = flow(x1, m1.smoothed, r, rho, n_steps) - A
    print(f"1D reference flows done [{time.time() - t0:.0f}s]", flush=True)

    def stats(X):
        inside = C * X[:, 0] > 0
        y = X[:, 1]
        return dict(
            p_bridge=float(np.mean(inside & (np.abs(y) <= 0.95 * a))),
            p_outside_T=float(np.mean(~inside | (y < -a - 3 * rho) | (y > a + 3 * rho))),
            p_wrong_group=float(np.mean(~inside)),
        )

    res = dict(
        config=vars(args),
        smoothed_2d=stats(Xs),
        exact_2d=stats(Xe),
        smoothed_1d_theory_p_bridge=float(np.mean(np.abs(z1s) <= 0.95 * a)),
        exact_1d_theory_p_bridge=float(np.mean(np.abs(z1e) <= 0.95 * a)),
        projection_max_abs_diff_smoothed=float(np.max(np.abs(C * Xs[:, 1] - z1s))),
        projection_max_abs_diff_exact_q999=float(np.quantile(np.abs(C * Xe[:, 1] - z1e), 0.999)),
        projection_same_fine_mode_exact=float(np.mean(np.sign(C * Xe[:, 1]) == np.sign(z1e))),
        coarse_x_spread_end_smoothed=float(np.std(C * Xs[:, 0] - A)),
        wrong_group_2d_theory=float(Phi(-A / r)),
        wrong_group_start=float(np.mean(C * X0[:, 0] < 0)),
    )
    with open(os.path.join(OUT, "2d_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    plots(m2, A, a, r, rho, C, J, Fe, Fs, sig, Xe, Xs, z1e, z1s, args)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


def plots(m2, A, a, r, rho, C, J, Fe, Fs, sig, Xe, Xs, z1e, z1s, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    rng = np.random.default_rng(1)
    show = np.concatenate([rng.choice(np.where(C == c)[0], args.n_show // 2, replace=False) for c in (-1, 1)])
    col = np.where(J[show] > 0, ORANGE, BLUE)
    right = C[show] > 0
    rgt_all = C > 0
    W, H = A + 4 * r, 3 * r  # full-plane window
    Z = 2.6 * a  # zoom half-width around (A, 0)
    gx, gy = np.linspace(-W, W, 360), np.linspace(-H, H, 140)
    zx, zy = np.linspace(A - Z, A + Z, 220), np.linspace(-Z, Z, 220)
    GX, GY = np.meshgrid(gx, gy)
    ZX, ZY = np.meshgrid(zx, zy)
    bins = np.linspace(-Z, Z, 53)

    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1.25, 0.55], hspace=0.38, wspace=0.18,
                          left=0.04, right=0.98, top=0.86, bottom=0.07)
    rows = []
    for i, (frames, name) in enumerate(((Fe, "Exact PF-ODE"), (Fs, "Smoothed PF-ODE"))):
        axc, axz, axm = (fig.add_subplot(gs[i, k]) for k in range(3))
        imc = axc.imshow(np.zeros_like(GX), extent=(-W, W, -H, H), origin="lower", cmap="Greys", vmin=0, vmax=1,
                         aspect="equal", alpha=0.5)
        imz = axz.imshow(np.zeros_like(ZX), extent=(A - Z, A + Z, -Z, Z), origin="lower", cmap="Greys", vmin=0,
                         vmax=1, aspect="equal", alpha=0.5)
        axz.axhspan(-0.95 * a, 0.95 * a, color=AQUA, alpha=0.15, lw=0)
        axm.axhspan(-0.95 * a, 0.95 * a, color=AQUA, alpha=0.15, lw=0)
        for ax in (axc, axz):
            ax.scatter(*m2.mu.T, marker="x", s=40, c="#222", lw=1.2, zorder=5)
            ax.tick_params(labelsize=8, colors="#555")
        axc.add_patch(plt.Rectangle((A - Z, -Z), 2 * Z, 2 * Z, fill=False, ec="#444", lw=0.8, ls="--"))
        axc.set_xlim(-W, W)
        axc.set_ylim(-H, H)
        axc.set_xlabel("coarse axis x", fontsize=8)
        axc.set_ylabel("fine axis y", fontsize=8)
        axc.set_title(name, fontsize=11, loc="left", fontweight="bold")
        axz.set_xlim(A - Z, A + Z)
        axz.set_ylim(-Z, Z)
        axz.set_xticks([A - 2 * a, A, A + 2 * a])
        axz.set_xticklabels(["A−2a", "A", "A+2a"])
        axz.set_yticks([-2 * a, -a, 0, a, 2 * a])
        axz.set_yticklabels(["−2a", "−a", "0", "a", "2a"])
        axz.set_title("zoom: right group (dashed box)", fontsize=9, loc="left")
        axm.set_ylim(-Z, Z)
        axm.set_xlim(0, 0.3)
        axm.set_yticks([-a, 0, a])
        axm.set_yticklabels(["−a", "0", "a"])
        axm.tick_params(labelsize=8, colors="#555")
        axm.set_xlabel("fraction / bin", fontsize=8)
        axm.set_title("projection on y\n= 1D theorem's z", fontsize=9, loc="left")
        for s in ("top", "right"):
            axm.spines[s].set_visible(False)
        sc = axc.scatter(frames[0][show, 0], frames[0][show, 1], s=7, c=col, alpha=0.75, lw=0)
        sz = axz.scatter(frames[0][show][right, 0], frames[0][show][right, 1], s=14, c=col[right], alpha=0.85, lw=0)
        bars = axm.barh(0.5 * (bins[1:] + bins[:-1]), np.zeros(len(bins) - 1), height=np.diff(bins) * 0.85,
                        color=ORANGE if i else BLUE, alpha=0.9)
        txt = axc.text(1.0, 1.03, "", transform=axc.transAxes, ha="right", va="bottom", fontsize=10, color="#333")
        rows.append((frames, imc, imz, sc, sz, bars, txt))
    head = fig.text(0.5, 0.955, "", ha="center", fontsize=13)
    fig.text(0.5, 0.900, f"Means (cA, ja) marked ×; A = {A:g}a, ρ = {rho:g}a, onset r = {r:g}a.  Dots coloured by "
             "starting fine label J (blue −1, orange +1).  Grey: exact density $p_v$.  Shaded: bridge |y| ≤ 0.95a.\nSmoothed score = average of the score over a square of half-width h(v).",
             ha="center", fontsize=9, color="#555")
    nF, hold = len(sig), 25

    def draw(k):
        k = min(k, nF - 1)
        v = sig[k] ** 2
        pc = np.exp(m2.logp(np.stack([GX, GY], -1), v))
        pz = np.exp(m2.logp(np.stack([ZX, ZY], -1), v))
        for frames, imc, imz, sc, sz, bars, txt in rows:
            X = frames[k]
            imc.set_data(pc / pc.max())
            imz.set_data(pz / pz.max())
            sc.set_offsets(X[show])
            sz.set_offsets(X[show][right])
            hist, _ = np.histogram(X[rgt_all, 1], bins=bins)
            for b, hv in zip(bars, hist / rgt_all.sum()):
                b.set_width(hv)
            inside = C * X[:, 0] > 0
            txt.set_text(f"in bridge: {np.mean(inside & (np.abs(X[:, 1]) <= 0.95 * a)):5.1%}   "
                         f"wrong group: {np.mean(~inside):.1e}")
        head.set_text(f"σ = √v = {sig[k]:.3f} a")
        return []

    anim = FuncAnimation(fig, draw, frames=nF + hold, blit=False)
    anim.save(os.path.join(OUT, "2d_particles_exact_vs_smoothed.gif"), writer=PillowWriter(fps=12), dpi=args.gif_dpi)
    draw(nF - 1)
    fig.savefig(os.path.join(OUT, "2d_particles_final_frame.png"), dpi=120)
    plt.close(fig)

    # static: 2D paths in the zoom + projection check
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    pick = np.where(rgt_all & (np.abs(Fe[0][:, 0] - A) < 3 * a) & (np.abs(Fe[0][:, 1]) < 3 * a))[0][:45]
    fate = np.where(Xe[pick, 1] > 0, ORANGE, BLUE)
    for ax, F, title in ((axes[0], Fe, "Exact PF-ODE paths"), (axes[1], Fs, "Smoothed PF-ODE paths")):
        ax.axhspan(-0.95 * a, 0.95 * a, color=AQUA, alpha=0.15, lw=0)
        for k, idx in enumerate(pick):
            ax.plot(F[:, idx, 0], F[:, idx, 1], color=fate[k], lw=0.8, alpha=0.8)
            ax.scatter(F[0, idx, 0], F[0, idx, 1], s=8, color=fate[k], alpha=0.5, lw=0)
            ax.scatter(F[-1, idx, 0], F[-1, idx, 1], s=14, color="#222", lw=0, zorder=4)
        ax.scatter(*m2.mu[2:].T, marker="x", s=50, c="#222", lw=1.3, zorder=5)
        ax.set_xlim(A - 3 * a, A + 3 * a)
        ax.set_ylim(-3 * a, 3 * a)
        ax.set_aspect("equal")
        ax.set_title(title + " (start: faint dot, end: black)", fontsize=10, loc="left")
        ax.set_xlabel("x")
        style(ax)
    axes[0].set_ylabel("y   (colour = mode chosen by the exact flow)")
    ax = axes[2]
    hb = np.linspace(-1.4, 1.4, 113)
    ax.axvspan(-0.95, 0.95, color=AQUA, alpha=0.15, lw=0)
    w = np.full(rgt_all.size, 1 / rgt_all.size)
    ax.hist(C * Xs[:, 1], bins=hb, weights=w, color=ORANGE, alpha=0.55, label="2D smoothed: y endpoint")
    ax.hist(z1s, bins=hb, weights=w, histtype="step", color="#222", lw=1.3, label="1D theorem: z endpoint")
    ax.set_ylim(0, 0.03)
    ax.set_xlabel("fine coordinate / a   (spikes at ±1 clipped)")
    ax.set_ylabel("fraction / bin")
    ax.set_title("Projection check: same starts, 2D y vs 1D z", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper center")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2d_paths_and_projection.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--A", type=float, default=30)
    p.add_argument("--r", type=float, default=5)
    p.add_argument("--rho", type=float, default=0.01)
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--n_nodes", type=int, default=4, help="Gauss-Legendre nodes along each side of the square")
    p.add_argument("--per_unit", type=int, default=320)
    p.add_argument("--n_frames", type=int, default=100)
    p.add_argument("--n_show", type=int, default=500)
    p.add_argument("--gif_dpi", type=int, default=72)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.n, args.per_unit, args.n_frames, args.n_show = 1000, 120, 40, 200
    run(args)
