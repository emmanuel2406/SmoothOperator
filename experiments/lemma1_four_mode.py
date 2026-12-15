"""Numerical check of theory/Lemma1.pdf: score smoothing in a four-component Gaussian mixture.

Data  X0 = C A + J a + rho G  (C, J uniform signs).  Means -A-a, -A+a, A-a, A+a; component std rho.
p_v = noised density with total component variance v.  Onset: start from p_{r^2} (with labels C, J).

  exact flow     dx/dv = -1/2 s_v(x),        s_v = d/dx log p_v
  smoothed flow  dx/dv = -1/2 S_v(x),        S_v(x) = (1/2h) int_{x-h}^{x+h} s_v,  h(v) = a - sqrt(v)/24
                                              = (log p_v(x+h) - log p_v(x-h)) / (2h)   (exact, by FTC)

both run from v = r^2 down to v = rho^2.  We integrate with RK4 in s = log sqrt(v), where
dx/ds = -v * score(x), which keeps the step well scaled from v = 36 down to v = 1e-4.

Probabilities are computed two ways:
  * quadrature: the flow is a monotone 1D map T, so Pr{T(X) in [lo, hi]} = Q(T^-1(hi)) - Q(T^-1(lo)),
    with Q the onset CDF of the labelled group.  T is tabulated on a dense grid (smoothed flow) or given
    in closed form by the quantile map F_{rho^2}^-1 o F_{r^2} (exact flow: the 1D PF-ODE is the monotone
    transport between marginals).
  * Monte Carlo: labelled particles pushed through the RK4 flows (default config only).
The mixture is symmetric and both scores are odd, so every C = -1 statistic equals the C = +1 one;
we compute with C = +1.

Run:  python experiments/lemma1_four_mode.py            -> experiments/lemma1/{results.json, *.png, *.gif}
      python experiments/lemma1_four_mode.py --quick    (fewer steps / particles, for a smoke test)
"""

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.special import ndtr  # standard normal CDF

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lemma1")
Phi = ndtr

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"


# ------------------------------------------------------------------ mixture and scores
class Mixture:
    def __init__(self, A, a=1.0):
        self.A, self.a = A, a
        self.mu = np.array([-A - a, -A + a, A - a, A + a])

    def logp(self, x, v):
        d = x[..., None] - self.mu
        e = -(d**2) / (2 * v)
        m = e.max(-1)
        return m + np.log(np.exp(e - m[..., None]).sum(-1)) - math.log(4) - 0.5 * math.log(2 * math.pi * v)

    def score(self, x, v):
        d = x[..., None] - self.mu
        e = -(d**2) / (2 * v)
        w = np.exp(e - e.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        return -(w * d).sum(-1) / v

    def h(self, v):
        return self.a - math.sqrt(v) / 24

    def smoothed(self, x, v):
        h = self.h(v)
        return (self.logp(x + h, v) - self.logp(x - h, v)) / (2 * h)

    def cdf(self, x, v):
        return Phi((np.asarray(x)[..., None] - self.mu) / math.sqrt(v)).mean(-1)

    def quantile(self, u, v, iters=200):
        """Vectorised bisection for F_v^-1(u)."""
        u = np.asarray(u, dtype=float)
        lo = np.full_like(u, self.mu[0] - 40 * math.sqrt(v))
        hi = np.full_like(u, self.mu[-1] + 40 * math.sqrt(v))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            left = self.cdf(mid, v) < u
            lo = np.where(left, mid, lo)
            hi = np.where(left, hi, mid)
        return 0.5 * (lo + hi)


def group_cdf(x, A, a, r):
    """CDF of the C = +1 onset law 1/2 N(A-a, r^2) + 1/2 N(A+a, r^2)."""
    return 0.5 * (Phi((x - A + a) / r) + Phi((x - A - a) / r))


def e_coarse(A, a, r):
    return 0.5 * Phi(-(A - a) / r) + 0.5 * Phi(-(A + a) / r)


# ------------------------------------------------------------------ flow integrator
def flow(x0, field, r, rho, n_steps, n_frames=0):
    """RK4 in s = log sqrt(v) from sqrt(v) = r down to rho.  Returns endpoint (and frames if asked)."""
    s = np.linspace(math.log(r), math.log(rho), n_steps + 1)
    ds = s[1] - s[0]

    def f(x, si):
        v = math.exp(2 * si)
        return -v * field(x, v)

    x = np.array(x0, dtype=float)
    every = n_steps // n_frames if n_frames else 0
    frames, sig = ([x.copy()], [r]) if n_frames else (None, None)
    for i in range(n_steps):
        k1 = f(x, s[i])
        k2 = f(x + 0.5 * ds * k1, s[i] + 0.5 * ds)
        k3 = f(x + 0.5 * ds * k2, s[i] + 0.5 * ds)
        k4 = f(x + ds * k3, s[i + 1])
        x = x + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if n_frames and (i + 1) % every == 0:
            frames.append(x.copy())
            sig.append(math.exp(s[i + 1]))
    if n_frames:
        return x, np.array(frames), np.array(sig)
    return x


def steps_for(r, rho, per_unit=320):
    """Number of RK4 steps: ~per_unit steps per unit of log-sigma."""
    return int(math.ceil(per_unit * math.log(r / rho)))


# ------------------------------------------------------------------ the theorem's quantities
def forward_claims(A, a, r):
    """Statements 1-2 (forward TV), closed form + numerical integration."""
    x = np.linspace(-A - a - 20 * r, A + a + 20 * r, 400001)
    dx = x[1] - x[0]
    phi = lambda m: np.exp(-((x - m) ** 2) / (2 * r * r)) / math.sqrt(2 * math.pi * r * r)
    Pp, Pm = phi(A + a), phi(A - a)
    Q = 0.5 * (Pp + Pm)
    Qplus, Qminus = Q, 0.5 * (phi(-A + a) + phi(-A - a))
    tv_fine_num = 0.5 * np.abs(Pp - Q).sum() * dx
    bayes_J_num = 0.5 * np.minimum(Pp, Pm).sum() * dx
    one_minus_tv_coarse_num = np.minimum(Qplus, Qminus).sum() * dx  # = 1 - TV = 2 e(r)
    e = e_coarse(A, a, r)
    return dict(
        tv_fine=float(Phi(a / r) - 0.5),
        tv_fine_numeric=float(tv_fine_num),
        bayes_error_J=float(1 - Phi(a / r)),
        bayes_error_J_numeric=float(bayes_J_num),
        e_r=float(e),
        tv_coarse=float(1 - 2 * e),
        one_minus_tv_coarse_numeric=float(one_minus_tv_coarse_num),
    )


def smoothed_quadrature(mix, r, rho, n_grid, per_unit=320):
    """Tabulate the smoothed flow map on a grid of C=+1 starts and read off the theorem's probabilities."""
    A, a = mix.A, mix.a
    grid = np.linspace(A - a - 10 * r, A + a + 10 * r, n_grid)
    grid = grid[grid != 0.0]  # x = 0 is the (unstable) fixed point between groups; float noise kicks it off
    T = flow(grid, mix.smoothed, r, rho, steps_for(r, rho, per_unit))
    monotone = bool(np.all(np.diff(T) > 0))
    inv = lambda y: np.interp(y, T, grid)
    Q = lambda x0: group_cdf(x0, A, a, r)

    def prob(lo, hi):
        return float(Q(inv(hi)) - Q(inv(lo)))

    p_bridge = prob(A - 0.95 * a, A + 0.95 * a)
    p_out_T = 1 - prob(A - a - 3 * rho, A + a + 3 * rho)
    # S_v is odd, so 0 is a fixed point and no path crosses it: check that on the grid, then
    # Pr{C X_end < 0} = Pr{C x_start < 0} = Q(0) exactly (interpolating T^-1 near 0 is ill-conditioned).
    sign_preserved = bool(np.all(np.sign(T) == np.sign(grid)))
    p_wrong = float(Q(0.0)) if sign_preserved else float("nan")
    # comparison bound |z_end| <= (a - rho/24)/(a - r/24) |z_start|, on starts well inside the right group
    z0, z1 = grid - A, T - A
    sel = (np.abs(z0) > 1e-9) & (grid > A / 2)
    ratio_max = float(np.max(np.abs(z1[sel]) / np.abs(z0[sel])))
    inner = np.abs(z0) <= 0.711 * a
    return dict(
        grid=grid,
        T=T,
        monotone=monotone,
        p_bridge=p_bridge,
        p_outside_T=float(p_out_T),
        p_wrong_sign=p_wrong,
        sign_preserved=sign_preserved,
        closest_start_to_0=float(np.min(np.abs(grid))),
        ratio_max=ratio_max,
        ratio_bound=(a - rho / 24) / (a - r / 24),
        max_abs_zend_from_0711=float(np.max(np.abs(z1[inner]))),
        p_start_within_0711=float(group_cdf(A + 0.711 * a, A, a, r) - group_cdf(A - 0.711 * a, A, a, r)),
    )


def exact_quadrature(mix, r, rho):
    """Exact flow = quantile map F_{rho^2}^-1 o F_{r^2}; its preimages are F_{r^2}^-1 o F_{rho^2}."""
    A, a = mix.A, mix.a
    pre = lambda y: float(mix.quantile(mix.cdf(np.array([y]), rho**2), r**2)[0])
    Q = lambda x0: group_cdf(x0, A, a, r)
    p_bridge_labelled = Q(pre(A + 0.95 * a)) - Q(pre(A - 0.95 * a))
    # bridge mass of p_{rho^2} itself (either group), an upper bound for the labelled probability
    Fe = lambda y: float(mix.cdf(np.array([y]), rho**2)[0])
    p_bridge_marginal = 2 * (Fe(A + 0.95 * a) - Fe(A - 0.95 * a))
    bound = Phi(-0.05 * a / rho) + Phi(-(2 * A - 1.95 * a) / rho)
    return dict(p_bridge_labelled=float(p_bridge_labelled), p_bridge_marginal=float(p_bridge_marginal), bound=float(bound))


# ------------------------------------------------------------------ main experiment
def run(args):
    os.makedirs(OUT, exist_ok=True)
    a = 1.0
    results = dict(config=vars(args), cases=[])
    t0 = time.time()

    # ---- 1. theorem checks on a grid of admissible parameters
    for A in args.A_list:
        for rho in args.rho_list:
            for r in args.r_list:
                mix = Mixture(A * a, a)
                fw = forward_claims(A * a, a, r * a)
                sm = smoothed_quadrature(mix, r * a, rho * a, args.n_grid, args.per_unit)
                ex = exact_quadrature(mix, r * a, rho * a)
                checks = {
                    "1  TV(P^{c,j},Q^c) <= 0.079260": fw["tv_fine"] <= 0.079260 + 1e-9,
                    "1  Bayes error for J >= 0.4207": fw["bayes_error_J"] >= 0.4207 - 1e-9,
                    "2  TV(Q+,Q-) > 0.99999920": fw["tv_coarse"] > 0.99999920,
                    "2  e(r) < 4e-7": fw["e_r"] < 4e-7,
                    "3  Pr{X in B_C} >= 0.089 (smoothed)": sm["p_bridge"] >= 0.089,
                    "3  Pr{X notin T_C} < 0.00271 (smoothed)": sm["p_outside_T"] < 0.00271,
                    "3  Pr{C X < 0} = e(r) (smoothed)": sm["sign_preserved"] and abs(sm["p_wrong_sign"] - fw["e_r"]) <= 1e-9 * fw["e_r"],
                    "4  Pr{X in B_C} < 2.87e-7 (exact)": ex["p_bridge_labelled"] < 2.87e-7,
                    "proof  |z_end| <= (a-rho/24)/(a-r/24)|z_start|": sm["ratio_max"] <= sm["ratio_bound"] * (1 + 1e-9),
                    "proof  |z_start|<=0.711a  =>  |z_end|<=0.95a": sm["max_abs_zend_from_0711"] <= 0.95 * a,
                }
                case = dict(
                    A=A, rho=rho, r=r, forward=fw,
                    smoothed={k: v for k, v in sm.items() if k not in ("grid", "T")},
                    exact=ex, checks=checks, all_pass=all(checks.values()),
                )
                results["cases"].append(case)
                print(
                    f"A={A:>4} rho={rho:<6} r={r:<4} | TVfine={fw['tv_fine']:.6f} e(r)={fw['e_r']:.2e} | "
                    f"smoothed: P(B)={sm['p_bridge']:.4f} P(~T)={sm['p_outside_T']:.2e} "
                    f"P(CX<0)={sm['p_wrong_sign']:.2e} ratio={sm['ratio_max']:.4f}<= {sm['ratio_bound']:.4f} | "
                    f"exact: P(B)={ex['p_bridge_labelled']:.2e} | {'PASS' if case['all_pass'] else 'FAIL'}"
                    f"  [{time.time() - t0:.0f}s]",
                    flush=True,
                )

    # ---- 2. Monte Carlo on the default config (also cross-checks the exact RK4 flow against the quantile map)
    A, rho, r = args.A_default * a, args.rho_default * a, args.r_default * a
    mix = Mixture(A, a)
    rng = np.random.default_rng(0)
    N = args.n_mc
    C = rng.choice([-1, 1], N)
    J = rng.choice([-1, 1], N)
    x0 = C * A + J * a + r * rng.standard_normal(N)
    n_steps = steps_for(r, rho, args.per_unit)
    n_steps -= n_steps % args.n_frames
    xs_end, xs_frames, sig = flow(x0, mix.smoothed, r, rho, n_steps, args.n_frames)
    xe_end, xe_frames, _ = flow(x0, mix.score, r, rho, n_steps, args.n_frames)
    xe_quant = mix.quantile(mix.cdf(x0, r**2), rho**2)

    def mc_stats(xend):
        z = C * xend - A  # position relative to the *starting* group centre (reflect C = -1)
        return dict(
            p_bridge=float(np.mean(np.abs(z) <= 0.95 * a)),
            p_outside_T=float(np.mean((z < -a - 3 * rho) | (z > a + 3 * rho))),
            p_wrong_sign=float(np.mean(C * xend < 0)),
        )

    same_mode = np.sign(xe_end) == np.sign(xe_quant)  # same coarse side
    fine_rk4 = np.sign(C * xe_end - A)
    fine_q = np.sign(C * xe_quant - A)
    results["monte_carlo"] = dict(
        A=A, rho=rho, r=r, N=N, n_steps=n_steps,
        smoothed=mc_stats(xs_end),
        exact=mc_stats(xe_end),
        exact_rk4_vs_quantile_map=dict(
            median_abs_diff=float(np.median(np.abs(xe_end - xe_quant))),
            q999_abs_diff=float(np.quantile(np.abs(xe_end - xe_quant), 0.999)),
            frac_same_coarse_side=float(np.mean(same_mode)),
            frac_same_fine_mode=float(np.mean(fine_rk4 == fine_q)),
        ),
        frac_start_wrong_sign=float(np.mean(C * x0 < 0)),
    )
    # step-size convergence of the smoothed map (half the steps)
    grid = np.linspace(A - a - 10 * r, A + a + 10 * r, 2001)
    T1 = flow(grid, mix.smoothed, r, rho, steps_for(r, rho, args.per_unit))
    T2 = flow(grid, mix.smoothed, r, rho, steps_for(r, rho, args.per_unit // 2))
    results["monte_carlo"]["smoothed_step_halving_max_diff"] = float(np.max(np.abs(T1 - T2)))
    print("Monte Carlo:", json.dumps(results["monte_carlo"], indent=1), flush=True)

    # ---- 3. onset sweep (outside the theorem's interval too)
    sweep = []
    for rr in args.sweep_r:
        sm = smoothed_quadrature(mix, rr * a, rho, args.n_grid_sweep, args.per_unit)
        sweep.append(dict(r=rr, tv_fine=float(Phi(a / rr) - 0.5), e_r=float(e_coarse(A, a, rr * a)),
                          p_bridge=sm["p_bridge"], p_outside_T=sm["p_outside_T"]))
        print(f"sweep r={rr:5.2f}: P(B)={sm['p_bridge']:.4f} P(~T)={sm['p_outside_T']:.2e} e={sweep[-1]['e_r']:.2e}",
              flush=True)
    results["onset_sweep"] = dict(A=A, rho=rho, rows=sweep)

    results["all_cases_pass"] = all(c["all_pass"] for c in results["cases"])
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o))

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    plots(mix, r, rho, x0, C, J, xe_frames, xs_frames, sig, xe_end, xs_end, sweep, args)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


# ------------------------------------------------------------------ figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.grid(alpha=0.25, lw=0.6)


def plots(mix, r, rho, x0, C, J, xe_frames, xs_frames, sig, xe_end, xs_end, sweep, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    A, a = mix.A, mix.a

    # (a) trajectories: right group, starts at onset quantiles, coloured by where the EXACT flow sends them
    u = np.linspace(0.02, 0.98, 70)
    starts = mix_quantile_group(u, A, a, r)
    n = steps_for(r, rho, args.per_unit)
    n -= n % 200
    _, fe, sg = flow(starts, mix.score, r, rho, n, 200)
    _, fs, _ = flow(starts, mix.smoothed, r, rho, n, 200)
    fate = np.where(fe[-1] > A, ORANGE, BLUE)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, fr, title in ((axes[0], fe, "Exact PF-ODE (score $s_v$)"),
                          (axes[1], fs, "Smoothed PF-ODE (box-averaged $S_v$)")):
        ax.axhspan(-0.95, 0.95, color=AQUA, alpha=0.12, lw=0)
        for k in range(len(starts)):
            ax.plot(sg, (fr[:, k] - A) / a, color=fate[k], lw=0.9, alpha=0.8)
        ax.axhline(1, color="#555", ls="--", lw=0.7)
        ax.axhline(-1, color="#555", ls="--", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlim(r, rho)
        ax.set_ylim(-4.5, 4.5)
        ax.set_xlabel(r"noise level $\sigma=\sqrt{v}$  (flow runs left $\to$ right)")
        ax.set_title(title, fontsize=11)
        style(ax)
    axes[0].set_ylabel(r"$(x - A)/a$   (right coarse group)")
    fig.suptitle(f"Trajectories from onset r = {r:g}a  (A = {A:g}a, ρ = {rho:g}a). "
                 "Colour = fine mode the exact flow picks; shaded = bridge $B_+$", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "trajectories.png"), dpi=150)
    plt.close(fig)

    # (b) endpoint distributions within the starting group
    z_e, z_s = C * xe_end - A, C * xs_end - A
    bins = np.linspace(-1.6, 1.6, 161)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    for ax, z, col, title in ((axes[0], z_e, BLUE, "exact PF-ODE"), (axes[1], z_s, ORANGE, "smoothed PF-ODE")):
        ax.axvspan(-0.95, 0.95, color=AQUA, alpha=0.12, lw=0)
        w = np.full(len(z), 1 / len(z))
        ax.hist(z / a, bins=bins, weights=w, color=col, alpha=0.9, rwidth=0.85)
        for m in (-1, 1):
            ax.axvline(m, color="#555", ls="--", lw=0.7)
        pb = np.mean(np.abs(z) <= 0.95 * a)
        ax.set_title(f"{title}:  Pr{{X in B_C}} = {pb:.4f}", fontsize=10, loc="left")
        ax.set_ylabel("fraction / bin")
        style(ax)
    axes[1].set_xlabel(r"endpoint $(C\,X_{\rho^2} - A)/a$   (shaded: bridge $B_C$)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "endpoints.png"), dpi=150)
    plt.close(fig)

    # (c) onset sweep
    rs = np.array([d["r"] for d in sweep])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.axvspan(5, 6, color="#999", alpha=0.15, lw=0)
    ax.plot(rs, [d["p_bridge"] for d in sweep], color=ORANGE, lw=2, marker="o", ms=4, label="Pr{X in B_C}, smoothed")
    ax.plot(rs, [d["tv_fine"] for d in sweep], color=BLUE, lw=2, marker="o", ms=4, label="TV(P^{c,j}, Q^c) at onset")
    ax.axhline(0.089, color=ORANGE, ls=":", lw=1)
    ax.axhline(0.08, color=BLUE, ls=":", lw=1)
    ax.set_xlabel("onset r / a")
    ax.set_title("fine level: ambiguity at onset vs interpolation at the end", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    ax = axes[1]
    ax.axvspan(5, 6, color="#999", alpha=0.15, lw=0)
    ax.semilogy(rs, [max(d["p_outside_T"], 1e-12) for d in sweep], color=ORANGE, lw=2, marker="o", ms=4,
                label="Pr{X notin T_C}, smoothed")
    ax.semilogy(rs, [max(d["e_r"], 1e-300) for d in sweep], color=BLUE, lw=2, marker="o", ms=4,
                label="e(r) = Pr{C X < 0}")
    ax.axhline(0.00271, color=ORANGE, ls=":", lw=1)
    ax.axhline(4e-7, color=BLUE, ls=":", lw=1)
    ax.set_ylim(1e-16, 1)
    ax.set_xlabel("onset r / a")
    ax.set_title("coarse level: leaving the group", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.suptitle(f"Onset sweep (A = {A:g}a, ρ = {rho:g}a); grey band = theorem's interval 5a ≤ r ≤ 6a, "
                 "dotted = theorem's bounds", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "onset_sweep.png"), dpi=150)
    plt.close(fig)

    # (d) GIF: particles under both flows
    rng = np.random.default_rng(1)
    show = np.concatenate([rng.choice(np.where(C == c)[0], args.n_show // 2, replace=False) for c in (-1, 1)])
    jit = rng.uniform(0.08, 0.92, len(show))
    col = np.where(J[show] > 0, ORANGE, BLUE)
    right = C[show] > 0
    xx = np.linspace(-A - a - 4 * r, A + a + 4 * r, 2000)
    zz = np.linspace(A - 2.6 * a, A + 2.6 * a, 800)

    fig = plt.figure(figsize=(11, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], hspace=0.45, wspace=0.12)
    rows = []
    for i, (frames, name) in enumerate(((xe_frames, "Exact PF-ODE  (score $s_v$)"),
                                        (xs_frames, "Smoothed PF-ODE  (box-averaged $S_v$)"))):
        axc, axz = fig.add_subplot(gs[i, 0]), fig.add_subplot(gs[i, 1])
        for ax in (axc, axz):
            ax.set_yticks([])
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(labelsize=8, colors="#555")
            ax.set_ylim(0, 1.05)
        axc.set_xlim(xx[0], xx[-1])
        axc.set_xlabel("x  (both coarse groups)", fontsize=8)
        axz.axvspan(A - 0.95 * a, A + 0.95 * a, color=AQUA, alpha=0.13, lw=0)
        for m in (A - a, A + a):
            axz.axvline(m, color="#555", ls="--", lw=0.7)
        axz.set_xlim(zz[0], zz[-1])
        axz.set_xticks([A - 2 * a, A - a, A, A + a, A + 2 * a])
        axz.set_xticklabels(["A−2a", "A−a", "A", "A+a", "A+2a"])
        axz.set_xlabel("zoom on the right group  (shaded: bridge $B_+$)", fontsize=8)
        axc.set_title(name, fontsize=11, loc="left", fontweight="bold")
        dc, = axc.plot([], [], color=GRAY, lw=1)
        dz, = axz.plot([], [], color=GRAY, lw=1)
        sc = axc.scatter(frames[0][show], jit, s=9, c=col, alpha=0.75, lw=0)
        sz = axz.scatter(frames[0][show][right], jit[right], s=16, c=col[right], alpha=0.85, lw=0)
        txt = axz.text(0.99, 1.02, "", transform=axz.transAxes, ha="right", va="bottom", fontsize=9, color="#333")
        rows.append((frames, dc, dz, sc, sz, txt))
    head = fig.text(0.5, 0.965, "", ha="center", fontsize=12)
    fig.text(0.5, 0.925, f"A = {A:g}a,  ρ = {rho:g}a,  onset r = {r:g}a.   Dots coloured by starting fine label J "
             "(blue J=−1, orange J=+1).   Grey: exact density $p_v$ (rescaled).", ha="center", fontsize=8.5,
             color="#555")
    hold = 25
    nF = len(sig)

    def draw(k):
        k = min(k, nF - 1)
        v = sig[k] ** 2
        pc = np.exp(mix.logp(xx, v))
        pz = np.exp(mix.logp(zz, v))
        for frames, dc, dz, sc, sz, txt in rows:
            x = frames[k]
            dc.set_data(xx, 0.95 * pc / pc.max())
            dz.set_data(zz, 0.95 * pz / pz.max())
            sc.set_offsets(np.c_[x[show], jit])
            sz.set_offsets(np.c_[x[show][right], jit[right]])
            z = C * x - A
            txt.set_text(f"in bridge $B_C$: {np.mean(np.abs(z) <= 0.95 * a):6.1%}    "
                         f"wrong group: {np.mean(C * x < 0):.1e}")
        head.set_text(f"σ = √v = {sig[k]:.3f} a")
        return []

    anim = FuncAnimation(fig, draw, frames=nF + hold, blit=False)
    anim.save(os.path.join(OUT, "particles_exact_vs_smoothed.gif"), writer=PillowWriter(fps=12), dpi=args.gif_dpi)
    draw(nF - 1)
    fig.savefig(os.path.join(OUT, "particles_final_frame.png"), dpi=130)
    plt.close(fig)


def mix_quantile_group(u, A, a, r, iters=200):
    lo = np.full_like(u, A - a - 40 * r)
    hi = np.full_like(u, A + a + 40 * r)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        left = group_cdf(mid, A, a, r) < u
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--A_list", type=float, nargs="+", default=[30, 60])
    p.add_argument("--rho_list", type=float, nargs="+", default=[0.01, 0.002])
    p.add_argument("--r_list", type=float, nargs="+", default=[5, 5.5, 6])
    p.add_argument("--A_default", type=float, default=30)
    p.add_argument("--rho_default", type=float, default=0.01)
    p.add_argument("--r_default", type=float, default=5)
    p.add_argument("--sweep_r", type=float, nargs="+",
                   default=[0.5, 1, 1.5, 2, 3, 4, 5, 5.5, 6, 7, 8, 10, 12, 14, 16, 18, 20])
    p.add_argument("--n_grid", type=int, default=10001)
    p.add_argument("--n_grid_sweep", type=int, default=4001)
    p.add_argument("--n_mc", type=int, default=40000)
    p.add_argument("--per_unit", type=int, default=320, help="RK4 steps per unit of log sigma")
    p.add_argument("--n_frames", type=int, default=100)
    p.add_argument("--n_show", type=int, default=400)
    p.add_argument("--gif_dpi", type=int, default=80)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.A_list, args.rho_list, args.r_list = [30], [0.01], [5]
        args.sweep_r = [2, 5, 10]
        args.n_grid, args.n_grid_sweep, args.n_mc, args.per_unit, args.n_frames = 2001, 1001, 4000, 120, 40
    run(args)
