"""Two analyses of the saved S1 runs for the depth-and-width frame (PLAN.md, "Proposed frame"). No new runs.

(1) One curve. For nearest pair, every S1 setting and onset is placed by one number: the share of samples whose
    final pair crosses the level above (differs in the group of some feature). If the width of the level against
    the data is what matters, runs with different k, N and A fall on one curve. Only onsets where the level above
    is kept (source loss within budget) are used. The FashionMNIST crossing shares (out/fmnist_neighbours.txt) are
    marked on the same axis.

(2) Two widths. The toy sets the number of splits to protect (the groups, k_above) and the number being smoothed
    (the fine values, k_this) both to k. From the per-feature rates of per-feature `box` with every combination
    present, which do not depend on k, the window edges are computed for each width separately:
      upper edge: 1 - (1 - p_other(r0))^k_above = 0.05      (p_other: a feature ends inside the other group)
      lower edge: P(Binomial(k_this, p_int(r0)) >= ceil(0.1 k_this)) = 1/2   (p_int: a feature ends in between)

Writes out/width_analysis.txt and out/figA8_one_curve.png.

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with matplotlib python width_analysis.py
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
EPS, C = 0.05, 0.1
FM_BAND = (0.06, 0.31)      # FashionMNIST, similar classes, sigma 0 to 4 (out/fmnist_neighbours.txt)
FM_LOW = (0.001, 0.04)      # dissimilar classes (Trouser, Bag)


def binom_tail(k, m, p):
    """P(Binomial(k, p) >= m)."""
    return sum(math.comb(k, j) * p ** j * (1 - p) ** (k - j) for j in range(m, k + 1))


def crossing(xs, ys, level, rising):
    """First x where y crosses level (rising or falling), linear between grid points; None if it never does."""
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if (y0 < level <= y1) if rising else (y0 <= level < y1):
            return x0 + (level - y0) * (x1 - x0) / (y1 - y0)
    return None


def main():
    runs = json.load(open(os.path.join(OUT, "s1_runs.json")))["runs"]
    L = []

    # ---- (1) one curve
    pr = [r for r in runs if r["smoother"] == "pair_k0.5" and r["source_loss"] <= EPS]
    x = np.array([r["straddle"] for r in pr])
    val = np.array([r["validity_loss"] for r in pr])
    ef = np.array([r["Ef_lf_nostr"] for r in pr])
    cp = np.array([r["copy_near"] for r in pr])
    kk = np.array([r["k"] for r in pr])
    L += ["(1) Nearest pair on S1, every setting and onset with source loss <= 0.05 "
          f"({len(pr)} runs; k = 6, 8, 16, 64; N = 250 to all; A = 3, 10).",
          "    x = share of samples whose final pair crosses the level above (differs in some feature's group).",
          "", "    crossing share   runs   k present      validity loss: mean [min, max]    in between E[f]: mean [min, max]"
          "    copies: mean [min, max]"]
    edges = [0, 0.02, 0.1, 0.3, 0.6, 0.9, 1.0001]
    for lo, hi in zip(edges, edges[1:]):
        m = (x >= lo) & (x < hi)
        if not m.any():
            continue
        f = lambda v: f"{v[m].mean():.3f} [{v[m].min():.3f}, {v[m].max():.3f}]"
        L.append(f"    {lo:.2f}-{min(hi, 1):.2f}        {m.sum():<6d} {str(sorted(set(kk[m].tolist()))):<14s} {f(val):<33s} {f(ef):<35s} {f(cp)}")
    b = float((x * val).sum() / (x * x).sum())
    res = val - b * x
    L += ["", f"    One number is not enough: validity loss = {b:.3f} x crossing share leaves an rms residual of {math.sqrt((res ** 2).mean()):.3f} "
          f"(largest {np.abs(res).max():.3f}; correlation {np.corrcoef(x, val)[0, 1]:.3f}). At a crossing share above 0.9 the validity loss runs from "
          f"{val[x >= 0.9].min():.3f} to {val[x >= 0.9].max():.3f}.",
          "    The second variable is the onset. Validity loss divided by crossing share, runs with a crossing share of at least 0.1,",
          "    by onset: mean [min, max] over k and N (number of runs):"]
    AA = np.array([r["A"] for r in pr]); rr = np.array([r["r0"] for r in pr])
    worst = 0.0
    for A in (3.0, 10.0):
        L.append(f"      A = {A:g}")
        for r0 in sorted(set(rr[AA == A].tolist())):
            m = (AA == A) & (rr == r0) & (x >= 0.1)
            if m.sum() < 2:
                continue
            q = val[m] / x[m]; worst = max(worst, q.max() - q.min())
            L.append(f"        r0 = {r0:<6.3f} {q.mean():.3f} [{q.min():.3f}, {q.max():.3f}]  ({m.sum()} runs, k = {sorted(set(kk[m].tolist()))})")
    L += [f"    Largest spread at one onset: {worst:.3f}.",
          f"    FashionMNIST crossing share (training image plus noise, two nearest images in different classes): {FM_BAND[0]:.2f}-{FM_BAND[1]:.2f} "
          f"for similar classes, {FM_LOW[0]:.3f}-{FM_LOW[1]:.2f} for dissimilar ones. This places images on the x-axis only; the image",
          "    blends were not examined and no validity loss is implied.", ""]

    # ---- (2) two widths
    L += ["(2) Window edges for each width separately, from per-feature rates of per-feature box with every combination present.", ""]
    for A in (3.0, 10.0):
        bx = [r for r in runs if r["smoother"] == "box" and r["N"] is None and r["A"] == A]
        r0s = sorted({r["r0"] for r in bx})
        ks = sorted({r["k"] for r in bx})
        rate = lambda key: {k: [next(r["pooled"][key] for r in bx if r["k"] == k and r["r0"] == r0) for r0 in r0s] for k in ks}
        po, pi = rate("other"), rate("interp")
        w = np.array([4000 * k for k in ks], float)
        pool = lambda d: (np.array([d[k] for k in ks]) * w[:, None]).sum(0) / w.sum()
        p_other, p_int = pool(po), pool(pi)
        spread = lambda d: max(max(d[k][i] for k in ks) - min(d[k][i] for k in ks) for i in range(len(r0s)))
        L += [f"    A = {A:g}. Per-feature rates do not depend on k: largest difference between k = {ks} at one onset is "
              f"{spread(po):.4f} (other group) and {spread(pi):.4f} (in between).",
              "      onset r0       " + " ".join(f"{r:7.3f}" for r in r0s),
              "      other group    " + " ".join(f"{p:7.4f}" for p in p_other),
              "      in between     " + " ".join(f"{p:7.4f}" for p in p_int)]
        # upper edge: log p_other is close to linear in 1/r0^2 (a Gaussian tail), so interpolate there
        pos = p_other > 0
        u, lp = 1 / np.array(r0s)[pos] ** 2, np.log(p_other[pos])
        o = np.argsort(u)
        L.append("      k_above   needed per-feature rate   upper edge      k_this   needed in-between rate   lower edge")
        for k in (1, 4, 6, 8, 16, 64, 256, 1024):
            need = 1 - (1 - EPS) ** (1 / k)
            up = None if not (lp.min() <= math.log(need) <= lp.max()) else 1 / math.sqrt(np.interp(math.log(need), lp[o][::-1], u[o][::-1]))
            m = max(1, math.ceil(C * k - 1e-9))
            lo_p, hi_p = 0.0, 1.0
            for _ in range(60):                                   # bisection for the rate giving P = 1/2
                mid = (lo_p + hi_p) / 2
                lo_p, hi_p = (mid, hi_p) if binom_tail(k, m, mid) < 0.5 else (lo_p, mid)
            need_i = hi_p
            low = crossing(np.log(r0s).tolist(), p_int.tolist(), need_i, rising=True)
            L.append(f"      {k:<9d} {need:<25.5f} {'beyond grid' if up is None else f'{up:.2f}':<15s} {k:<8d} "
                     f"{need_i:<24.4f} {'none' if low is None else f'{math.exp(low):.2f}'}")
        L.append("")
    L += ["    Reading: the upper edge moves only with the number of splits to protect, the lower edge only with the number being",
          "    smoothed and hardly at all. A level of any width under a level of width k_above has the window [lower(k_this), upper(k_above)].",
          "    The upper edges here interpolate the rate in 1/r0^2 and are not biased low like the report's (linear in log r0)."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "width_analysis.txt"), "w").write(txt)
    print(txt)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figure skipped")
        return
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
    cols = {6: "#1b9e77", 8: "#d95f02", 16: "#7570b3", 64: "#e7298a"}
    for ax, y, name in zip(axs, (val, ef, cp), ("validity loss (off the data)", "in between, valid: $E[f]$", "copies")):
        ax.axvspan(*FM_BAND, color="0.85", lw=0, label="FashionMNIST, similar classes")
        ax.axvspan(*FM_LOW, color="0.65", lw=0, label="FashionMNIST, dissimilar classes")
        for k in sorted(cols):
            for A, mk in ((3.0, "o"), (10.0, "s")):
                m = (kk == k) & (AA == A)
                ax.scatter(x[m], y[m], s=18, marker=mk, color=cols[k], alpha=0.75, label=f"$k={k}$, $A={A:g}$")
        ax.set_xlabel("share of nearest pairs that cross the level above")
        ax.set_title(name, fontsize=10)
    axs[0].legend(fontsize=6.5, ncol=2, loc="upper left")
    fig.suptitle("Nearest pair on sparse data: every setting and onset on one axis (onsets with source loss within budget)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figA8_one_curve.png"), dpi=150)


if __name__ == "__main__":
    main()
