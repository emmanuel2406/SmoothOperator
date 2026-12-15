"""Figure 1: the switched sampler on four training points (pairs at -5 and +5, half-gap a = 1).
Left: exact score at every noise level, every trajectory ends on a training point. Right: exact score above the onset
r0 = 0.6a, S-PL with core width 0.5 inside each pair below it; trajectories ending between the two points of a pair are
interpolants. The fine and class windows of this training set are marked.
"""
import math, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plan_toy as pt

A, KAPPA, R0, RMAX, RMIN, STEPS, NT = 5.0, 0.5, 0.6, 15.0, 0.005, 800, 70
INK, INK2, GRID, AXIS, BLUE, GREY, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#a8a8a8", "#fdfcf7"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10.5, "figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
y = np.array([-A - 1, -A + 1, A - 1, A + 1.0]); W = pt.windows(A)
rng = np.random.default_rng(3); x0 = y[rng.integers(0, 4, NT)] + RMAX * rng.standard_normal(NT)
ex, spl = pt.make_score("exact", y, KAPPA, A), pt.make_score("spl_aware", y, KAPPA, A)
sg = np.geomspace(RMAX, RMIN, STEPS + 1)


def run(switch):
    x = x0.copy(); path = [x.copy()]
    for s, s2 in zip(sg[:-1], sg[1:]):
        f = lambda x, s: -s * (spl(x, s) if (switch and s <= R0) else ex(x, s))
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2)); path.append(x.copy())
    return np.array(path)


fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.5), sharey=True)
for a, switch, title in zip(ax, (False, True), ("Exact score throughout", f"Exact score above r₀ = {R0:g}a, S-PL below")):
    P = run(switch); end = P[-1]; itp = np.min(np.abs(end[:, None] - y[None]), 1) > 0.05
    if switch: a.axvspan(RMIN, R0, color="#efede6", zorder=0); a.axvline(R0, color=INK, lw=1.2, zorder=2); a.text(R0 / 1.1, 7.6, "onset", color=INK, fontsize=9.5, ha="left", va="center", zorder=5, bbox=dict(facecolor="#efede6", edgecolor="none", pad=1.5))
    for nm, v in (("fine window", W["fine"]), ("class window", W["class"])):
        a.axvline(v, color=AXIS, lw=1, zorder=1); a.text(v * 1.1, 7.6, nm, color=INK2, fontsize=9.5, ha="right", va="center", zorder=5, bbox=dict(facecolor=BG, edgecolor="none", pad=1.5))
    for j in np.argsort(itp):
        a.plot(sg, P[:, j], color=BLUE if itp[j] else GREY, lw=1.1 if itp[j] else 0.8, alpha=0.95 if itp[j] else 0.7, zorder=3 if itp[j] else 2)
    a.scatter(np.full(4, RMIN * 0.8), y, s=40, color=INK, zorder=4, clip_on=False)
    a.set_xscale("log"); a.set_xlim(RMAX, RMIN * 0.8); a.set_ylim(-8.2, 8.2); a.minorticks_off()
    a.set_xticks([10, 1, 0.1, 0.01]); a.set_xticklabels(["10", "1", "0.1", "0.01"]); a.set_yticks([-6, -4, 0, 4, 6])
    a.grid(axis="y", color=GRID, lw=1); a.set_xlabel("Noise level r / a"); a.set_title(title, color=INK, fontsize=11.5, loc="left")
    a.text(0.99, 0.02, f"{itp.mean():.0%} end between two training points", transform=a.transAxes, ha="right", va="bottom", color=INK2, fontsize=9.5)
ax[0].set_ylabel("Position x / a")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=GREY, lw=1.5, label="Ends on a training point"), Line2D([], [], color=BLUE, lw=1.5, label="Ends between the two points of a pair"),
     Line2D([], [], marker="o", ls="", color=INK, ms=6, label="Training point")]
fig.legend(handles=h, loc="upper left", ncol=3, frameon=False, fontsize=10.5, labelcolor=INK2, bbox_to_anchor=(0.0, 0.94))
fig.suptitle("The switched sampler: exact score above the onset, a smoother of core width κ = 0.5 below", x=0.01, y=0.995, ha="left", color=INK, fontsize=12.5)
fig.tight_layout(rect=(0, 0.0, 1, 0.9))
out = os.path.join(HERE, "out", "fig1_schematic.png"); fig.savefig(out, dpi=300, facecolor=BG); print(out)
