"""Figure: four-point phase diagram. Interpolation rate over (onset, core width kappa) from the T1 closed form,
with the simulated sampler overlaid as dots and the region boundaries drawn.

Left: class-aware S-PL (within-pair gaps only). Right: class-blind S-PL (every gap); cells with coarse damage above 0.1
are greyed. Dots: the ODE simulation of plan_toy.py at the same (onset, strength), same colour scale.
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plan_toy as pt

RATIO = int(sys.argv[1]) if len(sys.argv) > 1 else 10
IKEY = sys.argv[2] if len(sys.argv) > 2 else "I_pair_0.05"
A = RATIO * pt.a; y = np.array([-A - 1, -A + 1, A - 1, A + 1.0])
INK, INK2, GRID, AXIS, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f47230"
TAU = float(IKEY.split("_")[-1]); LAM = np.log((2 - TAU) / TAU) / (1 - TAU)
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

r0 = np.geomspace(0.05, 3 * A, 140); kap = np.linspace(0.1, 3.0, 80)
xq, kq = pt.quantile_states(y, r0); cs = np.where(kq < 2, -A, A); cr = np.sign(xq) * A
grid = {}
for kind in ("spl_aware", "spl_blind"):
    I = np.zeros((len(kap), len(r0))); L = np.zeros_like(I)
    for i, kp in enumerate(kap):
        m = pt.metrics(pt.fate(kind, xq, r0[:, None], A, kp), cs, cr, A); I[i] = m[IKEY]; L[i] = m["L_pair_0.05"]
    grid[kind] = (I, L)
vmax = max(g[0].max() for g in grid.values())
sim = json.load(open(os.path.join(HERE, "out", "plan_toy.json")))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for a_, kind, title in zip(ax, ("spl_aware", "spl_blind"), ("Smoothing inside pairs only", "Smoothing every gap")):
    I, L = grid[kind]
    pc = a_.pcolormesh(r0, kap, I, cmap=cmap, vmin=0, vmax=vmax, shading="auto", rasterized=True)
    if kind == "spl_blind":
        a_.contourf(r0, kap, L, levels=[0.1, 1.0], colors=["#9c9c9c"], alpha=0.55)
        a_.contour(r0, kap, L, levels=[0.1], colors=[INK2], linewidths=1)
        a_.text(0.33 * A, 0.76, "coarse damage\nabove 0.1", color=INK, fontsize=8, ha="center", va="center", linespacing=1.3)
    a_.plot(1 / kap, kap, color=INK, lw=1.2)                                       # resolution line kappa r0 = a
    a_.text(1 / 2.2 * 1.08, 2.2, "κ r₀ = a", color=INK, fontsize=8, va="center")
    a_.plot(2 / (kap + np.sqrt(kap ** 2 + 2 * LAM)), kap, color=ORANGE, lw=2, solid_capstyle="round")   # closed-form best onset
    if kind == "spl_aware": a_.text(2 / (2.75 + np.sqrt(2.75 ** 2 + 2 * LAM)) * 0.93, 2.75, "best onset", color=INK, fontsize=8, va="center", ha="right")
    for c in sim["cells"]:
        if c["ratio"] != RATIO or c["kind"] != kind: continue
        rr = np.array(c["r0"][:-1]); vals = np.array(c["meas"][IKEY][:-1])
        a_.scatter(rr, np.full_like(rr, c["kappa"]), c=vals, cmap=cmap, vmin=0, vmax=vmax, s=22, edgecolors=INK2, linewidths=0.5, zorder=3)
    a_.set_xscale("log"); a_.set_xlim(r0[0], r0[-1]); a_.set_ylim(kap[0], kap[-1])
    a_.set_xlabel("Smoothing onset r₀ / a"); a_.set_title(title, color=INK, fontsize=10, loc="left")
ax[0].set_ylabel("Core width κ")
cb = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Interpolation rate I", color=INK2); cb.outline.set_edgecolor(AXIS)
fig.suptitle(f"Four training points, pair spacing 2a, pairs {2 * RATIO}a apart. Colour: closed form. Dots: simulated sampler.", x=0.01, ha="left", color=INK, fontsize=10)
out = os.path.join(HERE, "out", f"plan_toy_phase_A{RATIO}_{IKEY.replace('.', '')}.png")
fig.savefig(out, dpi=170, facecolor="white", bbox_inches="tight"); print(out)
