"""Slide 'Sensitivity to scale separation': four-point toy, the team's S-PL rule (nearest two points), kappa = 0.5.
out/fig_story_toy_I.png  interpolation inside a pair against the onset, one line per A / a
out/fig_story_toy_L.png  coarse damage against the onset when every gap is smoothed (spl_blind), one line per A / a
Data: out/plan_toy.json (plan_toy.py, 8,000 trajectories and 40 onsets per separation)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLS = {3: "#257de0", 10: "#f47230", 50: "#00b894"}
MARK = {3: "o", 10: "s", 50: "^"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fdfcf7", "axes.facecolor": "#fdfcf7", "savefig.facecolor": "#fdfcf7"})
d = json.load(open(os.path.join(HERE, "out", "plan_toy.json")))
CELLS = {kd: {c["ratio"]: c for c in d["cells"] if c["kind"] == kd and c["kappa"] == 0.5} for kd in ("spl_nn2", "spl_blind")}

for key, ylab, fn, lim, kd in (("I_pair_0.05", "Share between the two points of a pair", "I", 0.34, "spl_nn2"),
                               ("L_pair_0.05", "Share leaving toward the other group", "L", 0.34, "spl_blind")):
    cells = CELLS[kd]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for R in (3, 10, 50):
        c = cells[R]; r0 = np.array(c["r0"][:-1]); y = np.array(c["meas"][key][:-1], dtype=float)
        ax.plot(r0, y, color=COLS[R], lw=2, marker=MARK[R], ms=5, markevery=4, mec="white", mew=1, label=f"A/a = {R}")
    if fn == "I":
        ax.axvline(0.60, color=AXIS, lw=1, ls="--"); ax.text(0.62, lim * 0.95, "0.60a", color=INK2, fontsize=8, va="top")
    else:
        ax.axhline(0.1, color=AXIS, lw=1, ls="--"); ax.text(0.06, 0.115, "limit 0.1", color=INK2, fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(0.05, 3); ax.set_ylim(0, lim)
    ax.set_xticks([0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.1", "0.3", "1", "3"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Onset r₀ / a"); ax.set_ylabel(ylab)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("S-PL on the nearest pair" if fn == "I" else "S-PL on every gap", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "out", f"fig_story_toy_{fn}.png"), dpi=220); plt.close(fig)
    for R in (3, 10, 50):
        c = cells[R]; y = np.array(c["meas"][key][:-1], dtype=float); r0 = np.array(c["r0"][:-1])
        if fn == "I": print(R, "peak", round(float(np.nanmax(y)), 3), "at", round(float(r0[np.nanargmax(y)]), 3))
        else: print(R, "L first > 0.1 at", round(float(r0[np.argmax(y > 0.1)]), 2) if (y > 0.1).any() else "never", "max", round(float(np.nanmax(y)), 3))
