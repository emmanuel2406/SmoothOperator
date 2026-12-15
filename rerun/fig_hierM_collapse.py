"""Points per class: the interpolation peak moves in fine windows but not in half-gaps.

out/fig_hierM_collapse.png  Four-level binary Gaussian hierarchies, gap ratio 3, 32 dimensions, kappa = 0.5, with 8, 32,
                            128 and 512 points per class (out/hierL4_b2M{M}_ratio3_d32_s*.json, the dense-band runs).
                            Left: share of new images against the onset in fine windows. Right: the same curves against
                            the onset in half-gaps (half the median distance to the nearest image in the same class).
                            Seed mean on a common log grid, band = seed range. Onsets stop at the class window.
"""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
MS = [8, 32, 128, 512]
COL = dict(zip(MS, ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]))   # ordinal blue ramp, validated light
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})


def curves(M, unit):
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "out", f"hierL4_b2M{M}_ratio3_d32_s*.json"))):
        d = json.load(open(f))
        if not d.get("dense"): continue
        wf, wc, h = d["windows"]["fine"], d["windows"]["class"], d["scales"]["h_fine"]
        rows = sorted((r for r in d["rows"] if r["kappa"] == 0.5 and r["r0"] < wc), key=lambda r: r["r0"])
        s = wf if unit == "fw" else h
        out.append((np.array([r["r0"] / s for r in rows]), np.array([r["I"] for r in rows])))
    return out


fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), sharey=True)
summary = {}
for ax, unit in zip(axes, ["fw", "h"]):
    for M in MS:
        cs = curves(M, unit)
        lo, hi = max(c[0].min() for c in cs), min(c[0].max() for c in cs)
        g = np.geomspace(lo, hi, 200)
        Ys = np.array([np.interp(np.log(g), np.log(x), y) for x, y in cs])
        m = Ys.mean(0)
        ax.fill_between(g, Ys.min(0), Ys.max(0), color=COL[M], alpha=0.18, lw=0)
        ax.plot(g, m, color=COL[M], lw=2, label=f"{M} per class", zorder=3)
        j = m.argmax(); ax.plot(g[j], m[j], "o", ms=6, color=COL[M], mec=BG, mew=1.2, zorder=4)
        summary.setdefault(M, {})[unit] = g[j]
    ax.set_xscale("log"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
axes[0].set_xlim(0.15, 8); axes[1].set_xlim(0.1, 6)
for ax in axes:
    ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
axes[0].set_xlabel("Onset (fine windows)"); axes[1].set_xlabel("Onset (half-gaps)")
axes[0].set_ylabel("Share of new images")
axes[0].set_title("Fine-window units", fontsize=10.5, color=INK, loc="left")
axes[1].set_title("Half-gap units", fontsize=10.5, color=INK, loc="left")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=2.0, rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(HERE, "out", "fig_hierM_collapse.png"), dpi=220)
for M, v in summary.items():
    print(f"{M:4d} per class: seed-mean peak at {v['fw']:.2f} fine windows, {v['h']:.2f} half-gaps")
