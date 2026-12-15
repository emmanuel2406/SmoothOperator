"""Figure for the 'A close to a' slide.

out/fig_close_scales.png  Gaussian hierarchies in 32 dimensions (2 groups of 2 or 8 classes, kappa = 0.5) from
                          out/t5_select.json. x is the typical distance between classes over the typical distance
                          within a class, sqrt(1 + R^2) for separation ratio R. Left: class damage L at the
                          interpolation peak. Right: interpolation I at the peak and the best I with L <= 0.1.
"""
import json, math, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
SERIES = {2: dict(color="#257de0", marker="o", name="2 classes"), 8: dict(color="#f47230", marker="s", name="8 classes")}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})

cells = [c for c in json.load(open(os.path.join(HERE, "out", "t5_select.json"))) if c["kappa"] == 0.5]
data = {}
for C in SERIES:
    cc = sorted((c for c in cells if c["C"] == C), key=lambda c: c["ratio"])
    data[C] = dict(x=[math.sqrt(1 + c["ratio"] ** 2) for c in cc], L=[c["L_peak"] for c in cc],
                   I=[c["I_peak"] for c in cc], best=[c["best_I"] for c in cc])

fig, (axL, axI) = plt.subplots(1, 2, figsize=(9.0, 3.4), sharex=True)
ticks = [1.1, 1.5, 2, 3, 5]
for a in (axL, axI):
    a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{t:g}" for t in ticks]); a.minorticks_off()
    a.set_xlim(1.07, 5.6); a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    a.set_xlabel("Distance between classes / distance within a class")

# left: class damage at the interpolation peak
axL.axhline(0.1, color=INK2, lw=1, ls="--", zorder=1)
axL.text(5.5, 0.104, "damage limit 0.1", color=INK2, fontsize=8.5, ha="right", va="bottom")
for C, st in SERIES.items():
    d = data[C]
    axL.plot(d["x"], d["L"], color=st["color"], lw=1.8, marker=st["marker"], ms=6.5, mec=BG, mew=1.2, zorder=3, label=st["name"])
axL.text(1.14, 0.212, "2 classes", color=INK, fontsize=8.5, ha="left", va="bottom")
axL.text(1.47, 0.074, "8 classes", color=INK, fontsize=8.5, ha="left", va="bottom")
axL.set_ylim(0, 0.23); axL.set_ylabel("Class damage L at the peak")
axL.set_title("Class damage at the interpolation peak", loc="left", color=INK, fontsize=10)

# right: new images at the peak and under the limit
for C, st in SERIES.items():
    d = data[C]
    axI.plot(d["x"], d["best"], color=st["color"], lw=1.8, marker=st["marker"], ms=6.5, mec=BG, mew=1.2, zorder=3)
    axI.plot(d["x"], d["I"], ls="none", marker=st["marker"], ms=7.5, mfc="none", mec=st["color"], mew=1.3, zorder=4)
axI.text(5.4, data[2]["best"][-1] + 0.012, "2 classes", color=INK, fontsize=8.5, ha="right", va="bottom")
axI.text(5.4, data[8]["best"][-1] - 0.014, "8 classes", color=INK, fontsize=8.5, ha="right", va="top")
h_best = axI.plot([], [], color=INK2, lw=1.8, marker="o", ms=6.5, mec=BG, mew=1.2)[0]
h_peak = axI.plot([], [], ls="none", marker="o", ms=7.5, mfc="none", mec=INK2, mew=1.3)[0]
axI.legend([h_peak, h_best], ["most new images, no limit", "best with L ≤ 0.1"], loc="lower right",
           bbox_to_anchor=(1.0, 0.16), frameon=False, fontsize=8.5, labelcolor=INK2)
axI.set_ylim(0.45, 0.88); axI.set_ylabel("Interpolation I")
axI.set_title("New images", loc="left", color=INK, fontsize=10)

fig.tight_layout(w_pad=2.5)
out = os.path.join(HERE, "out", "fig_close_scales.png")
fig.savefig(out, dpi=200); plt.close(fig)
print("wrote", out)
for C in SERIES:
    d = data[C]
    print(C, "classes:", ", ".join(f"{x:.2f}: L {l:.3f}, I {i:.3f}, best {b:.3f}" for x, l, i, b in zip(d["x"], d["L"], d["I"], d["best"])))
