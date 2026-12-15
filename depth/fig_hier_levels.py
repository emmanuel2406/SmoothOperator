"""Figure for the hierarchy slide.

out/fig_hier_levels.png  One Gaussian hierarchy in 32 dimensions (2 groups x 2 classes x 128 points, gaps 1 : 3 : 9,
                         kappa = 0.5) from out/hier_G2C2_ratio3_d32.json. x is the onset in fine windows; the run's
                         full-noise onset (816 fine windows) is left out. Left: share of new images (I). Right: share
                         that changed class (L) and share that changed group (L_group). Dashed lines mark the measured
                         fine, class and group windows.
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})

run = json.load(open(os.path.join(HERE, "out", "hier_G2C2_ratio3_d32.json")))
w = run["windows"]
rows = sorted((r for r in run["rows"] if r["kappa"] == 0.5 and r["r0"] / w["fine"] < 60), key=lambda r: r["r0"])
x = [r["r0"] / w["fine"] for r in rows]
WIN = [("fine", 1.0, "right"), ("class", w["class"] / w["fine"], "right"), ("group", w["group"] / w["fine"], "left")]

fig, (axI, axL) = plt.subplots(1, 2, figsize=(9.0, 3.3), sharex=True)
ticks = [0.25, 1, 4, 16, 50]
for a, top in ((axI, 0.95), (axL, 0.10)):
    a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{t:g}" for t in ticks]); a.minorticks_off()
    a.set_xlim(0.14, 62); a.set_ylim(-top * 0.02, top)
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    a.set_xlabel("Onset (fine windows)")
    for name, xv, side in WIN:
        a.axvline(xv, color=INK2, lw=1, ls="--", zorder=1)
        a.text(xv * (0.95 if side == "right" else 1.06), top * 0.985, f"{name}\nwindow", color=INK2, fontsize=8.5,
               ha=side, va="top", linespacing=1.1)

def line(a, key, color, marker, label):
    a.plot(x, [r[key] for r in rows], color=color, lw=1.8, marker=marker, ms=6, mec=BG, mew=1.1, zorder=3, label=label)

# left: new images
line(axI, "I", BLUE, "o", "new images")
ipk = max(range(len(rows)), key=lambda i: rows[i]["I"])
axI.text(x[ipk] * 1.45, rows[ipk]["I"] + 0.02, f"peak {rows[ipk]['I']:.2f}", color=INK, fontsize=8.5, ha="left", va="bottom")
axI.set_ylabel("Share of samples"); axI.set_title("New images", fontsize=10.5, color=INK, loc="left")

# right: damage at the two coarser levels
line(axL, "L_group", AQUA, "^", "group")
line(axL, "L", ORANGE, "s", "class")
axL.text(4.3, 0.041, "class", color=INK, fontsize=8.5, ha="right", va="bottom")
axL.text(19, 0.014, "group", color=INK, fontsize=8.5, ha="center", va="bottom")
axL.set_ylabel("Share of samples"); axL.set_title("Class and group changes", fontsize=10.5, color=INK, loc="left")
h, l = axL.get_legend_handles_labels()
axL.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(0.0, 0.25), frameon=False, fontsize=8.5, labelcolor=INK2)

fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(HERE, "out", "fig_hier_levels.png"), dpi=220)
print("windows (fine units): class %.1f group %.1f; peak I %.3f at %.2f; max class %.3f, max group %.3f" % (
    w["class"] / w["fine"], w["group"] / w["fine"], rows[ipk]["I"], x[ipk], max(r["L"] for r in rows), max(r["L_group"] for r in rows)))
