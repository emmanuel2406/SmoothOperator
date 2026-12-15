"""Four-level variant of the hierarchy slide's figure.

out/fig_hier4_levels.png  Four-level Gaussian hierarchies in 32 dimensions (2 supergroups x 2 groups x 2 classes x 128
                          points, gaps 1 : 3 : 9 : 27, kappa = 0.5) from out/hier4_S2G2C2M128_ratio3_d32_s{0,1,2}.json.
                          Lines are the mean over the 3 seeds at each grid point; the band is the min to max. x is the
                          onset in fine windows; the full-noise onset is left out. Left: share of new images (I).
                          Right: share that changed class (L), group (L_group) and supergroup (L_super). Dashed lines
                          mark the seed-mean measured windows.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})

runs = [json.load(open(os.path.join(HERE, "out", f"hier4_S2G2C2M128_ratio3_d32_s{s}.json"))) for s in (0, 1, 2)]
per = []
for run in runs:
    wf = run["windows"]["fine"]
    rows = sorted((r for r in run["rows"] if r["kappa"] == 0.5), key=lambda r: r["r0"])
    per.append({"x": np.array([r["r0"] / wf for r in rows]),
                **{k: np.array([r[k] for r in rows]) for k in ("I", "L", "L_group", "L_super")}})
keep = np.mean([p["x"] for p in per], axis=0) < 200
x = np.mean([p["x"] for p in per], axis=0)[keep]
stat = {k: np.array([p[k][keep] for p in per]) for k in ("I", "L", "L_group", "L_super")}
win = {k: np.mean([run["windows"][k] / run["windows"]["fine"] for run in runs]) for k in ("class", "group", "super")}
WIN = [("fine", 1.0, "right", 0.985), ("class", win["class"], "right", 0.985), ("group", win["group"], "center", 0.84),
       ("super", win["super"], "left", 0.985)]

# the right panel runs on to 420 to leave room for end labels; widths keep one inch per decade in both panels
fig, (axI, axL) = plt.subplots(1, 2, figsize=(9.0, 3.3),
                               gridspec_kw={"width_ratios": [np.log10(125 / 0.14), np.log10(420 / 0.14)]})
ticks = [0.25, 1, 4, 16, 64]
for a, top, right in ((axI, 0.95, 125), (axL, 0.10, 420)):
    a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{t:g}" for t in ticks]); a.minorticks_off()
    a.set_xlim(0.14, right); a.set_ylim(-top * 0.02, top)
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    a.set_xlabel("Onset (fine windows)")
    for name, xv, side, yf in WIN:
        a.axvline(xv, color=INK2, lw=1, ls="--", zorder=1)
        a.text(xv * {"right": 0.95, "left": 1.06, "center": 1.0}[side], top * yf, f"{name}\nwindow", color=INK2, fontsize=8.5,
               ha=side, va="top", linespacing=1.1, zorder=4,
               bbox=dict(facecolor=BG, edgecolor="none", pad=1.0) if side == "center" else None)

def line(a, key, color, marker, label):
    v = stat[key]
    a.fill_between(x, v.min(0), v.max(0), color=color, alpha=0.18, lw=0, zorder=2)
    a.plot(x, v.mean(0), color=color, lw=1.8, marker=marker, ms=5.5, mec=BG, mew=1.1, zorder=3, label=label)

line(axI, "I", BLUE, "o", "new images")
mI = stat["I"].mean(0); ipk = int(np.argmax(mI))
axI.text(x[ipk] * 1.6, mI[ipk] - 0.04, f"peak {mI[ipk]:.2f}", color=INK, fontsize=8.5, ha="left", va="bottom")
axI.set_ylabel("Share of samples"); axI.set_title("New images", fontsize=10.5, color=INK, loc="left")

line(axL, "L_super", YELLOW, "D", "supergroup")
line(axL, "L_group", AQUA, "^", "group")
line(axL, "L", ORANGE, "s", "class")
for key in ("L", "L_group", "L_super"):
    axL.text(x[-1] * 1.18, stat[key].mean(0)[-1], {"L": "class", "L_group": "group", "L_super": "supergroup"}[key],
             color=INK, fontsize=8.5, ha="left", va="center")
axL.set_ylabel("Share of samples"); axL.set_title("Class, group and supergroup changes", fontsize=10.5, color=INK,
                                                  loc="left")
h, l = axL.get_legend_handles_labels()
axL.legend(h[::-1], l[::-1], loc="center left", bbox_to_anchor=(0.0, 0.42), frameon=True, facecolor=BG, edgecolor="none",
           framealpha=1, fontsize=8.5, labelcolor=INK2).set_zorder(5)

fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(HERE, "out", "fig_hier4_levels.png"), dpi=220)
print("windows (fine units): class %.1f group %.1f super %.1f; peak I %.3f at %.2f (seeds %s)" % (
    win["class"], win["group"], win["super"], mI[ipk], x[ipk], np.round(stat["I"].max(1), 3)))
print("max (seed mean) class %.3f group %.3f super %.3f" % tuple(stat[k].mean(0).max() for k in ("L", "L_group", "L_super")))
