"""Deeper hierarchies: does the interpolation peak move, and how much does each level change, at 4, 6 and 10 levels?

out/fig_hierL_depth.png  Binary Gaussian hierarchies in 32 dimensions, 128 points per class, gap ratio 3, kappa = 0.5.
                         4 levels: out/hier4_S2G2C2M128_ratio3_d32_s{0,1,2}.json; 6 and 10 levels:
                         out/hierL{6,10}_b2M128_ratio3_d32_s*.json (whatever seeds exist).
                         Left: share of new images against the onset in fine windows, seed mean (band = seed range),
                         full-noise onset left out. Right: for each level above the points, the largest share of samples
                         that changed that level (seed mean at each onset, maximum over onsets, full noise left out).
"""
import glob, json, os, re
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
COL = {4: "#257de0", 6: "#f47230", 10: "#00b894"}
MRK = {4: "o", 6: "s", 10: "^"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})


def load(depth):
    # _s[0-9].json: the paper's three base seeds per depth (later runs such as *_s0_n4096.json are left out)
    pat = "hier4_S2G2C2M128_ratio3_d32_s[0-9].json" if depth == 4 else f"hierL{depth}_b2M128_ratio3_d32_s[0-9].json"
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "out", pat)))]
    keys = ["L", "L_group", "L_super"] if depth == 4 else ["L"] + [f"L_{nm}" for nm in runs[0]["level_names"]] if runs else []
    wk = ["class", "group", "super"] if depth == 4 else ["class"] + (runs[0]["level_names"] if runs else [])
    per = []
    for run in runs:
        wf = run["windows"]["fine"]; smax = max(run["r0s"])
        rows = sorted((r for r in run["rows"] if r["kappa"] == 0.5 and r["r0"] < smax), key=lambda r: r["r0"])
        per.append(dict(x=np.array([r["r0"] / wf for r in rows]), I=np.array([r["I"] for r in rows]),
                        Lv=np.array([[r[k] for k in keys] for r in rows]),
                        win=np.array([run["windows"][k] / wf if run["windows"].get(k) else np.nan for k in wk])))
    return per


data = {dp: load(dp) for dp in (4, 6, 10)}
data = {dp: v for dp, v in data.items() if v}

fig, (axI, axL) = plt.subplots(1, 2, figsize=(9.0, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
ticks = [0.25, 1, 4, 16, 64]
axI.set_xscale("log"); axI.set_xticks(ticks); axI.set_xticklabels([f"{t:g}" for t in ticks]); axI.minorticks_off()
axI.set_xlim(0.14, 125); axI.set_ylim(-0.02, 0.95)
axI.axvline(1.0, color=INK2, lw=1, ls="--", zorder=1)
axI.text(0.95, 0.93, "fine\nwindow", color=INK2, fontsize=8.5, ha="right", va="top", linespacing=1.1)
summary = {}
for dp, per in data.items():
    n = min(len(p["x"]) for p in per)
    x = np.mean([p["x"][:n] for p in per], 0); I = np.array([p["I"][:n] for p in per])
    keep = x < 125
    if len(per) > 1:
        axI.fill_between(x[keep], I.min(0)[keep], I.max(0)[keep], color=COL[dp], alpha=0.18, lw=0, zorder=2)
    axI.plot(x[keep], I.mean(0)[keep], color=COL[dp], lw=1.8, marker=MRK[dp], ms=4.5, mec=BG, mew=1.0, zorder=3,
             label=f"{dp} levels" + (f" ({len(per)} seeds)" if len(per) > 1 else " (1 seed)"))
    Lv = np.array([p["Lv"][:n] for p in per]).mean(0)                 # seed mean, [onset, level]
    pk = [float(p["x"][int(np.argmax(p["I"]))]) for p in per]
    summary[dp] = dict(peak=pk, Ipk=[float(p["I"].max()) for p in per], maxL=Lv.max(0),
                       win=np.nanmean([p["win"] for p in per], 0))
axI.grid(axis="y", color=GRID, lw=0.8); axI.set_axisbelow(True)
axI.set_xlabel("Onset (fine windows)"); axI.set_ylabel("Share of samples")
axI.set_title("New images", fontsize=10.5, color=INK, loc="left")
axI.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor="none", framealpha=1, fontsize=8.5, labelcolor=INK2)

for dp, s in summary.items():
    lv = np.arange(1, len(s["maxL"]) + 1)
    axL.plot(lv, s["maxL"], color=COL[dp], lw=1.8, marker=MRK[dp], ms=5.5, mec=BG, mew=1.0, zorder=3 + (dp == 10),
             label=f"{dp} levels")
mx = max(len(s["maxL"]) for s in summary.values())
names = ["class", "group", "super"] + [f"L{l}" for l in range(4, mx + 1)]
axL.set_xticks(np.arange(1, mx + 1)); axL.set_xticklabels(names[:mx], fontsize=8.5)
axL.set_xlim(0.6, mx + 0.4); axL.set_ylim(-0.002, 0.08)
axL.grid(axis="y", color=GRID, lw=0.8); axL.set_axisbelow(True)
axL.set_xlabel("Level above the training points"); axL.set_ylabel("Most samples changed")
axL.set_title("Changes by level", fontsize=10.5, color=INK, loc="left")
axL.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor="none", framealpha=1, fontsize=8.5, labelcolor=INK2)

fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(HERE, "out", "fig_hierL_depth.png"), dpi=220)
for dp, s in summary.items():
    print(f"{dp} levels: peak {np.round(s['peak'], 2)} fine windows, I {np.round(s['Ipk'], 3)}; "
          f"windows {np.round(s['win'], 1)}; most changed per level {np.round(s['maxL'], 3)}")
