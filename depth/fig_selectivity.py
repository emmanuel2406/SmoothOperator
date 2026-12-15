"""Figure 3: level selectivity. Onsets in units of the fine window against the class window in the same units.

Blue: onset of the interpolation peak. Orange: onset where coarse damage reaches 0.1 (triangle at the top edge: not
reached in the onset range). Grey diagonal: the class window. Circles: Gaussian hierarchies. Squares: FashionMNIST.
Reads out/gate2_points.json (fig_gate2.py).
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
P = [p for p in json.load(open(os.path.join(HERE, "out", "gate2_points.json")))["conditions"] if not p["tag"].startswith("hier_spread")]   # B4 runs mix two fine scales
import sys; sys.path.insert(0, HERE)
from fig_gate2_lib import peak
for c in (2, 8):                                                            # T5 runs below ratio 1.5 (kept out of Gate 2)
    for rt in ("0.5", "0.7", "0.85", "1.0", "1.1", "1.2", "1.3"):
        fn = os.path.join(HERE, "out", f"hier_G2C{c}_ratio{rt}_d32.json")
        if not os.path.exists(fn): continue
        s = json.load(open(fn)); w = s["windows"]
        for kp in s["kappas"]:
            rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
            P.append(dict(tag=s["tag"], family="Gaussian hierarchy", kappa=kp, w_fine=w["fine"], w_class=w["class"],
                          peak=peak([r["r0"] for r in rr], [r["I"] for r in rr])[0], r_L=s["best"][f"{kp:g}"]["measured"]["r_L"]))
LO, HI, TOP, XHI = 0.4, 90, 60, 40
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True)
for a, kp in zip(ax, (0.5, 1.0)):
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1, XHI); a.set_ylim(LO, HI); a.grid(color=GRID, lw=1); a.set_axisbelow(True); a.minorticks_off()
    t = [0.5, 1, 2, 5, 10, 20, 50]; a.set_yticks(t); a.set_yticklabels([f"{v:g}" for v in t]); tx = [1, 2, 5, 10, 20]; a.set_xticks(tx); a.set_xticklabels([f"{v:g}" for v in tx])
    a.plot([1, XHI], [1, XHI], color=AXIS, lw=1, zorder=1); a.text(XHI / 1.2, XHI / 1.75, "class window", color=INK2, fontsize=8, ha="right", va="top", rotation=45)
    a.axhline(TOP, color=AXIS, lw=1, ls=(0, (2, 2)), zorder=1)
    a.axvline(1.6, color=AXIS, lw=1, ls=(0, (2, 2)), zorder=1); a.text(1.63, LO * 1.12, "1.6", color=INK2, fontsize=8, ha="left", va="bottom")
    for fam, mk in (("Gaussian hierarchy", "o"), ("FashionMNIST", "s")):
        q = [p for p in P if p["family"] == fam and p["kappa"] == kp]
        x = np.array([p["w_class"] / p["w_fine"] for p in q])
        a.scatter(x, [p["peak"] / p["w_fine"] for p in q], marker=mk, s=46, color=BLUE, edgecolors="white", linewidths=1.2, zorder=3)
        yl = np.array([p["r_L"] / p["w_fine"] if p["r_L"] else np.nan for p in q]); ok = ~np.isnan(yl)
        a.scatter(x[ok], yl[ok], marker=mk, s=46, color=ORANGE, edgecolors="white", linewidths=1.2, zorder=3)
        a.scatter(x[~ok], np.full((~ok).sum(), TOP), marker="^", s=46, color=ORANGE, edgecolors="white", linewidths=1.2, zorder=3)
    a.set_title(f"κ = {kp:g}", color=INK, fontsize=10, loc="left"); a.set_xlabel("Class window / fine window")
ax[0].set_ylabel("Onset / fine window")
h = [Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=8, label="Interpolation peak"),
     Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", ms=8, label="Damage reaches 0.1"),
     Line2D([], [], marker="^", ls="", color=ORANGE, mec="white", ms=8, label="Damage stays below 0.1"),
     Line2D([], [], marker="o", ls="", color=INK2, mec="white", ms=7, label="Gaussian hierarchy"),
     Line2D([], [], marker="s", ls="", color=INK2, mec="white", ms=7, label="FashionMNIST")]
fig.legend(handles=h, loc="upper left", ncol=5, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.0, 0.945), handletextpad=0.3, columnspacing=1.4)
fig.suptitle("The interpolation peak stays at the fine window while the damage limit moves with the class window", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
out = os.path.join(HERE, "out", "fig3_selectivity.png"); fig.savefig(out, dpi=170, facecolor="white"); print(out)
for kp in (0.5, 1.0):
    q = [p for p in P if p["kappa"] == kp]
    pk = [p["peak"] / p["w_fine"] for p in q]; print(f"kappa {kp}: peak / fine {min(pk):.2f} to {max(pk):.2f}; damage limit reached in {sum(1 for p in q if p['r_L'])} of {len(q)}")
    for fam in ("Gaussian hierarchy", "FashionMNIST"):
        r = [p["r_L"] / p["w_class"] for p in q if p["family"] == fam and p["r_L"]]
        if r: print(f"   {fam}: damage limit / class window {min(r):.2f} to {max(r):.2f}, median {np.median(r):.2f}")
