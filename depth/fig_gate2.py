"""Figures for Gate 2 from the Phase 2 condition files (out/fmnist_cond_*.json, out/hier_*.json).

  out/gate2_windows.png      windows predicted from distances against measured windows, every condition and level
  out/gate2_best_onset.png   onset of the interpolation peak of each class against that class's own fine window
Also prints the fits quoted in the notes and writes out/gate2_points.json.
"""
import glob, json, math, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
# The paper's inputs (Fig. 13): 11 FashionMNIST class subsets (42 classes) and 20 Gaussian hierarchies (160 classes).
# Listed by name because out/ also holds later runs (MNIST, KMNIST, all-10, other dimensions) that the paper does not use.
FMNIST_TAGS = ("s2c2_full", "s2c2_n100", "s2c2_n300", "s2c2_n1000", "s2c2_n3000",
               "boots_tops", "bag_dress", "knit_shoes", "tops_legs", "shoes3", "tops3")
HIER_TAGS = ([f"G2C{c}_ratio{r}_d32" for c in (2, 4, 8) for r in ("1.5", "2", "3", "5")]
             + [f"G2C4_ratio{r}_d16" for r in ("1.5", "2", "3", "5")] + [f"spread{s}" for s in (1, 2, 4, 8)])
files = sorted([os.path.join(HERE, "out", f"fmnist_cond_{t}.json") for t in FMNIST_TAGS]
               + [os.path.join(HERE, "out", f"hier_{t}.json") for t in HIER_TAGS])


def peak(r, v):
    """onset of the maximum of v over log r, refined by a parabola through the top point and its neighbours"""
    r, v = np.asarray(r, float), np.asarray(v, float); ok = ~np.isnan(v); r, v = r[ok], v[ok]
    j = int(v.argmax())
    if j == 0 or j == len(v) - 1: return float(r[j]), float(v[j])
    x = np.log(r[j - 1:j + 2]); c = np.polyfit(x, v[j - 1:j + 2], 2)
    if c[0] >= 0: return float(r[j]), float(v[j])
    xs = float(np.clip(-c[1] / (2 * c[0]), x[0], x[2]))
    return math.exp(xs), float(np.polyval(c, xs))


win, cls, cond = [], [], []
for fn in files:
    s = json.load(open(fn)); fam = "FashionMNIST" if s["tag"].startswith("fmnist") else "Gaussian hierarchy"
    w, wp = s["windows"], s["windows_pred"]
    for lvl in ("fine", "class", "group"):
        if w.get(lvl) and wp.get(lvl): win.append(dict(tag=s["tag"], family=fam, level=lvl, measured=w[lvl], law=wp[lvl]))
    for kp in s["kappas"]:
        rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        r0 = [r["r0"] for r in rr]
        pk, Ipk = peak(r0, [r["I"] for r in rr]); pe, _ = peak(r0, [r["I_event"] for r in rr])
        b = s["best"][f"{kp:g}"]
        cond.append(dict(tag=s["tag"], family=fam, kappa=kp, w_fine=w["fine"], w_class=w["class"], peak=pk, I_peak=Ipk, peak_event=pe,
                         r_best=b["measured"]["r0"], r_best_event=b["events"]["r0"], r_L=b["measured"]["r_L"], r_L_event=b["events"]["r_L"],
                         I_best=b["measured"]["I"], I_best_event=b["events"]["I"], h_fine=s["scales"]["h_fine"], N=s["N_ref"]))
        for c in s["classes"]:
            pc, Ic = peak(r0, [r[f"I_{c}"] for r in rr])
            cls.append(dict(tag=s["tag"], family=fam, kappa=kp, cls=c, w_fine=w.get(f"fine_{c}"), law_fine=wp.get(f"fine_{c}"), peak=pc, I_peak=Ic))
json.dump(dict(windows=win, classes=cls, conditions=cond), open(os.path.join(HERE, "out", "gate2_points.json"), "w"), indent=1)


def fit(x, y, name):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    if len(x) < 3: print(f"  {name}: {len(x)} points"); return
    sl, ic = np.polyfit(x, y, 1); rat = np.exp(y - x)
    print(f"  {name}: {len(x)} points, slope {sl:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.3f}, ratio median {np.median(rat):.2f}, range {rat.min():.2f} to {rat.max():.2f}, "
          f"x range {math.exp(x.min()):.2f} to {math.exp(x.max()):.2f}")


print("Windows, measured against the law")
for fam in ("FashionMNIST", "Gaussian hierarchy"):
    for lvl in ("fine", "class", "group"):
        q = [p for p in win if p["family"] == fam and p["level"] == lvl]
        if q: fit([p["law"] for p in q], [p["measured"] for p in q], f"{fam} {lvl}")
fit([p["law"] for p in win], [p["measured"] for p in win], "all")
q = [p for p in cls if p["w_fine"] and p["law_fine"]]
fit([p["law_fine"] for p in q if p["kappa"] == q[0]["kappa"]], [p["w_fine"] for p in q if p["kappa"] == q[0]["kappa"]], "per-class fine window")
for kp in sorted({p["kappa"] for p in cls}):
    print(f"Peak onset per class against the class's own fine window, kappa {kp:g}")
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        q = [p for p in cls if p["family"] == fam and p["kappa"] == kp and p["w_fine"]]
        if q: fit([p["w_fine"] for p in q], [p["peak"] for p in q], fam)
    q = [p for p in cls if p["kappa"] == kp and p["w_fine"]]
    fit([p["w_fine"] for p in q], [p["peak"] for p in q], "both")
    print(f"Per condition, kappa {kp:g}")
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        q = [p for p in cond if p["family"] == fam and p["kappa"] == kp]
        if not q: continue
        fit([p["w_fine"] for p in q], [p["peak"] for p in q], f"{fam}: I peak against fine window")
        fit([p["peak_event"] for p in q], [p["peak"] for p in q], f"{fam}: I peak against the exact solution's I peak")
        q2 = [p for p in q if p["r_best"] and p["r_best_event"]]
        fit([p["r_best_event"] for p in q2], [p["r_best"] for p in q2], f"{fam}: best onset against the exact solution's best onset")
        q3 = [p for p in q if p["r_L"] and p["r_L_event"]]
        if q3: fit([p["r_L_event"] for p in q3], [p["r_L"] for p in q3], f"{fam}: L = 0.1 onset against the exact solution's")
        if q3: fit([p["w_class"] for p in q3], [p["r_L"] for p in q3], f"{fam}: L = 0.1 onset against class window")


def style(a, lo, hi):
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect("equal")
    a.grid(color=GRID, lw=1); a.set_axisbelow(True); a.minorticks_off()
    t = [v for v in (0.1, 0.3, 1, 3, 10, 30, 100) if lo <= v <= hi]
    a.set_xticks(t); a.set_yticks(t); a.set_xticklabels([f"{v:g}" for v in t]); a.set_yticklabels([f"{v:g}" for v in t])
    a.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)


# figure: windows from distances
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.9))
for a, fam in zip(ax, ("FashionMNIST", "Gaussian hierarchy")):
    q = [p for p in win if p["family"] == fam]
    if not q: continue
    vals = [p["law"] for p in q] + [p["measured"] for p in q]; lo, hi = min(vals) / 1.5, max(vals) * 1.5
    style(a, lo, hi)
    for lvl, col in (("fine", BLUE), ("class", ORANGE), ("group", AQUA)):
        qq = [p for p in q if p["level"] == lvl]
        a.scatter([p["law"] for p in qq], [p["measured"] for p in qq], s=42, color=col, edgecolors="white", linewidths=1.2, zorder=3, label=lvl.capitalize() + " window")
    n = len({p["tag"] for p in q})
    a.set_title(f"{fam}, {n} training sets", color=INK, fontsize=10, loc="left")
    a.set_xlabel("Window from distances alone"); a.text(hi / 1.15, hi / 1.5, "equal", color=INK2, fontsize=8, ha="right", va="top", rotation=45)
ax[0].set_ylabel("Measured window")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=3, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.0, 0.945))
fig.suptitle("Critical windows predicted from pairwise distances", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
out = os.path.join(HERE, "out", "gate2_windows.png"); fig.savefig(out, dpi=170, facecolor="white"); print(out)

# figure: per-class peak onset against the class's own fine window
kps = sorted({p["kappa"] for p in cls})
fig, ax = plt.subplots(1, len(kps), figsize=(4.8 * len(kps), 4.9), squeeze=False)
q_all = [p for p in cls if p["w_fine"]]
vals = [p["w_fine"] for p in q_all] + [p["peak"] for p in q_all]; lo, hi = min(vals) / 1.5, max(vals) * 1.5
for a, kp in zip(ax[0], kps):
    style(a, lo, hi)
    for fam, col in (("Gaussian hierarchy", BLUE), ("FashionMNIST", ORANGE)):
        qq = [p for p in q_all if p["family"] == fam and p["kappa"] == kp]
        if qq: a.scatter([p["w_fine"] for p in qq], [p["peak"] for p in qq], s=30, color=col, edgecolors="white", linewidths=0.9, zorder=3, label=fam, alpha=0.95)
    a.set_title(f"κ = {kp:g}", color=INK, fontsize=10, loc="left"); a.set_xlabel("Fine window of the class")
    a.text(hi / 1.15, hi / 1.5, "equal", color=INK2, fontsize=8, ha="right", va="top", rotation=45)
ax[0, 0].set_ylabel("Onset with the most interpolation")
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.0, 0.945))
fig.suptitle("The interpolation peak of a class follows the class's own fine window", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.03, 1, 0.9))
out = os.path.join(HERE, "out", "gate2_best_onset.png"); fig.savefig(out, dpi=170, facecolor="white"); print(out)
