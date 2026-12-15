"""Class changes at the interpolation peak against the class window in half-gaps.

out/fig_classwin.png  One point per configuration, kappa = 0.5, onsets below 3 fine windows (C24), peak = the onset
                      with the most new images on the grid. Damage = class change only (L_flip; R1's rescoring for the
                      FashionMNIST sets saved before L_flip existed; the stored L only for the hierarchy runs at
                      ratio 1.5 and above made before L_flip existed, where L at the peak is 0.004 or less).
  Gaussian hierarchies  out/hierL*_b2M*_ratio*_d32_s*.json with the dense band, seed mean per (levels, M, ratio)
  FashionMNIST          out/fmnist_cond_*_d17[_sN].json, seed mean per class set and reference size
  MNIST                 out/fmnist_cond_mnist_*_d17.json, if present
Prints the points and the rank correlation.
"""
import glob, json, os, re, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
INK, INK2, GRID, AXIS, BG = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#fdfcf7"
SER = {"Gaussian hierarchies": ("#257de0", "o"), "FashionMNIST": ("#f47230", "D"), "MNIST": ("#00b894", "s")}  # categorical slots 1-3
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
r1 = json.load(open(os.path.join(OUT, "r1_conf.json"))) if os.path.exists(os.path.join(OUT, "r1_conf.json")) else {}


def at_peak(d, tag):
    """(class window in half-gaps, class changes at the peak, flips-only source)"""
    wf, wc, h = d["windows"]["fine"], d["windows"]["class"], d["scales"]["h_fine"]
    rows = sorted((r for r in d["rows"] if r["kappa"] == 0.5 and r["r0"] < 3 * wf), key=lambda r: r["r0"])
    if "L_flip" in rows[0]:
        j = int(np.argmax([r["I_flip"] for r in rows])); return wc / h, rows[j]["L_flip"], "L_flip"
    if tag in r1:
        return wc / h, r1[tag]["sets"]["clf0_k0.5_cNone"]["L_peak"], "r1"
    j = int(np.argmax([r["I"] for r in rows])); return wc / h, rows[j]["L"], "L"


groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(OUT, "hierL*_b2M*_ratio*_d32_s*.json"))):
    if re.search(r"_s\d+_", os.path.basename(f)): continue                  # skip _k4 and _n4096 variants
    d = json.load(open(f))
    if not d.get("dense"): continue
    groups[("Gaussian hierarchies", f"L{d['L']} M{d['M']} r{d['ratio']:g}")].append(at_peak(d, None))
for f in sorted(glob.glob(os.path.join(OUT, "fmnist_cond_*_d17*.json"))):
    tag = os.path.basename(f)[len("fmnist_cond_"):-len(".json")]
    if tag.endswith(("_k", "_cL")): continue                                 # kappa variants; rescoring by the 15-epoch classifier
    base = re.sub(r"_s\d+$", "", tag)
    ser = "MNIST" if base.startswith("mnist") else "FashionMNIST"
    groups[(ser, base)].append(at_peak(json.load(open(f)), tag))

pts = {s: [] for s in SER}
for (ser, name), v in sorted(groups.items()):
    v = np.array([(a, b) for a, b, _ in v]); pts[ser].append((v[:, 0].mean(), v[:, 1].mean(), name, len(v)))

fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.axhline(0.1, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(9.5, 0.104, "10% limit", color=INK2, fontsize=8.5, ha="right", va="bottom")
for ser, (col, mk) in SER.items():
    if not pts[ser]: continue
    p = np.array([(a, b) for a, b, _, _ in pts[ser]])
    ax.scatter(p[:, 0], p[:, 1], s=34 if mk != "D" else 28, marker=mk, color=col, edgecolor=BG, linewidth=1.0, zorder=3,
               label=f"{ser} ({len(p)})")
ax.set_xscale("log"); ax.set_xlim(0.55, 10); ax.set_ylim(-0.005, 0.2)
ax.set_xticks([0.6, 1, 2, 4, 8]); ax.set_xticklabels(["0.6", "1", "2", "4", "8"])
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("Class window (half-gaps)"); ax.set_ylabel("Class changes at the peak")
ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK2, bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_classwin.png"), dpi=220)

allp = [(a, b) for s in pts for a, b, _, _ in pts[s]]
for s in SER:
    for a, b, name, n in sorted(pts[s]):
        print(f"{s:<21} {name:<22} n={n}  class window {a:5.2f} h  changes at the peak {b:.3f}")
a = np.array(allp)
print("rank correlation, all points:", round(spearmanr(a[:, 0], a[:, 1]).statistic, 3), " points:", len(a))
