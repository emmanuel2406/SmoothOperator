"""Figure for toy_summary.tex: interpolation share against the onset, S-PL (closed form, Davin's T1) vs the box
smoother (simulated here from pure noise with experiments/lemma1_twoscale_gif.py's model).

    .venv/bin/python experiments/lemma1/toy_summary/make_figs.py   -> figs/spl_vs_box.png, figs/spl_vs_box.json
"""
import json, math, os, sys
import numpy as np, torch
from scipy.special import ndtr as Phi
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, ROOT)
from lemma1_twoscale_gif import four_points, box_smoother, sample  # noqa: E402
import FuzeViz as F  # noqa: E402

A, a, tau = 10.0, 1.0, 0.05
KAPPAS = [0.25, 0.5, 1.0]
ONSETS = np.geomspace(0.05, 5, 19)

def spl_I(r0, k):  # Davin T1: S-PL inside the pair, onset state = point + N(0, r0^2)
    if k * r0 >= a:
        return 0.0
    return float(Phi(-k - tau * (a / r0 - k)) - Phi(-(2 - tau) * a / r0 + k * (1 - tau)))

mu, D, logp = four_points(A, a)
sig = F.edm_sigmas(240, sigma_min=1e-3, sigma_max=3 * A)
g = torch.Generator().manual_seed(2)
x0 = torch.randn(4000, 1, generator=g) * 3 * A
base = sample(D, x0, sig, False)[0][:, 0]
C = torch.sign(base)
box = {}
for k in KAPPAS:
    box[k] = []
    for r in ONSETS:
        x = sample(box_smoother(D, logp, a, k, r * a), x0, sig, False)[0][:, 0]
        box[k].append(float(((x - C * A).abs() < (1 - tau) * a).double().mean()))
fine = np.geomspace(0.05, 5, 400)
spl = {k: [spl_I(r, k) for r in fine] for k in KAPPAS}
json.dump({"onsets": ONSETS.tolist(), "box": {str(k): v for k, v in box.items()},
           "spl_best": {str(k): [float(fine[int(np.argmax(spl[k]))]), float(max(spl[k]))] for k in KAPPAS}},
          open(os.path.join(HERE, "figs", "spl_vs_box.json"), "w"), indent=1)

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
heat = colormaps["YlOrRd"]
col = {0.25: heat(0.5), 0.5: heat(0.72), 1.0: heat(0.95)}
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for k in KAPPAS:
    ax.plot(fine, spl[k], color=col[k], lw=2)
    ax.plot(ONSETS, box[k], color=col[k], lw=1.4, ls=(0, (4, 2)), marker="o", ms=4.5, mec="white", mew=0.8)
    j = int(np.argmax(spl[k]))
    ax.plot(fine[j], spl[k][j], marker="v", color=col[k], ms=7, mec=INK, mew=0.6)
    ax.text(5.3, box[k][-1], f"κ = {k:g}", va="center", fontsize=9, color=INK)
ax.axvline(1.08, color=INK2, lw=0.9, ls=":")
ax.text(1.1, 0.585, "fine window 1.08a", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_xlim(0.045, 8); ax.set_ylim(0, 0.6)
ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "5"])
ax.minorticks_off(); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_xlabel("onset r₀ / a"); ax.set_ylabel("share ending between the fine pair")
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=INK2, lw=2, label="S-PL (Chen), closed form T1"),
                   Line2D([], [], color=INK2, lw=1.4, ls=(0, (4, 2)), marker="o", ms=4.5, mec="white",
                          label="box smoother w = a − κσ, simulated"),
                   Line2D([], [], ls="", marker="v", color=INK2, mec=INK, ms=7, label="S-PL best onset")],
          loc="upper left", fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figs", "spl_vs_box.png"), dpi=200)
print(json.dumps({str(k): [round(v, 3) for v in box[k]] for k in KAPPAS}))
print({k: (round(float(fine[int(np.argmax(spl[k]))]), 2), round(max(spl[k]), 3)) for k in KAPPAS})
