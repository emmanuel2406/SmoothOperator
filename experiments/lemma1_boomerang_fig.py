"""Still image of the boomerang in the two-scale toy and how the box smoother stops its last stage.

Reads the trajectories recorded by lemma1_twoscale_gif.py (same seeds in every configuration) and plots the
denoiser's prediction D(x_t) against sigma. Unsmoothed, a particle goes through three stages:
  1. coarse commit       D moves from near 0 to its group centre +-A
  2. between the points  D sits at A, the midpoint of the fine pair (it interpolates the two points)
  3. fine commit         D leaves the midpoint for A - a or A + a
With the box smoother switched on at sigma <= onset, stage 3 is stopped for the particles that end in the bridge.

    .venv/bin/python experiments/lemma1_boomerang_fig.py                # kappa = 1/24, onset 5a, A/a = 10
    .venv/bin/python experiments/lemma1_boomerang_fig.py --cfg traj_k0.25_r5.pt

Writes <dir>/boomerang.png.
"""

import argparse
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--dir", default=os.path.join(ROOT, "experiments", "lemma1", "twoscale_box_A10"))
p.add_argument("--cfg", default="traj_k0.04167_r5.pt", help="smoothed configuration file in --dir")
p.add_argument("--out", default=None)
a_ = p.parse_args()

base = torch.load(os.path.join(a_.dir, "traj_base.pt"), weights_only=False)
cfg = torch.load(os.path.join(a_.dir, a_.cfg), weights_only=False)
ref = torch.load(os.path.join(a_.dir, "ref.pt"), weights_only=False)["x"][:, 0].numpy()
A, a = float(ref.max() - (ref.max() - ref[ref > 0].min()) / 2), float((ref.max() - ref[ref > 0].min()) / 2)
sig = np.asarray(base["sigmas"], dtype=float)[:-1]                       # D frames sit at sigma_0 .. sigma_{S-1}
Db = base["denoised"][:, :, 0].double().numpy()
Ds = cfg["denoised"][:, :, 0].double().numpy()
xb_end = base["latents"][-1, :, 0].double().numpy()
xs_end = cfg["latents"][-1, :, 0].double().numpy()
C = np.sign(xb_end)
onset, kappa = float(cfg["meta"]["onset"]), float(cfg["meta"]["kappa"])
bridge = np.abs(xs_end - C * A) < 0.95 * a                               # smoothed particle ends between the points
N = len(C)

# stage boundaries from the unsmoothed run: noise level by which half the particles have committed
coarse_c = np.abs(Db) > 0.9 * A
fine_c = np.abs(np.abs(Db - C * A) - a) < 0.1 * a                       # D within 0.1a of a fine point
s_coarse = sig[np.argmax(coarse_c.mean(1) >= 0.5)]
s_fine = sig[np.argmax(fine_c.mean(1) >= 0.5)]

# the highlighted particle: right group, ends deepest in the bridge with smoothing
right = np.nonzero(C > 0)[0]
hi = right[np.argmin(np.abs(xs_end[right] - A))]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c2c2c2"
GREY, GREY_L = "#8a8a8a", "#c9c9c9"
RED, RED_D = "#e8552d", "#b01c17"                                        # heat ramp (YlOrRd), as in the GIF
BANDS = ["#f4f6fb", "#fbf7ee", "#f7f1f1"]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.25], hspace=0.08,
                                                                                  wspace=0.06))
xl = (sig[0] * 1.08, 0.03)                                               # nothing moves below ~0.1a
stage_lab = ["1  coarse\ncommit", "2  between the\nfine points", "3  fine\ncommit"]
for col in range(2):
    smoothed = col == 1
    D = Ds if smoothed else Db
    for row in range(2):
        ax = axes[row, col]
        ax.set_xscale("log")
        ax.set_xlim(*xl)
        for (lo, hi_), c in zip([(xl[0], s_coarse), (s_coarse, s_fine), (s_fine, xl[1])], BANDS):
            ax.axvspan(hi_, lo, color=c, zorder=0, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        pts = ref if row == 0 else ref[ref > 0]
        for v in pts:
            ax.axhline(v, color=INK2, lw=0.8, ls=(0, (2, 2)), alpha=0.7, zorder=1)
        idx = np.arange(N) if row == 0 else right
        for i in idx:
            if i == hi:
                continue
            if smoothed:
                c, lw, ls = (RED, 1.0, "-") if bridge[i] else (GREY_L, 0.9, (0, (3, 2)))
            else:
                c, lw, ls = GREY, 0.9, "-"
            ax.plot(sig, D[:, i], color=c, lw=lw, ls=ls, alpha=0.85, zorder=2)
        ax.plot(sig, D[:, hi], color=RED_D if smoothed else INK, lw=2.4, zorder=4)
        ax.plot(xl[1], D[-1, hi], marker="o", ms=6, color=RED_D if smoothed else INK, mec="white", mew=1, zorder=5)
        if smoothed:
            ax.axvline(onset, color=INK, lw=1.0, ls="--", zorder=3)
        if row == 0:
            ax.set_ylim(-A - 1.6 * a, A + 4.6 * a)
            ax.set_yticks([-A - a, -A + a, 0, A - a, A + a])
            ax.set_yticklabels(["−A−a", "−A+a", "0", "A−a", "A+a"])
        else:
            ax.set_ylim(A - 1.45 * a, A + 1.45 * a)
            ax.set_yticks([A - a, A, A + a])
            ax.set_yticklabels(["A−a", "A (midpoint)", "A+a"])
            ax.set_xlabel("noise level σ  (time runs left to right)")
        if col == 1:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("D(x_t)" if row == 0 else "D(x_t), right group")
    # stage labels along the top of the upper panel
    ax = axes[0, col]
    centres = [np.sqrt(xl[0] * s_coarse), np.sqrt(s_coarse * s_fine), np.sqrt(s_fine * xl[1])]
    for j, (xc, lab) in enumerate(zip(centres, stage_lab)):
        txt = lab
        colr = INK
        if smoothed and j == 2:
            txt, colr = "3  fine commit\ninhibited", RED_D
        ax.text(xc, A + 4.45 * a, txt, ha="center", va="top", fontsize=9, color=colr,
                fontweight="bold" if smoothed and j == 2 else "normal")
    if smoothed:
        axes[1, 1].text(onset * 0.9, A + 1.4 * a, f"smoothing on\nσ ≤ {onset:g}a", ha="left", va="top", fontsize=8.5,
                        color=INK)

axes[0, 0].set_title("Unsmoothed (exact D): boomerang to a training point", loc="left", fontsize=11, color=INK)
k_lab = "1/24" if abs(kappa - 1 / 24) < 1e-9 else f"{kappa:g}"
axes[0, 1].set_title(f"Box smoother, κ = {k_lab}, onset {onset:g}a: stays between the points", loc="left",
                     fontsize=11, color=INK)
nb = int(bridge.sum())
axes[1, 1].text(0.99, 0.02, f"red: {nb} of {N} end between the points\ndashed grey: {N - nb} still commit",
                transform=axes[1, 1].transAxes, ha="right", va="bottom", fontsize=8.5, color=INK)
axes[1, 0].text(0.99, 0.02, f"all {N} end on a point", transform=axes[1, 0].transAxes, ha="right", va="bottom",
                fontsize=8.5, color=INK)
fig.suptitle(f"Two-scale data {{±A ± a}}, A/a = {A / a:g}: the same {N} pure-noise particles in both columns "
             f"(thick line: one particle followed in both)", fontsize=10, color=INK2, y=0.995)
out = a_.out or os.path.join(a_.dir, "boomerang.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print(f"wrote {out}  (stage edges: coarse {s_coarse:.2f}, fine {s_fine:.2f}; highlighted particle {hi}; "
      f"bridge {nb}/{N})")
