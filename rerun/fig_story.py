"""Two figures for STORY.md.

out/fig_story_e2.png      slide 2. The team's E2 hierarchy (EXPERIMENTS.md section 2.3, kappa = 0.5): share of samples ending in
                          the central half of the fine gap and of the coarse gap, against the onset in fine half-gaps.
out/fig_story_blends.png  slide 11. S-PL blends of a FashionMNIST photo with its nearest same-class neighbour in a reference
                          set of 3,000 per class, the pairing of T9, at blend weights 0.75, 0.5 and 0.25.
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- slide 2
tau0 = np.array([0.042, 0.148, 0.277, 0.519, 0.973, 1.824, 3.418, 6.404])
fine = np.array([0.005, 0.068, 0.116, 0.148, 0.125, 0.076, 0.015, 0.000])
coarse = np.array([0.000, 0.000, 0.001, 0.011, 0.041, 0.090, 0.136, 0.141])
x = np.sqrt(tau0)  # the fine half-gap is 1, so this is the onset in fine half-gaps

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.axvspan(0.7, 0.9, color=GRID, lw=0, zorder=0)
ax.text(0.8, 0.163, "peak onset", color=INK2, ha="center", va="bottom", fontsize=8)
ax.plot(x, fine, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=1.5, label="fine gap (half-width 1)", zorder=3)
ax.plot(x, coarse, color=ORANGE, lw=2, marker="s", ms=8, mec="white", mew=1.5, label="coarse gap (half-width 3)", zorder=3)
ax.text(x[1] * 0.93, fine[1] + 0.006, "fine gap", color=INK, fontsize=8, ha="right", va="bottom")
ax.text(x[-2] * 0.93, coarse[-2] + 0.004, "coarse gap", color=INK, fontsize=8, ha="right", va="bottom")
ax.set_xscale("log")
ax.set_xticks([0.25, 0.5, 1, 2])
ax.set_xticklabels(["0.25", "0.5", "1", "2"])
ax.set_xlabel("Onset (fine half-gaps)")
ax.set_ylabel("Share ending mid-gap")
ax.set_ylim(0, 0.175)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Filling the fine gap without the coarse gap, κ = 0.5", loc="left", color=INK, fontsize=10)
ax.legend(frameon=False, loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "out", "fig_story_e2.png"), dpi=200)
plt.close(fig)
print("wrote out/fig_story_e2.png")

if __name__ == "__main__" and "e2" in sys.argv[1:]: sys.exit(0)
# ---------------------------------------------------------------- slide 11
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import torch
import data as fm

names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat")
xs, ys = fm.load_subset(class_idx, "train")
xs, ys = xs.numpy(), ys.numpy()
rng = np.random.default_rng(3)
lams = [1.0, 0.75, 0.5, 0.25, 0.0]
heads = ["Photo A", "75% A", "50% A", "25% A", "Photo B"]

fig, axs = plt.subplots(len(names), len(lams), figsize=(6.0, 5.2))
for row, (name, c) in enumerate(zip(names, range(len(names)))):
    idx = np.nonzero(ys == c)[0]
    ref = rng.choice(idx, size=3000, replace=False)
    R = xs[ref].reshape(len(ref), -1)
    i = rng.integers(len(ref))
    d = ((R - R[i]) ** 2).sum(1)
    d[i] = np.inf
    j = int(np.argmin(d))
    A, B = xs[ref[i]][0], xs[ref[j]][0]
    for col, lam in enumerate(lams):
        a = axs[row, col]
        a.imshow(lam * A + (1 - lam) * B, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if row == 0:
            a.set_title(heads[col], color=INK, fontsize=9)
        if col == 0:
            a.set_ylabel(name, color=INK, fontsize=9, rotation=0, ha="right", va="center")
fig.suptitle("S-PL blends of nearest same-class neighbours", x=0.02, ha="left", color=INK, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(HERE, "out", "fig_story_blends.png"), dpi=200)
plt.close(fig)
print("wrote out/fig_story_blends.png")
