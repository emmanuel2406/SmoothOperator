"""Picture H12: how often each member of the cluster ends in between, as bars, for five size steps. Sparsest list
(1/64 of the patterns, 128 examples), nearest-pair blending at strength 0.5, onset 10.

Read as: the members are all to stay exact, and a bar is how often one of them is blended anyway. No member is
marked as meant to be kept or free to blend. The bars count a member that ends between its two values; a member
that ends sharp on its other value is not in them (the dashed line of out/figR5_purity_fullness.png).

Every number is read from out/purity_fullness_chart.json (purity_fullness_chart.py). Nothing is run here.

  MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_graded_bars.py     # from the repo root
  -> experiments/multifeature/out/slides/H12_graded_bars.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures_intuition import H, W  # noqa: E402
from figures_slides import HERE, STYLE, save, set_style  # noqa: E402

F = 1 / 64
STEPS = ((1.0, "equal sizes"), (1.05, "5% apart"), (1.1, "10% apart"), (1.2, "20% apart"), (1.41, "41% apart"))
WANT = {1.0: 2.06, 1.05: 2.16, 1.1: 1.79, 1.2: 0.73, 1.41: 0.11}       # members in between per sample, the run's table


def load():
    runs = json.load(open(os.path.join(HERE, "out", "purity_fullness_chart.json")))["runs"]
    out = {}
    for q, _ in STEPS:
        rs = [r for r in runs if r["smoother"] == "pair_k0.5" and r["q"] == q and abs(r["f"] - F) < 1e-9]
        assert len(rs) == 3 and {r["N"] for r in rs} == {128}, (q, len(rs))
        out[q] = [sum(r["between"][i] for r in rs) / 3 for i in range(12)]
        assert round(sum(out[q]), 2) == WANT[q], (q, sum(out[q]))
    return out


def h12():
    data = load()
    col, grey = STYLE["g1"], STYLE["ink2"]
    fig, axes = plt.subplots(1, len(STEPS), figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.66, bottom=0.13, wspace=0.12)
    fig.text(0.012, 0.965, "How often each member of the cluster is blended, as its sizes spread.",
             fontsize=9, color=STYLE["ink"], va="top")
    x = list(range(1, 13))
    for ax, (q, label) in zip(axes, STEPS):
        y = data[q]
        ax.bar(x, y, width=0.78, color=col)
        ax.set_xlim(0.2, 12.8); ax.set_ylim(0, 0.25)
        ax.set_xticks([])
        ax.set_yticks([0, 0.1, 0.2]); ax.tick_params(length=0, labelsize=8.5)
        ax.grid(axis="y", color=STYLE["rule"], lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(label, fontsize=9.5, fontweight="bold", loc="left", pad=16)
        ax.text(0, 1.02, f"{sum(y):.2f} per sample", transform=ax.transAxes, fontsize=8.3, color=grey, va="bottom")
    axes[0].set_ylabel("share of samples", fontsize=8.5, color=grey, labelpad=3)
    fig.text(0.54, 0.04, "one bar per member, largest to smallest: how often it ends in between", fontsize=8.5,
             color=grey, ha="center")
    save(fig, "H12_graded_bars.png")


if __name__ == "__main__":
    set_style()
    plt.rcParams["font.size"] = 10.5
    h12()
