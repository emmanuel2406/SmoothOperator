"""Figure for the ten-class image run (image_ten.py, RESULTS_image_ten.md). Nothing is simulated or re-scored: every
number is read from a results file. Colours and style are figures_reframe.py's (imported, not edited).

  figR8_images_ten.png   left: weight on other-class images against the amount of blending, one line per list size
                         (out/image10_runs.json), over the ten class pairs run on their own at 1000 per class in grey
                         (out/image_runs.json, image2_runs.json, image3_runs.json). Right: where the other-class
                         weight goes, start class by receiving class, at blending 0.20 and 1000 per class
                         (out/image10_summary.json).

  MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_image_ten.py
"""
import json
import os

import numpy as np

import figures_reframe as fr                     # sets the style; its main() is not run
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

plt = fr.plt
OUT = fr.OUT
ORDER = ("T-shirt/top", "Shirt", "Pullover", "Coat", "Dress", "Trouser", "Bag", "Sandal", "Sneaker", "Ankle boot")
GREY = "#b3b3b3"
LEVEL, FLOOR = 0.20, 5e-4


def upto_peak(cells, name, n):
    rows = sorted((c for c in cells if c["set"] == name and c["size"] == n), key=lambda c: c["r0"])
    rows = rows[:int(np.argmax([c["beta"] for c in rows])) + 1]
    return [c for c in rows if c["chi"] >= FLOOR]


def main():
    load = lambda f: json.load(open(os.path.join(OUT, f)))
    ten = load("image10_runs.json")
    summ = load("image10_summary.json")
    names = ten["sets"]["ten"]["names"]
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw=dict(width_ratios=[1, 1.02], wspace=0.34))

    # left: chi against beta
    ax.axvline(LEVEL, color=fr.INK2, lw=1, zorder=0)
    ends = {}
    for f in ("image_runs.json", "image2_runs.json", "image3_runs.json"):
        r = load(f)
        for name in r["sets"]:
            rows = upto_peak(list(r["cells"].values()), name, 1000)
            ax.plot([c["beta"] for c in rows], [c["chi"] for c in rows], color=GREY, lw=1.1, marker=None, zorder=1)
            ends[name] = (rows[-1]["beta"], rows[-1]["chi"])
    ax.text(ends["pullover_coat"][0], ends["pullover_coat"][1] * 1.25, "Pullover / Coat", fontsize=7.5, color=fr.INK2, ha="right", va="center")
    ax.text(0.226, 0.0014, "Trouser / Bag", fontsize=7.5, color=fr.INK2, ha="left", va="top")     # under the line's first point
    sizes = ((100, fr.RAMP[0], ":", "o"), (300, fr.RAMP[1], "--", "s"), (1000, fr.RAMP[3], "-", "^"))
    for n, c, ls, mk in sizes:
        rows = upto_peak(list(ten["cells"].values()), "ten", n)
        ax.plot([r["beta"] for r in rows], [r["chi"] for r in rows], color=c, ls=ls, marker=mk, markersize=5, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR, 1.0)
    ax.set_xlim(0.04, 0.36)
    ax.set_xticks([0.1, 0.2, 0.3])
    ax.set_yticks([0.001, 0.01, 0.1])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.text(LEVEL - 0.006, 0.00075, "blending 0.20", fontsize=8, color=fr.INK2, ha="right", va="center")
    ax.set_ylabel("Weight on other-class images")
    ax.set_xlabel("Weight off the largest image (the amount of blending)")
    ax.set_title("All ten classes in one list, by list size")
    h = [Line2D([], [], color=c, ls=ls, marker=mk, label=f"ten classes, {n} per class") for n, c, ls, mk in sizes]
    h.append(Line2D([], [], color=GREY, lw=1.1, label="one class pair on its own,\n1000 per class (ten pairs)"))
    ax.legend(handles=h, loc="upper left", fontsize=7.5, handlelength=3.2, borderaxespad=0.2)

    # right: where the weight goes
    F = np.array(summ["measures"]["1000"]["at"]["b0.20"]["flow"])
    o = [names.index(nm) for nm in ORDER]
    F = F[np.ix_(o, o)]
    off = F.copy()
    np.fill_diagonal(off, np.nan)
    cmap = LinearSegmentedColormap.from_list("one_hue", ["#ffffff", fr.RAMP[0], fr.RAMP[1], fr.RAMP[2], fr.RAMP[3]])
    cmap.set_bad("#f2f2f2")
    vmax = float(np.nanmax(off))
    hx.imshow(off, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
    k = len(ORDER)
    for i in range(k):
        for j in range(k):
            if i != j and off[i, j] >= 0.005:
                hx.text(j, i, f"{off[i, j]:.2f}"[1:], ha="center", va="center", fontsize=7.5,
                        color="white" if off[i, j] > 0.55 * vmax else fr.INK)
        hx.text(k - 0.3, i, f"{np.nansum(off[i]):.3f}", ha="left", va="center", fontsize=7.5, color=fr.INK)
    hx.text(k - 0.3, k + 0.1, "all other\nclasses", ha="left", va="center", fontsize=7.5, color=fr.INK2)
    short = [nm.replace("/top", "").replace("Ankle ", "") for nm in ORDER]
    hx.set_xticks(range(k))
    hx.set_xticklabels(short, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
    hx.set_yticks(range(k))
    hx.set_yticklabels(short, fontsize=8)
    hx.set_xticks(np.arange(k + 1) - 0.5, minor=True)
    hx.set_yticks(np.arange(k + 1) - 0.5, minor=True)
    hx.grid(False)
    hx.grid(which="minor", color="white", linewidth=2)
    hx.tick_params(which="both", length=0)
    for s in hx.spines.values():
        s.set_visible(False)
    hx.set_ylabel("Class of the start image")
    hx.set_xlabel("Class that receives the weight")
    hx.set_title("Where the weight goes, at blending 0.20 and 1000 per class")

    fr.note(fig, "FashionMNIST, nearest-pair blending of whole images. Ten-class run: 2000 samples per point (25 start images per class, 8 noise draws), 11 onsets per list from 0.25 to 1.25 times\n"
                 "that list's own spacing; one point per onset, and each line stops where that list's blending peaks. The vertical axis on the left is logarithmic. The grey lines are\n"
                 "earlier runs on other lists and seeds. The weights are tracked through the sampler and use no classifier. Right: mean weight on each other class, read off at the onset\n"
                 "where the list's mean blending reaches 0.20; cells under 0.005 are left empty; the last column is the row total, the start class's other-class weight (mean over the ten classes 0.067).", y=-0.13)
    fig.suptitle("Blending whole images with all ten classes in one list: weight on other-class images, and which classes it moves between",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT, "figR8_images_ten.png"))
    plt.close(fig)
    print("wrote figR8_images_ten.png in", OUT)


if __name__ == "__main__":
    main()
