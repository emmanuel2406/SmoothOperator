"""Picture H10: the range of onsets that blends a level and keeps the one above, against the number of features.

Every point is read from out/width_analysis.txt, section 2 (width_analysis.py). Nothing is run here. The curves join
the tabulated widths with straight lines on the log axes; they are not a fit.

  upper edge   the latest onset at which no group is lost in at least 95% of samples
  lower edge   the earliest onset at which half the samples have a tenth of their features in between
               (not defined for one feature)

  MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_onset_window.py     # from the repo root
  -> experiments/multifeature/out/slides/H10_onset_window.png
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from figures_intuition import H, W  # noqa: E402
from figures_slides import HERE, STYLE, save, set_style  # noqa: E402

SRC = os.path.join(HERE, "out", "width_analysis.txt")
ROW = re.compile(r"^\s+(\d+)\s+[\d.]+\s+(beyond grid|[\d.]+)\s+(\d+)\s+[\d.]+\s+(none|[\d.]+)\s*$")


def edges():
    """-> {A: [(k, upper or None, lower or None)]} from section 2 of the analysis."""
    out, a = {}, None
    for line in open(SRC):
        m = re.match(r"^\s+A = (\d+)\. Per-feature rates", line)
        if m:
            a = int(m.group(1)); out[a] = []
            continue
        m = ROW.match(line)
        if m and a is not None:
            k, up, k2, lo = m.groups()
            assert k == k2, line
            out[a].append((int(k), None if up == "beyond grid" else float(up), None if lo == "none" else float(lo)))
    assert set(out) == {3, 10} and all(len(v) == 8 for v in out.values()), out
    # the overview's step 2 table, as a check on the reading
    want = {10: {1: 5.99, 16: 3.53, 64: 3.02, 256: 2.68}, 3: {1: 1.56, 16: 0.84, 64: 0.72, 256: 0.64}}
    for a, w in want.items():
        got = {k: up for k, up, _ in out[a]}
        assert all(got[k] == v for k, v in w.items()), (a, got)
    return out


def h10():
    data = edges()
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.17, wspace=0.07)
    ticks = [1, 4, 16, 64, 256, 1024]
    for ax, a, col in ((axes[0], 10, STYLE["g1"]), (axes[1], 3, STYLE["g2"])):
        rows = data[a]
        up = [(k, u) for k, u, _ in rows if u is not None]
        lo = [(k, l) for k, _, l in rows if l is not None]
        both = [(k, u, l) for k, u, l in rows if u is not None and l is not None]
        ax.fill_between([r[0] for r in both], [r[2] for r in both], [r[1] for r in both], color=col, alpha=0.20, lw=0)
        ax.plot(*zip(*up), color=col, lw=1.8, marker="o", ms=4.5, zorder=3)
        ax.plot(*zip(*lo), color=STYLE["ink2"], lw=1.4, marker="o", ms=3.5, zorder=3)
        for k, u in up:
            if k in (1, 16, 256, 1024):
                ax.annotate(f"{u:.2f}", (k, u), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.5,
                            color=STYLE["ink"])
        ax.annotate(f"{lo[-1][1]:.2f}", lo[-1], textcoords="offset points", xytext=(0, -12), ha="center",
                    fontsize=8.5, color=STYLE["ink2"])
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlim(0.7, 1500); ax.set_ylim(0.2, 12)
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "4", "8"])
        ax.minorticks_off(); ax.tick_params(length=0, labelsize=9)
        ax.grid(axis="y", color=STYLE["rule"], lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("features in the cluster", fontsize=9, color=STYLE["ink2"], labelpad=2)
        ax.set_title(f"Groups {a} times the fine size", fontsize=10.5, fontweight="bold", loc="left", pad=6)
    axes[0].set_ylabel("onset, in fine sizes", fontsize=9, color=STYLE["ink2"], labelpad=2)
    # direct labels, in the wide panel only
    ax = axes[0]
    ax.text(40, 1.15, "blends, and keeps\nevery group", ha="center", va="center", fontsize=9, color=STYLE["g1"],
            fontweight="bold", linespacing=1.1)
    ax.text(40, 9.6, "a group is lost", ha="center", va="center", fontsize=8.5, color=STYLE["ink2"])
    ax.text(40, 0.265, "too little blends", ha="center", va="center", fontsize=8.5, color=STYLE["ink2"])
    fig.text(0.012, 0.955, "More features narrow the window slowly, from the top. The bottom does not move.",
             fontsize=9, color=STYLE["ink"], va="top")
    save(fig, "H10_onset_window.png")


if __name__ == "__main__":
    set_style()
    plt.rcParams["font.size"] = 10.5
    h10()
