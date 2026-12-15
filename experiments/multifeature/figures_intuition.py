"""Intuition figures G1 to G4 for the second Experiment A deck (slides/build_deck_v2.py).

Drawings, not runs: every position is arithmetic on the test data's own values (A = 10, a = 1). The two measured
figures printed on G4 are the report's (Section 6, the factored smoother's median error at 0.01 and 0.05 rad).

  G1  one feature: an average inside a group, and an average across groups
  G2  who is the nearest neighbour: sizes 8, 4, 2, 1 against sizes 8, 8, 8, 8
  G3  the test data at k = 2 and the four things a sample can turn out to be
  G4  the reverse operation: a direction off by a small angle drags the kept feature

  MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_intuition.py     # from the repo root
  -> experiments/multifeature/out/slides/G*.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from figures_slides import STYLE, save, set_style  # noqa: E402

A, a = 10, 1
W, H = 5.2, 3.1          # the picture frame of a v2 slide, in inches


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def arc(ax, p, q, color, rad=0.3, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=lw, shrinkA=4, shrinkB=5))


def g1():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.03, 0.05, 0.94, 0.9]); bare(ax)
    ax.set_xlim(-14.5, 25); ax.set_ylim(-3.2, 4.6)
    ax.plot([-14, 14], [0, 0], color=STYLE["rule"], lw=1.5, zorder=1)
    for v, c in ((-11, "g1"), (-9, "g1"), (9, "g2"), (11, "g2")):
        ax.scatter([v], [0], s=110, color=STYLE[c], zorder=3)
        ax.text(v + (-0.45 if v in (-11, 9) else 0.45), -0.75, f"{v}".replace("-", "−"), ha="center", va="top", fontsize=11)
    ax.text(-10, -1.75, "one group", ha="center", va="top", fontsize=10.5, color=STYLE["g1"])
    ax.text(10, -1.75, "the other group", ha="center", va="top", fontsize=10.5, color=STYLE["g2"])
    # inside a group
    arc(ax, (9, 0.25), (10, 1.55), STYLE["ok"], rad=-0.3)
    arc(ax, (11, 0.25), (10, 1.55), STYLE["ok"], rad=0.3)
    ax.scatter([10], [1.75], s=95, color=STYLE["ok"], zorder=4)
    ax.text(11.4, 2.0, "average of 9 and 11\nis 10", ha="left", va="bottom", fontsize=10.5, color=STYLE["ok"],
            fontweight="bold", linespacing=1.05)
    ax.text(11.4, 1.8, "same group,\na new fine value", ha="left", va="top", fontsize=10, color=STYLE["ok"],
            linespacing=1.05)
    # across groups
    arc(ax, (-9, 0.25), (-0.15, 1.55), STYLE["gap"], rad=-0.22)
    arc(ax, (9, 0.25), (0.15, 1.55), STYLE["gap"], rad=0.22)
    ax.scatter([0], [1.75], s=95, marker="X", color=STYLE["gap"], zorder=4)
    ax.text(0, 2.3, "average of −9 and 9 is 0", ha="center", va="bottom", fontsize=10.5, color=STYLE["gap"],
            fontweight="bold")
    ax.text(0, 3.25, "in the gap: no data here", ha="center", va="bottom", fontsize=10, color=STYLE["gap"])
    ax.annotate("", (9, -2.75), (-9, -2.75), arrowprops=dict(arrowstyle="<->", color=STYLE["ink2"], lw=0.9))
    ax.text(0, -2.6, "the gap between the groups", ha="center", va="bottom", fontsize=9.5, color=STYLE["ink2"])
    save(fig, "G1_average.png")


def g2():
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharex=True)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.72, bottom=0.2, wspace=0.42)
    for ax, sizes, head, note, col in (
            (axes[0], (8, 4, 2, 1), "sizes 8, 4, 2, 1", "nearest: differs in\nthe smallest choice", STYLE["ok"]),
            (axes[1], (8, 8, 8, 8), "sizes 8, 8, 8, 8", "a four-way tie: the\nnearest is any of them", STYLE["gap"])):
        d = [2 * s for s in sizes]
        near = min(d)
        ys = range(len(d))[::-1]
        ax.barh(list(ys), d, height=0.62, color=[col if v == near else STYLE["copy"] for v in d])
        for y, v in zip(ys, d):
            ax.text(v + 0.5, y, str(v), va="center", fontsize=10.5, color=STYLE["ink"])
        ax.set_yticks(list(ys)); ax.set_yticklabels([f"choice {i + 1}" for i in range(len(d))], fontsize=10)
        ax.set_xlim(0, 20); ax.set_xticks([0, 8, 16]); ax.tick_params(length=0, labelsize=9.5)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.set_title(head, fontsize=11.5, fontweight="bold", loc="left", pad=36)
        ax.text(0, 1.02, note, transform=ax.transAxes, fontsize=9.5, color=col, va="bottom", linespacing=1.05)
    fig.text(0.55, 0.03, "distance to the example that differs in that one choice", ha="center", fontsize=10,
             color=STYLE["ink2"])
    save(fig, "G2_nearest.png")


def g3():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.02, 0.03, 0.6, 0.94]); bare(ax)
    ax.set_xlim(-14.5, 14.5); ax.set_ylim(-14.5, 14.5); ax.set_aspect("equal")
    vals = (-A - a, -A + a, A - a, A + a)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Rectangle((sx * A - 2.6, sy * A - 2.6), 5.2, 5.2, facecolor="none", edgecolor=STYLE["rule"],
                                   lw=1.0))
    listed = {(9, 9), (11, 9), (9, 11), (-9, 11), (-11, 9), (-11, -11), (-9, -9), (9, -11), (11, -9)}
    for x in vals:
        for y in vals:
            if (x, y) in listed:
                ax.scatter([x], [y], s=34, color=STYLE["ink2"], zorder=3)
            else:
                ax.scatter([x], [y], s=34, facecolor=STYLE["bg"], edgecolor=STYLE["copy"], lw=1.0, zorder=3)
    ax.text(0, 0, "gap", ha="center", va="center", fontsize=10, color=STYLE["ink2"])
    # the four outcomes
    ax.scatter([-11], [-11], s=190, facecolor="none", edgecolor=STYLE["ink"], lw=1.8, zorder=4)          # copy
    ax.plot([9, 11], [9, 9], color=STYLE["ok"], lw=1.4, zorder=2)
    ax.scatter([10], [9], s=60, color=STYLE["ok"], zorder=5)                                              # in between
    ax.plot([-9, 9], [11, 11], color=STYLE["gap"], lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.scatter([0], [11], s=75, marker="X", color=STYLE["gap"], zorder=5)                                 # in a gap
    ax.scatter([11], [11], s=60, marker="s", color=STYLE["ink"], zorder=5)                                # new combination
    lx = fig.add_axes([0.63, 0.03, 0.36, 0.94]); bare(lx); lx.set_xlim(0, 1); lx.set_ylim(0, 1)
    rows = ((0.95, dict(s=34, color=STYLE["ink2"]), "in the training list", STYLE["ink2"], ""),
            (0.87, dict(s=34, facecolor=STYLE["bg"], edgecolor=STYLE["copy"], lw=1.0), "valid, not in the list",
             STYLE["ink2"], ""),
            (0.72, dict(s=150, facecolor="none", edgecolor=STYLE["ink"], lw=1.8), "copy", STYLE["ink"],
             "lands on a list example"),
            (0.54, dict(s=60, color=STYLE["ok"]), "in between", STYLE["ok"], "(10, 9): same pattern,\nnew fine value"),
            (0.35, dict(s=60, marker="s", color=STYLE["ink"]), "new combination", STYLE["ink"],
             "(11, 11): valid, and\nnot in the list"),
            (0.16, dict(s=75, marker="X", color=STYLE["gap"]), "in a gap", STYLE["gap"],
             "(0, 11): between\ntwo patterns"))
    for y, kw, name, col, sub in rows:
        lx.scatter([0.06], [y], zorder=3, **kw)
        lx.text(0.16, y, name, va="center", fontsize=10.5 if sub else 9.5, color=col,
                fontweight="bold" if sub else "normal")
        if sub:
            lx.text(0.16, y - 0.045, sub, va="top", fontsize=9, color=STYLE["ink2"], linespacing=1.05)
    save(fig, "G3_outcomes.png")


def g4():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.04, 0.12, 0.92, 0.84]); bare(ax)
    ax.set_xlim(-13.5, 13.5); ax.set_ylim(-2.2, 2.75)
    ax.add_patch(Rectangle((-A, -a), 2 * A, 2 * a, facecolor="none", edgecolor=STYLE["rule"], lw=1.2))
    for x in (-A, A):
        for y in (-a, a):
            ax.scatter([x], [y], s=70, color=STYLE["ink2"], zorder=3)
    ax.text(A, -1.3, "(10, −1)", ha="center", va="top", fontsize=9.5, color=STYLE["ink2"])
    ax.text(-A, -1.3, "(−10, −1)", ha="center", va="top", fontsize=9.5, color=STYLE["ink2"])
    ax.text(A + 0.4, 1.05, "(10, 1)", ha="left", va="bottom", fontsize=9.5, color=STYLE["ink2"])
    # the right direction
    ax.annotate("", (0.35, 1), (A - 0.35, 1), arrowprops=dict(arrowstyle="-|>", color=STYLE["ok"], lw=1.8))
    ax.scatter([0], [1], s=80, color=STYLE["ok"], zorder=4)
    ax.text(0, 1.3, "wanted: halfway along,\nstill exactly on 1", ha="center", va="bottom", fontsize=10,
            color=STYLE["ok"], linespacing=1.05)
    # a direction off by a small angle (0.05 rad over a distance of 10)
    ax.annotate("", (0.3, 0.515), (A - 0.35, 0.98), arrowprops=dict(arrowstyle="-|>", color=STYLE["gap"], lw=1.8))
    ax.scatter([0], [0.5], s=75, marker="X", color=STYLE["gap"], zorder=4)
    ax.annotate("", (-0.9, 0.5), (-0.9, 1), arrowprops=dict(arrowstyle="<->", color=STYLE["gap"], lw=1.0))
    ax.text(-1.3, 0.75, "off by about\nangle × 10", ha="right", va="center", fontsize=10, color=STYLE["gap"],
            linespacing=1.05)
    ax.text(0, -0.05, "direction off by 0.05 rad: ends 0.5 off (measured 0.517)\n"
            "direction off by 0.01 rad: ends 0.1 off (measured 0.106)", ha="center", va="top", fontsize=9.3,
            color=STYLE["gap"], linespacing=1.25)
    ax.text(0, -2.15, "The short side is drawn five times too tall. Sharp means within 0.05 of 1.", ha="center",
            va="bottom", fontsize=8.8, color=STYLE["ink2"])
    save(fig, "G4_tilt.png")


if __name__ == "__main__":
    set_style()
    plt.rcParams["font.size"] = 10.5
    g1(); g2(); g3(); g4()
