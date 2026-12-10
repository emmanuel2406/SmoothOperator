"""Experiment A, figures for the write-up (REFRAME_3_alignment.md, Section 8). Nothing is simulated or re-scored:
every number is read from a results file.

  figR1_one_feature.png   step 1: one feature under per-feature smoothing, outcome shares against onset
                          (out/r1_runs.json, box, A = 10) with the latest safe onset for 1, 16, 64, 256 features
  figR2_movement.png      step 3: how far the level to keep moved against how far the level to fill moved
                          (out/reframe_movement.npz)
  figR3_partners.png      step 3: share of features validly in between, and share of invalid samples, against onset,
                          with and without partners (out/reframe_summary.json)
  figR4_sizes.png         step 5: left, which features a list point's nearest neighbour differs in, by size ratio
                          (out/ladder_count.json); right, peak valid in-between share against the share of list
                          points that have a partner, every list (out/reframe_summary.json)
  figR5_images.png        the first image run: blended weight and invalid share against onset, and the invalid share
                          against the predicted other-class weight (out/image_summary.json)
  figR6_images_confirm.png  the same for the confirmation run (out/image2_summary.json)
  figR7_images_sizes.png  the third image run: weight on other-class images against the amount of blending, by list
                          size, one panel per class pair (out/image3_summary.json). `... figures_reframe.py R7` draws
                          this figure alone.

Colour follows the smoother in every figure: blue = each feature on its own, orange = whole examples without a
partner, aqua = whole examples with a partner. The three pass the chart palette's checks for all pairs; two sit below
3:1 against white, so every series also has its own marker or line style and a legend entry.

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
      python experiments/multifeature/figures_reframe.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import simulator as sim

OUT = sim.OUT
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")      # one hue, light to dark: an ordered quantity
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BAND = "0.5a"

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6, "lines.markeredgecolor": "white",
    "lines.markeredgewidth": 1.2, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def note(fig, text, y=-0.02):
    fig.text(0.01, y, text, ha="left", va="top", fontsize=7.5, color=INK2)


def logx(ax, lo, hi, label="Noise level at which smoothing starts (onset, in units of a)"):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(label)


# ------------------------------------------------------------------ figure 1
def fig1():
    A = 10.0
    runs = sorted((r for r in json.load(open(os.path.join(OUT, "r1_runs.json")))["runs"] if r["smoother"] == "box" and r["A"] == A),
                  key=lambda r: r["r0"])
    r0 = np.array([r["r0"] for r in runs])
    get = lambda f: np.array([r["pooled"][f] for r in runs])
    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    ax.plot(r0, get("mem"), color=INK2, ls=":", label="ends on a training value")
    ax.plot(r0, get("interp"), color=BLUE, label="ends between its two fine values")
    ax.plot(r0, get("wrong"), color=ORANGE, ls="--", label="ends in the wrong group")
    edges = {k: sim.r_upper_theory(k, A) for k in (1, 16, 64, 256)}
    for k, r in edges.items():
        ax.axvline(r, color=INK2, lw=0.8)
        ax.text(r * 0.99, 0.985, "1 feature" if k == 1 else f"{k}", rotation=90, ha="right", va="top", fontsize=6.5, color=INK2)
    ax.text(max(edges.values()), 1.02, "Latest safe onset, by number of features", ha="right", va="bottom", fontsize=8, color=INK2)
    logx(ax, 0.02, 12)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of features")
    ax.set_title("One feature, smoothed on its own: where it ends, by onset", pad=22)
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0), fontsize=8.5)
    note(fig, "Per-feature box smoother, A = 10, a = 1, every combination in the training set; 256,000 features per onset. Between = within 0.5a of the\n"
              "group's centre. Safe = at most 0.05 of samples lose a group; the lines are computed from the wrong-group rate, not measured.")
    fig.savefig(os.path.join(OUT, "figR1_one_feature.png"))
    plt.close(fig)
    return edges


# ------------------------------------------------------------------ figure 2
def fig2():
    A, name = 10.0, "k16_A10_N4000_rep0_r1.0993"
    z = np.load(os.path.join(OUT, "reframe_movement.npz"))
    kept, targ, sib, box = (z[f"{name}_{f}"] for f in ("pair_kept", "pair_target", "pair_sib", "box_target"))
    rng = np.random.default_rng(0)
    sub = lambda v, n: v[rng.permutation(len(v))[:n]]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 2], wspace=0.06))
    dot = dict(s=22, linewidths=0.6, edgecolors="white", alpha=0.85)
    bx, sb = sub(box, 350), sub(targ[sib], 350)
    a0.scatter(rng.uniform(-0.3, 0.3, len(bx)), bx, color=BLUE, marker="o", **dot)
    a0.scatter(1 + rng.uniform(-0.3, 0.3, len(sb)), sb, color=AQUA, marker="s", **dot)
    a0.set_xticks([0, 1])
    a0.set_xticklabels(["each feature\non its own", "whole examples,\nwith a partner"], fontsize=8)
    a0.set_xlim(-0.5, 1.5)
    a0.set_ylabel("Largest move of a feature to fill in (units of a)")
    a0.set_xlabel(" ")
    a0.set_title("Group kept exactly")
    a0.grid(axis="x", visible=False)
    ns = ~sib
    i = rng.permutation(int(ns.sum()))[:1200]
    a1.scatter(kept[ns][i], targ[ns][i], color=ORANGE, marker="^", **dot)
    xs = np.array([0, 4.0])
    a1.plot(xs, xs / A, color=INK2, lw=1, zorder=0)
    a1.text(3.9, 0.47, "fill-in move = (a / A) × group move", fontsize=8, color=INK2, ha="right")
    a1.set_xlim(-0.1, 4.0)
    a1.set_xlabel("Largest move of a group feature (units of a)")
    a1.set_title("Whole examples, no partner: group moved")
    a0.set_ylim(-0.05, 2.1)
    note(fig, f"16 features, 4000 random training examples, A = 10 (groups are 20 apart), onset 1.10. {int((kept[ns] <= 0.2).mean() * 100)}% of the no-partner samples sit at the origin (copies). "
              "Whole-example moves are computed from\nthe blend weight, for the samples whose nearest pair never changed "
              f"({len(kept)} of 4000); with a partner: {int(sib.sum())} samples. Per-feature moves are read from positions, on samples with no loss.", y=-0.04)
    fig.suptitle("How far the level to keep moved, against how far the level to fill moved", x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT, "figR2_movement.png"))
    plt.close(fig)


# ------------------------------------------------------------------ figure 3
def fig3(S):
    R = {r["setting"]["name"]: r for r in S["results"]}
    rnd, clu = R["k16_A10_N4000_rep0"], R["k16_A10_N4000_G64"]
    r0 = np.array([p["r0"] for p in rnd["pair"]])
    g = lambda rows, *ks: np.array([_get(p, ks) for p in rows])
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw=dict(wspace=0.28))
    series = [
        ("each feature on its own", BLUE, "-", "o", g(rnd["box"], "bands", BAND, "all", "V"),
         g(rnd["box"], "bands", BAND, "all", "inv")),
        ("whole examples, 62 partners each", AQUA, "-", "s", g(clu["pair"], "bands", BAND, "all", "Vsib"), g(clu["pair"], "bands", BAND, "all", "inv")),
        ("whole examples, one partner", AQUA, "--", "D", g(rnd["pair"], "bands", BAND, "sib", "Vsib"), g(rnd["pair"], "bands", BAND, "sib", "inv")),
        ("whole examples, no partner", ORANGE, "-", "^", g(rnd["pair"], "bands", BAND, "nosib", "Vsib"), g(rnd["pair"], "bands", BAND, "nosib", "inv")),
    ]
    for lab, c, ls, mk, V, inv in series:
        a0.plot(r0, V, color=c, ls=ls, marker=mk, label=lab)
        a1.plot(r0, inv, color=c, ls=ls, marker=mk)
    for ax in (a0, a1):
        logx(ax, 0.13, 14, "Onset (units of a)")
    a0.set_ylim(0, 0.3)
    a1.set_ylim(0, 1)
    a0.set_ylabel("Share of features")
    a1.set_ylabel("Share of samples")
    a0.set_title("Features validly in between")
    a1.set_title("Samples that are invalid")
    fig.legend(loc="upper left", bbox_to_anchor=(0.05, 1.06), ncol=2, fontsize=8.5, columnspacing=2.5)
    note(fig, "16 features, 4000 training examples, A = 10. A partner is a training example in the same group pattern. No partner / one partner: the same random\n"
              "list, split by start (about 3780 / 220 samples per onset). 62 partners: a list built with 64 group patterns. Invalid = some feature in a gap or in\n"
              "the wrong group. In between = within 0.5a of the group's centre, in samples with no loss; for whole examples, only where the blended pair are partners.", y=-0.03)
    fig.suptitle("Blending whole examples, with and without partners", x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.11)
    fig.savefig(os.path.join(OUT, "figR3_partners.png"))
    plt.close(fig)


def _get(d, ks):
    for k in ks:
        d = d.get(k) if d is not None else None
    return np.nan if d is None else d


# ------------------------------------------------------------------ figure 4
def fig4(S):
    Ld = json.load(open(os.path.join(OUT, "ladder_count.json")))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.6, 3.5), gridspec_kw=dict(wspace=0.28))
    i = np.arange(1, Ld["K"] + 1)
    for (q, lab), c, mk in zip((("1.0", "1 (all equal)"), ("1.1", "1.1"), ("1.2", "1.2"), ("2.0", "2")),
                               RAMP, ("o", "s", "D", "^")):
        a0.plot(i, Ld["results"][q]["pi"], color=c, marker=mk, markersize=4.5, label=lab)
    a0.axvline(np.log2(Ld["N"]), color=INK2, lw=0.8)
    a0.text(np.log2(Ld["N"]) + 0.3, 0.02, "log2 of the list size", fontsize=8, color=INK2)
    a0.set_xlim(0.5, Ld["K"] + 0.5)
    a0.set_xticks([1, 4, 8, 12, 16, 20, 24])
    a0.set_ylim(0, 0.55)
    a0.set_xlabel("Feature, from largest (1) to smallest (24)")
    a0.set_ylabel("Share of examples")
    a0.set_title("Nearest neighbour differs here")
    a0.legend(loc="upper left", fontsize=7.5, title="Size ratio of\nneighbouring features", title_fontsize=7.5, handlelength=1.6, borderaxespad=0.2)

    for A, fill, lab in ((10.0, ORANGE, "A = 10"), (3.0, "white", "A = 3")):
        x, y, mks = [], [], []
        for r in S["results"]:
            if r["setting"]["A"] != A or not r["pair"]:
                continue
            x.append(r["list"]["share_sibling"])
            y.append(max(p["bands"][BAND]["all"]["Vsib"] for p in r["pair"]))
            mks.append(r["setting"]["stage"])
        x, y, mks = np.array(x), np.array(y), np.array(mks)
        for stage, mk in (("s1", "o"), ("s1c", "s")):
            m = mks == stage
            a1.scatter(x[m], y[m], s=38, marker=mk, facecolors=fill, edgecolors=ORANGE if fill == "white" else "white", linewidths=1.3,
                       label=f"{lab}, {'random list' if stage == 's1' else 'built with partners'}", zorder=3, clip_on=False)
    a1.set_xlim(-0.03, 1.03)
    a1.set_ylim(0, 0.25)
    a1.set_xlabel("Share of training examples that have a partner")
    a1.set_ylabel("Share of features, at the best onset")
    a1.set_title("Whole examples: valid in-between")
    a1.legend(loc="upper left", fontsize=7.5, borderaxespad=0.2)
    note(fig, "Left: 24 two-way features, 4096 random examples, 5 lists per curve, no sampler. Right: one point per training list (6 to 64 features, 250 to 4000\n"
              "examples), nearest-pair blending, all starts; groups are 2A apart (A = 10 far, A = 3 close). In between = within 0.5a of the group's centre, pair must\n"
              "be partners. Per-feature smoothing on the same lists: 0.26 on every list at A = 10, 0.18 to 0.23 at A = 3.", y=-0.03)
    fig.suptitle("What gives a list partners: feature sizes, and how full the groups are", x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.02)
    fig.savefig(os.path.join(OUT, "figR4_sizes.png"))
    plt.close(fig)


# ------------------------------------------------------------------ figure 5
IMAGE_RUNS = (
    ("image_summary.json", "figR5_images.png", "first run",
     (("trouser_bag", "Trouser / Bag"), ("sneaker_boot", "Sneaker / Ankle boot"), ("pullover_coat", "Pullover / Coat")),
     "and this comparison was chosen after the results were seen."),
    ("image2_summary.json", "figR6_images_confirm.png", "confirmation run",
     (("sandal_dress", "Sandal / Dress"), ("tshirt_dress", "T-shirt / Dress"), ("tshirt_shirt", "T-shirt / Shirt")),
     "and it was fixed in writing before this run, on class pairs the first run did not use."))


def fig5(summary, fname, run, pairs, last):
    C = list(json.load(open(os.path.join(OUT, summary)))["cells"].values())
    onset = np.geomspace(0.02, 2.0, 8)                       # image_run.ONSET_LO .. ONSET_HI, in units of h
    sets = tuple((key, lab, c, mk) for (key, lab), c, mk in zip(pairs, (BLUE, ORANGE, AQUA), ("o", "s", "^")))
    sizes = ((100, ":"), (1000, "--"), (3000, "-"))
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(10.2, 3.4), gridspec_kw=dict(wspace=0.3))
    for key, lab, c, mk in sets:
        for n, ls in sizes:
            rows = sorted((r for r in C if r["set"] == key and r["size"] == n), key=lambda r: r["onset_i"])
            x = onset[[r["onset_i"] for r in rows]]
            a0.plot(x, [r["beta"] for r in rows], color=c, ls=ls, marker=mk, markersize=4.5)
            a1.plot(x, [r["inv"] for r in rows], color=c, ls=ls, marker=mk, markersize=4.5)
            a2.scatter([r["chi_hat"] for r in rows], [r["inv"] for r in rows], s=30, color=c, marker=mk, edgecolors="white", linewidths=0.8, zorder=3)
    for ax in (a0, a1):
        logx(ax, 0.018, 2.2, "Onset (units of h)")
        ax.set_ylabel("Share")
    a0.set_ylim(0, 0.35)
    a1.set_ylim(0, 0.6)
    a2.plot([0, 0.6], [0, 0.6], color=INK2, lw=1, zorder=0)
    a2.text(0.33, 0.29, "equal", fontsize=8, color=INK2, rotation=45, ha="center", va="center")
    a2.set_xlim(-0.01, 0.6)
    a2.set_ylim(-0.01, 0.6)
    a2.set_xlabel("Weight on other-class images, predicted at the onset")
    a2.set_ylabel("Share of outputs judged invalid")
    a0.set_title("Weight off the largest image")
    a1.set_title("Outputs judged invalid")
    a2.set_title("Invalid against predicted weight")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ls="-", label=lab) for _, lab, c, mk in sets]
    h += [Line2D([], [], color=INK2, ls=ls, label=f"{n} images per class") for n, ls in sizes]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.08), ncol=3, fontsize=8.5, columnspacing=2.5)
    note(fig, "FashionMNIST, nearest-pair blending of whole images, 1600 samples per point. h = median half-distance to the nearest list image. A classifier trained on held-out images judges each output against its\n"
              "start image: invalid = class changed, or confidence fell below 0.8. Right: one point per class pair, list size and onset (72); the predicted weight comes from the list and the onset alone, with no fitted number,\n"
              + last, y=-0.04)
    fig.suptitle(f"Blending whole images ({run}): how much is blended, how much is invalid, and what predicts it", x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.13)
    fig.savefig(os.path.join(OUT, fname))
    plt.close(fig)


# ------------------------------------------------------------------ figure 7
def fig7():
    """Third image run: weight on other-class images against the amount of blending, one panel per class pair, one line
    per list size. Each line stops at the onset where that list's blending peaks."""
    from matplotlib.lines import Line2D
    C = list(json.load(open(os.path.join(OUT, "image3_summary.json")))["cells"].values())
    pairs = (("bag_boot", "Bag / Ankle boot"), ("trouser_dress", "Trouser / Dress"),
             ("sandal_sneaker", "Sandal / Sneaker"), ("coat_shirt", "Coat / Shirt"))
    sizes = ((100, RAMP[0], ":", "o"), (1000, RAMP[1], "--", "s"), (3000, RAMP[3], "-", "^"))   # an ordered quantity
    level, floor = 0.20, 5e-4
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 3.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.1))
    below = 0
    for ax, (key, lab) in zip(axes, pairs):
        ax.axvline(level, color=INK2, lw=1, zorder=0)
        for n, c, ls, mk in sizes:
            rows = sorted((r for r in C if r["set"] == key and r["size"] == n), key=lambda r: r["r0"])
            rows = rows[:int(np.argmax([r["beta"] for r in rows])) + 1]
            below += sum(r["chi"] < floor for r in rows)
            rows = [r for r in rows if r["chi"] >= floor]
            ax.plot([r["beta"] for r in rows], [r["chi"] for r in rows], color=c, ls=ls, marker=mk, markersize=4.5)
        ax.set_yscale("log")
        ax.set_ylim(floor, 0.5)
        ax.set_xlim(0.04, 0.35)
        ax.set_xticks([0.1, 0.2, 0.3])
        ax.set_yticks([0.001, 0.01, 0.1])
        ax.set_yticklabels(["0.001", "0.01", "0.1"])
        ax.minorticks_off()
        ax.set_title(lab)
    axes[0].text(level - 0.008, 0.33, "blending 0.20", fontsize=8, color=INK2, ha="right", va="center")
    axes[0].set_ylabel("Weight on other-class images")
    fig.supxlabel("Weight off the largest image (the amount of blending)", fontsize=9, y=-0.04)
    h = [Line2D([], [], color=c, ls=ls, marker=mk, label=f"{n} images per class") for n, c, ls, mk in sizes]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.05, 1.04), ncol=3, fontsize=8.5, columnspacing=2.5)
    note(fig, "FashionMNIST, nearest-pair blending of whole images, 1600 samples per point, 11 onsets per list from 0.25 to 1.25 times that list's own spacing; one point per onset. Each line stops where that\n"
              "list's blending peaks (later onsets blend less and cross more). The vertical axis is logarithmic, so equal gaps are equal ratios"
              + (f"; {below} points under 0.0005 are not drawn" if below else "") + ". The other-class weight is\n"
              "tracked through the sampler and uses no classifier. The comparison at blending 0.20 was fixed in writing before the run, on class pairs no earlier run used.", y=-0.1)
    fig.suptitle("Blending whole images (third run): weight on other-class images against the amount of blending, by list size",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", y=1.1)
    fig.savefig(os.path.join(OUT, "figR7_images_sizes.png"))
    plt.close(fig)


def main():
    import sys
    if sys.argv[1:] == ["R7"]:                               # this figure alone, leaving the others as they are
        fig7()
        print("wrote figR7_images_sizes.png in", OUT)
        return
    if os.path.exists(os.path.join(OUT, "image3_summary.json")):
        fig7()
    S = json.load(open(os.path.join(OUT, "reframe_summary.json")))
    edges = fig1()
    fig2()
    fig3(S)
    fig4(S)
    for run in IMAGE_RUNS:
        if os.path.exists(os.path.join(OUT, run[0])):
            fig5(*run)
    print("latest safe onset (A = 10, 0.05 budget): " + ", ".join(f"k = {k}: {r:.2f}" for k, r in edges.items()))
    print("wrote figR1_one_feature.png, figR2_movement.png, figR3_partners.png, figR4_sizes.png in", OUT)


if __name__ == "__main__":
    main()
