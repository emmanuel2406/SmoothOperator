"""Figures for the class-tree critical windows (sd_critical_windows.py output).

    python archive/sd_patch_mixture/plot_windows.py --root sd_out/windows

Expects <root>/A_ode/windows_A.csv, optionally <root>/A_sde/windows_A.csv and <root>/B/windows_B.csv,
and writes to <root>/figures/:
  retention.png  per tree level: fraction of forward-reverse samples that keep the source's node
                 against r = sigma/alpha (log), one line per leaf and reverse prompt, r_half marked;
                 the Gaussian toy's curves for comparison
  ode_vs_sde.png the same under the unconditional reverse prompt, DDIM (eta 0) vs eta 1
  switch.png     Protocol B: P(result looks like A) against the switch noise, by pair type, and the
                 commitment tree built from r_commit
  strip_A.png    seed 0: forward-reverse images across r for each leaf
  strip_B.png    seed 0: prompt-switch images across the switch point for a few pairs
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_windows import LEVEL_NAME, LEVELS_OF, NODE, halfway  # noqa: E402

LEAVES = ["helicopter", "cat", "labrador", "poodle"]
COLOR = {"helicopter": "#4C72B0", "cat": "#DD8452", "labrador": "#55A868", "poodle": "#C44E52"}
STYLE = {"uncond": "-", "animal": "--", "dog": ":"}
REV_LABEL = {"uncond": '""', "animal": '"animal"', "dog": '"dog"'}
# measure a level only under reverse prompts that do not already decide it (EXPERIMENTS.md 4.3)
REVS_FOR = {"L1": ["uncond"], "L2": ["uncond", "animal"], "L3": ["uncond", "animal", "dog"]}

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.join(HERE, "sd_out", "windows"))
p.add_argument("--seed", type=int, default=0, help="seed for the image strips")
args = p.parse_args()
FIG = os.path.join(args.root, "figures")
os.makedirs(FIG, exist_ok=True)


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def retention(rows):
    """{(leaf, rev, level): (rs, ys, clean)} with r = 0 prepended as the clean value."""
    clean, pts = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["rev"] == "none":
            clean[r["leaf"]].append(r["top"])
        else:
            pts[(r["leaf"], r["rev"])][float(r["r"])].append(r["top"])
    out = {}
    for (leaf, rev), by_r in pts.items():
        rs = sorted(by_r)
        for lv in LEVELS_OF[leaf]:
            want = NODE[lv][leaf]
            keep = lambda tops: sum(NODE[lv].get(t) == want for t in tops) / len(tops)
            out[(leaf, rev, lv)] = (np.array(rs), np.array([keep(by_r[x]) for x in rs]), keep(clean[leaf]))
    return out


def r_half(rs, ys, clean):
    return halfway([0.0] + list(rs), [clean] + list(ys), clean, ys[-1]) if clean - ys[-1] >= 0.1 else float("nan")


def fig_retention(ret, toy):
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    for ax, lv in zip(axes, ["L1", "L2", "L3"]):
        for leaf in LEAVES:
            for rev in REVS_FOR[lv]:
                if (leaf, rev, lv) not in ret:
                    continue
                rs, ys, c = ret[(leaf, rev, lv)]
                ax.plot(rs, ys, STYLE[rev], color=COLOR[leaf], marker="o", ms=3,
                        label=f"{leaf}, rev {REV_LABEL[rev]}")
                rh = r_half(rs, ys, c)
                if not math.isnan(rh):
                    ax.axvline(rh, color=COLOR[leaf], ls=STYLE[rev], lw=0.8, alpha=0.5)
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{LEVEL_NAME[lv]}", fontsize=12, fontweight="bold")
        ax.set_xlabel("noise level r = σ/α (forward-reverse)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("fraction keeping the source's node")
    ax = axes[3]
    if toy:
        trows = sorted((row for row in toy["rows"] if row.get("start", "labrador") == "labrador"), key=lambda x: x["r"])
        r = np.array([row["r"] for row in trows])
        for lv, col in zip(["L1", "L2", "L3"], ["#4C72B0", "#DD8452", "#55A868"]):
            ax.plot(r, [row[f"ode_{lv}"] for row in trows], "-", color=col, label=f"{LEVEL_NAME[lv]} (ODE)")
            ax.plot(r, [row[f"sde_{lv}"] for row in trows], "--", color=col, label=f"{LEVEL_NAME[lv]} (SDE)")
        ax.set_xscale("log")
        ax.set_title("Gaussian toy (labrador start)", fontsize=12, fontweight="bold")
        ax.set_xlabel("r (toy units, L = 8 / 3 / 1)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Critical windows by tree level (vertical lines: r_half, halfway from clean to plateau)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "retention.png"), dpi=120)
    plt.close(fig)


def fig_ode_sde(ode, sde):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, lv in zip(axes, ["L1", "L2", "L3"]):
        for leaf in LEAVES:
            for ret, ls, name in [(ode, "-", "DDIM"), (sde, "--", "η=1")]:
                if (leaf, "uncond", lv) in ret:
                    rs, ys, c = ret[(leaf, "uncond", lv)]
                    ax.plot(rs, ys, ls, color=COLOR[leaf], marker="o", ms=3, label=f"{leaf} {name}")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(LEVEL_NAME[lv], fontsize=12, fontweight="bold")
        ax.set_xlabel("r = σ/α")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    axes[0].set_ylabel("fraction keeping the source's node")
    fig.suptitle('Deterministic (DDIM) vs stochastic (η = 1) reverse sampling, reverse prompt ""', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ode_vs_sde.png"), dpi=120)
    plt.close(fig)


def pair_type(a, b):
    s = {a, b}
    if "helicopter" in s:
        return "helicopter vs animal", "#4C72B0"
    if "cat" in s:
        return "cat vs dog", "#DD8452"
    return "labrador vs poodle", "#55A868"


def fig_switch(rows):
    from scipy.cluster.hierarchy import dendrogram, linkage

    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[(r["a"], r["b"])][float(r["r"])].append(r["top"] == r["a"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    commit, seen = {}, set()
    for (a, b), d in sorted(by.items()):
        rs = sorted(d)
        ys = [np.mean(d[x]) for x in rs]
        commit[(a, b)] = halfway(rs, ys, 1.0, 0.0)
        name, col = pair_type(a, b)
        ax.plot(rs, ys, "-", color=col, marker="o", ms=3, alpha=0.8, label=name if name not in seen else None)
        seen.add(name)
    ax.set_xscale("log")
    ax.set_xlabel("noise level r at the switch (prompt A before, prompt B after)")
    ax.set_ylabel("P(result classified as A)")
    ax.set_title("Prompt switch: how late can B still take over?", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    leaves = [x for x in LEAVES if any(x == a for a, _ in commit)]
    cond = []
    for i, x in enumerate(leaves):
        for y in leaves[i + 1:]:
            v = [commit.get((x, y), np.nan), commit.get((y, x), np.nan)]
            cond.append(np.nanmean(v))
    cond = np.array(cond)
    # a late commitment (small r_commit) means the leaves stay interchangeable longer: merge them first
    if len(leaves) > 1 and np.all(np.isfinite(cond)):
        Z = linkage(cond, method="average")
        dendrogram(Z, labels=leaves, ax=ax2, color_threshold=0, above_threshold_color="k")
        ax2.set_ylabel("symmetrised r_commit (average linkage)")
        ax2.set_title("Commitment tree from prompt switching", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "switch.png"), dpi=120)
    plt.close(fig)
    return commit


def strip(cells, rows_spec, title, out):
    """cells: {(row, col): (path, caption)}; rows_spec: [(row_key, row_label)]; columns in insertion order."""
    cols = list(dict.fromkeys(c for _, c in cells))
    fig, axes = plt.subplots(len(rows_spec), len(cols), figsize=(1.55 * len(cols) + 1.8, 1.75 * len(rows_spec) + 0.6),
                             squeeze=False)
    for i, (rk, rl) in enumerate(rows_spec):
        for j, ck in enumerate(cols):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if (rk, ck) in cells and os.path.exists(cells[(rk, ck)][0]):
                path, cap = cells[(rk, ck)]
                ax.imshow(Image.open(path))
                ax.set_xlabel(cap, fontsize=7)
            else:
                ax.axis("off")
            if i == 0:
                ax.set_title(ck, fontsize=8)
            if j == 0:
                ax.set_ylabel(rl, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_strip_A(rows, d):
    s = str(args.seed)
    top = {(r["leaf"], r["rev"], r["i"]): r for r in rows if r["seed"] == s and r["rep"] == "0"}
    idx = sorted({int(r["i"]) for r in rows if r["rev"] != "none"}, reverse=True)  # low noise first
    spec = [(("helicopter", "uncond"), 'helicopter\nrev ""'), (("cat", "uncond"), 'cat\nrev ""'),
            (("labrador", "uncond"), 'labrador\nrev ""'), (("labrador", "dog"), 'labrador\nrev "dog"'),
            (("poodle", "dog"), 'poodle\nrev "dog"')]
    cells = {}
    for (leaf, rev), _ in spec:
        c = top.get((leaf, "none", "50"))
        cells[((leaf, rev), "clean")] = (os.path.join(d, "img", f"A_{leaf}_clean_s{s}.png"), c["top"] if c else "")
        for i in idx:
            row = top.get((leaf, rev, str(i)))
            if row:
                cells[((leaf, rev), f"r={float(row['r']):.2g}")] = (
                    os.path.join(d, "img", f"A_{leaf}_{rev}_i{i}_s{s}.png"), row["top"])
    strip(cells, spec, f"Forward-reverse, seed {s}: noise the source to r, denoise with the reverse prompt "
                       "(caption: CLIP top label)", os.path.join(FIG, "strip_A.png"))


def fig_strip_B(rows, d):
    s = str(args.seed)
    top = {(r["a"], r["b"], r["i"]): r for r in rows if r["seed"] == s}
    idx = sorted({int(r["i"]) for r in rows})  # early switch (high noise) first
    spec = [(("labrador", "poodle"), "labrador →\npoodle"), (("labrador", "cat"), "labrador →\ncat"),
            (("labrador", "helicopter"), "labrador →\nhelicopter"), (("cat", "labrador"), "cat →\nlabrador"),
            (("helicopter", "cat"), "helicopter →\ncat")]
    cells = {}
    for (a, b), _ in spec:
        for i in idx:
            row = top.get((a, b, str(i)))
            if row:
                cells[((a, b), f"r={float(row['r']):.2g}")] = (
                    os.path.join(d, "img", f"B_{a}_to_{b}_i{i}_s{s}.png"), row["top"])
    strip(cells, spec, f"Prompt switch, seed {s}: prompt A until the switch at noise r, then prompt B "
                       "(caption: CLIP top label)", os.path.join(FIG, "strip_B.png"))


if __name__ == "__main__":
    toy_path = os.path.join(HERE, "critical_windows_toy.json")
    toy = json.load(open(toy_path)) if os.path.exists(toy_path) else None
    A_ode, A_sde = read(os.path.join(args.root, "A_ode", "windows_A.csv")), read(os.path.join(args.root, "A_sde", "windows_A.csv"))
    B = read(os.path.join(args.root, "B", "windows_B.csv"))
    if A_ode:
        ret = retention(A_ode)
        fig_retention(ret, toy)
        fig_strip_A(A_ode, os.path.join(args.root, "A_ode"))
        print("r_half (DDIM):")
        for (leaf, rev, lv), (rs, ys, c) in sorted(ret.items()):
            if rev in REVS_FOR[lv]:
                print(f"  {leaf:<10} rev {rev:<7} {LEVEL_NAME[lv]:<18} clean {c:.2f} plateau {ys[-1]:.2f} "
                      f"r_half {r_half(rs, ys, c):.3f}")
        if A_sde:
            ret_s = retention(A_sde)
            fig_ode_sde(ret, ret_s)
            print("r_half (eta = 1), reverse prompt \"\":")
            for (leaf, rev, lv), (rs, ys, c) in sorted(ret_s.items()):
                if rev == "uncond":
                    print(f"  {leaf:<10} {LEVEL_NAME[lv]:<18} r_half {r_half(rs, ys, c):.3f}"
                          f"   (DDIM {r_half(*ret[(leaf, rev, lv)]):.3f})")
    if B:
        commit = fig_switch(B)
        fig_strip_B(B, os.path.join(args.root, "B"))
        print("r_commit (P(A) = 1/2):")
        for (a, b), v in sorted(commit.items()):
            print(f"  {a:>10} -> {b:<10} {v:.3f}")
    print("figures in", FIG)
