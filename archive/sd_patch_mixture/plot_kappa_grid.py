"""Figure: prompt pair (rows) x gate knob (columns): kappa for the S-PL gate, or width for the ramp gate.

Reads the PNGs and summary.csv written by sd_patch_mixture.py into sd_out/<pair>/.
Each cell is the image (several seeds side by side if --seeds lists more than one) with the
mean fraction of bridge patches underneath.

    python archive/sd_patch_mixture/plot_kappa_grid.py --patch 8 --onset 0.5 --seeds 0
    python archive/sd_patch_mixture/plot_kappa_grid.py --all          # one figure per (patch, onset)
    python archive/sd_patch_mixture/plot_kappa_grid.py --root sd_out/knob --gate ramp \
        --values 0 0.5 1 2 4 8 16 inf --onset 0.0 --seeds 0 1
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [  # (subdir of sd_out, prompt A, prompt B)
    ("cat_dog", "a photo of a cat", "a photo of a dog"),
    ("retriever_husky", "a photo of a golden retriever", "a photo of a husky"),
]

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.join(HERE, "sd_out"))
p.add_argument("--gate", choices=["spl", "ramp", "splt"], default="spl", help="spl / splt: columns are kappa, ramp: width")
p.add_argument("--onr", action="store_true", help="tags use r-onsets (onr...) from --onset_r runs")
p.add_argument("--values", "--kappa", type=float, nargs="+", default=[0.5, 1.2, 2.0])
p.add_argument("--patch", type=int, default=8)
p.add_argument("--onset", type=float, default=0.5)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--pairs", nargs="+", default=None, metavar="DIR|PROMPT_A|PROMPT_B",
               help="rows to draw (default: cat_dog and retriever_husky)")
p.add_argument("--refs", action="store_true", help="add prompt-A-only / prompt-B-only columns at the ends (<pair>/ref/)")
p.add_argument("--all", action="store_true", help="one figure for every (patch, onset) found in summary.csv")
p.add_argument("--out", default=None, help="output path (default: <root>/figures/kappa_grid_P<patch>_on<onset>.png)")
args = p.parse_args()
if args.pairs:
    PAIRS = [tuple(x.split("|")) for x in args.pairs]


def load_summary(pair):
    with open(os.path.join(args.root, pair, "summary.csv")) as fh:
        return {r["tag"]: r for r in csv.DictReader(fh)}


summaries = {pair: load_summary(pair) for pair, _, _ in PAIRS}


def figure(patch, onset, out):
    kappas = sorted(args.values)
    sym, kn = ("w", "w") if args.gate == "ramp" else ("κ", "k")
    on = "onr" if args.onr else "on"
    cols = (["A"] if args.refs else []) + kappas + (["B"] if args.refs else [])
    n_r, n_c, n_s = len(PAIRS), len(cols), len(args.seeds)
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.6 * n_s * n_c + 1.6, 2.9 * n_r + 0.6), squeeze=False)
    for i, (pair, pa, pb) in enumerate(PAIRS):
        for j, k in enumerate(cols):
            if k in ("A", "B"):
                imgs = [np.array(Image.open(os.path.join(args.root, pair, "ref", f"{k}_P8_k0.0_on0.0_s{s}.png")))
                        for s in args.seeds]
                ax = axes[i, j]
                ax.imshow(np.concatenate(imgs, 1))
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_xlabel("reference (one prompt alone)", fontsize=9)
                if i == 0:
                    ax.set_title(f"{k} only", fontsize=13, fontweight="bold")
                if j == 0:
                    ax.set_ylabel(f'"{pa}"\nvs\n"{pb}"', fontsize=10, rotation=0, ha="right", va="center", labelpad=8)
                continue
            tags = [f"{args.gate}_P{patch}_{kn}{k}_{on}{onset}_s{s}" for s in args.seeds]
            imgs = [np.array(Image.open(os.path.join(args.root, pair, t + ".png"))) for t in tags]
            bridge = np.mean([float(summaries[pair][t]["frac_bridge"]) for t in tags])
            ax = axes[i, j]
            ax.imshow(np.concatenate(imgs, 1))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(f"bridge patches {bridge:.2f}", fontsize=9)
            if i == 0:
                label = "∞ (avg)" if k == float("inf") else (f"{k:g} (hard)" if k == 0 and args.gate != "spl" else f"{k:g}")
                ax.set_title(f"{sym} = {label}", fontsize=13, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f'"{pa}"\nvs\n"{pb}"', fontsize=10, rotation=0, ha="right", va="center", labelpad=8)
    seeds = ", ".join(map(str, args.seeds))
    name = {"spl": "S-PL gate", "ramp": "ramp gate (half-width w in u units)",
            "splt": "time-dependent S-PL gate (half-width κ·r_t/r_ref)"}[args.gate]
    fig.suptitle(f"{name}, patch {patch} (latent px), onset {onset}, seed{'s' * (n_s > 1)} {seeds}", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(out)


def default_out(patch, onset):
    knob = {"spl": "kappa", "ramp": "width", "splt": "kappa_t"}[args.gate]
    return args.out or os.path.join(args.root, "figures", f"{knob}_grid_P{patch}_on{onset}.png")


if args.all:
    rows = summaries[PAIRS[0][0]].values()
    combos = sorted({(int(r["patch"]), float(r["onset"])) for r in rows if r["gate"] == args.gate})
    for patch, onset in combos:
        args.out = None
        figure(patch, onset, default_out(patch, onset))
else:
    figure(args.patch, args.onset, default_out(args.patch, args.onset))
