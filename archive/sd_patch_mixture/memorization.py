"""Memorization score for the ramp gate: how close is each mixture sample to a pure-prompt sample?

The pure-prompt samples (gates A / B, same seed) play the role of training points: a memorizing
score reproduces one of them, a smoothing score lands between.  Per image:
    d_mem  = min(RMS(img, A_seed), RMS(img, B_seed))   at 128 px, in [0, 1] pixel units
    purity = max(frac of final-lam patches committed to A, to B)   (1 = whole image one class)
Prints a table of means over seeds, and draws a figure: prompt pair (rows) x
[A only, B only, w = 0 at each patch size, w = inf] (columns).

    python archive/sd_patch_mixture/memorization.py --onset 0.0 --seeds 0 1
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [("cat_dog", "a photo of a cat", "a photo of a dog"),
         ("retriever_husky", "a photo of a golden retriever", "a photo of a husky")]

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.join(HERE, "sd_out", "memorization"))
p.add_argument("--widths", nargs="+", default=["0.0", "0.1", "0.25", "0.5", "1.0", "2.0", "inf"])
p.add_argument("--patches", type=int, nargs="+", default=[64, 16, 8, 4])
p.add_argument("--onsets", nargs="+", default=["0.0", "0.3"])
p.add_argument("--n_seeds", type=int, default=8)
p.add_argument("--onset", default="0.0", help="onset for the figure")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="seeds for the figure")
args = p.parse_args()


def load(pair, tag, size=128):
    path = os.path.join(args.root, pair, tag + ".png")
    return np.asarray(Image.open(path).resize((size, size)), dtype=np.float32) / 255


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def ref(pair, g, s, size=128):
    return load(pair, f"ref/{g}_P8_k0.0_on0.0_s{s}", size)


def score(pair, tag, s):
    img = load(pair, tag)
    dA, dB = rms(img, ref(pair, "A", s)), rms(img, ref(pair, "B", s))
    lam = np.load(os.path.join(args.root, pair, tag + "_lam.npy"))
    return min(dA, dB), max((lam >= 0.95).mean(), (lam <= 0.05).mean())


def table():
    for pair, _, _ in PAIRS:
        gap = np.mean([rms(ref(pair, "A", s), ref(pair, "B", s)) for s in range(args.n_seeds)])
        print(f"\n== {pair}: d_mem (purity), mean over {args.n_seeds} seeds; RMS(A, B) = {gap:.3f}")
        for on in args.onsets:
            print(f"  onset {on:4}" + "".join(f"{'P' + str(P):>15}" for P in args.patches))
            for w in args.widths:
                cells = []
                for P in args.patches:
                    sc = [score(pair, f"ramp_P{P}_w{w}_on{on}_s{s}", s) for s in range(args.n_seeds)]
                    d, pu = np.mean(sc, 0)
                    cells.append(f"{d:.3f} ({pu:.2f})")
                print(f"    w={w:5}" + "".join(f"{c:>15}" for c in cells))


def figure():
    cols = [("A only", None, "A"), ("B only", None, "B")] + \
           [(f"w = 0, patch {P}", P, "0.0") for P in args.patches] + [("w = ∞ (avg)", 8, "inf")]
    n_s = len(args.seeds)
    fig, axes = plt.subplots(len(PAIRS), len(cols), figsize=(2.4 * n_s * len(cols) + 1.6, 2.7 * len(PAIRS) + 0.7),
                             squeeze=False)
    for i, (pair, pa, pb) in enumerate(PAIRS):
        for j, (title, P, w) in enumerate(cols):
            if P is None:
                imgs = [ref(pair, w, s, 512) for s in args.seeds]
                label = "reference"
            else:
                tags = [f"ramp_P{P}_w{w}_on{args.onset}_s{s}" for s in args.seeds]
                imgs = [load(pair, t, 512) for t in tags]
                d, pu = np.mean([score(pair, t, s) for t, s in zip(tags, args.seeds)], 0)
                label = f"d_mem {d:.3f}, purity {pu:.2f}"
            ax = axes[i, j]
            ax.imshow(np.concatenate(imgs, 1))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(label, fontsize=9)
            if i == 0:
                ax.set_title(title, fontsize=12, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f'"{pa}"\nvs\n"{pb}"', fontsize=10, rotation=0, ha="right", va="center", labelpad=8)
    seeds = ", ".join(map(str, args.seeds))
    fig.suptitle(f"Memorization: ramp gate at w = 0 (hard) by patch size vs pure-prompt samples, "
                 f"onset {args.onset}, seeds {seeds}", fontsize=12)
    fig.tight_layout()
    out = os.path.join(args.root, "figures", f"memorization_on{args.onset}_s{''.join(map(str, args.seeds))}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    table()
    figure()
