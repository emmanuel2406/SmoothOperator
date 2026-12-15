"""Protocol C evaluation (EXPERIMENTS.md 4.3): does smoothing started at noise r_0 leak across tree levels?

Reads the PNGs + summary.csv that sd_patch_mixture.py --onset_r wrote for one prompt pair, and scores
every image with CLIP ViT-B/32 zero-shot:
  whole image over {helicopter, cat, labrador, poodle, other dog, other}  -> top label
  whole image over {prompt A, prompt B}                                    -> ambiguous if 0.3 < p_A < 0.7
  4 x 4 tiles of 128 px over {prompt A, prompt B}                          -> fraction of ambiguous tiles
Writes <dir>/clip_eval.csv (one row per image), prints a table by (gate, onset), and draws
<dir>/protocol_c.png (metrics against r_0) and <dir>/protocol_c_grid.png (seed images).

    python archive/sd_patch_mixture/protocol_c_eval.py sd_out/protocol_c/lab_poodle \
        --prompt_a "a photo of a labrador retriever" --prompt_b "a photo of a poodle" --marks 1.59 2.12
"""

import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", os.path.join(_REPO, ".cache", "huggingface"))

import argparse
import csv
import math
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

LABELS = {
    "helicopter": "a photo of a helicopter", "cat": "a photo of a cat",
    "labrador": "a photo of a labrador retriever", "poodle": "a photo of a poodle",
    "other_dog": "a photo of a dog of another breed", "other": "a photo of an object or a scene",
}
DOG = {"labrador", "poodle", "other_dog"}

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--prompt_a", required=True)
p.add_argument("--prompt_b", required=True)
p.add_argument("--marks", type=float, nargs="*", default=[], help="r values to mark (e.g. measured r_commit)")
p.add_argument("--mark_names", nargs="*", default=["breed r_commit", "cat/dog r_commit"])
p.add_argument("--tiles", type=int, default=4)
p.add_argument("--seed", type=int, default=0, help="seed for the image grid")
p.add_argument("--x", choices=["onset", "kappa"], default="onset", help="sweep variable for the table, plot and grid")
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


@torch.no_grad()
def probs(images, texts):
    out = []
    for k in range(0, len(images), 64):
        inp = proc(text=texts, images=images[k:k + 64], return_tensors="pt", padding=True).to(dev)
        out.append(clip(**inp).logits_per_image.softmax(-1).cpu())
    return torch.cat(out).numpy()


rows = list(csv.DictReader(open(os.path.join(args.dir, "summary.csv"))))
imgs = [Image.open(os.path.join(args.dir, r["tag"] + ".png")).convert("RGB") for r in rows]
whole = probs(imgs, list(LABELS.values()))
pair = probs(imgs, [args.prompt_a, args.prompt_b])[:, 0]
T = args.tiles
tiles = []
for im in imgs:
    w = im.size[0] // T
    tiles += [im.crop((x * w, y * w, (x + 1) * w, (y + 1) * w)) for y in range(T) for x in range(T)]
tile_pa = probs(tiles, [args.prompt_a, args.prompt_b])[:, 0].reshape(len(imgs), T * T)

labs = list(LABELS)
out_rows = []
for r, pw, pa, tp in zip(rows, whole, pair, tile_pa):
    top = labs[int(pw.argmax())]
    out_rows.append(dict(tag=r["tag"], gate=r["gate"], kappa=r["kappa"], width=r["width"], onset=r["onset"], seed=r["seed"],
                         top=top, p_pair_A=round(float(pa), 4), whole_ambiguous=int(0.3 < pa < 0.7),
                         tiles_A=round(float((tp >= 0.7).mean()), 4), tiles_B=round(float((tp <= 0.3).mean()), 4),
                         tiles_ambiguous=round(float(((tp > 0.3) & (tp < 0.7)).mean()), 4),
                         **{f"p_{k}": round(float(v), 4) for k, v in zip(labs, pw)}))
with open(os.path.join(args.dir, "clip_eval.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)


def cond_name(r):
    if r["gate"] == "soft":
        return "soft (exact, no smoothing)"
    if r["gate"] == "splt":
        return "time-dependent S-PL"
    return {"hard": "hard (memorize)", "avg": "avg (w = inf)"}.get(r["gate"], f"ramp w = {float(r['width']):g}")


groups = defaultdict(list)
for r in out_rows:
    groups[(cond_name(r), float(r[args.x]))].append(r)

pa_short, pb_short = args.prompt_a.replace("a photo of a ", ""), args.prompt_b.replace("a photo of a ", "")
print(f"\n== {args.dir}: {pa_short} vs {pb_short}  (means over seeds)")
hdr = f"{'condition':<28} {args.x:>8} {'n':>3} {'non-dog':>8} {'cat':>5} {'dog':>5} {'lab':>5} {'poodle':>6} " \
      f"{'whole amb':>9} {'tile amb':>8}"
print(hdr)
summary = {}
for (name, onset), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    m = lambda f: float(np.mean([f(r) for r in rs]))
    stats = dict(nondog=m(lambda r: r["top"] not in DOG), cat=m(lambda r: r["top"] == "cat"),
                 dog=m(lambda r: r["top"] in DOG), lab=m(lambda r: r["top"] == "labrador"),
                 poodle=m(lambda r: r["top"] == "poodle"), whole_amb=m(lambda r: r["whole_ambiguous"]),
                 tile_amb=m(lambda r: r["tiles_ambiguous"]))
    summary[(name, onset)] = stats
    print(f"{name:<28} {onset:8.3g} {len(rs):3d} {stats['nondog']:8.2f} {stats['cat']:5.2f} {stats['dog']:5.2f} "
          f"{stats['lab']:5.2f} {stats['poodle']:6.2f} {stats['whole_amb']:9.2f} {stats['tile_amb']:8.2f}")

# --- metrics against onset
conds = sorted({n for n, _ in summary if not n.startswith("soft")})
soft = next((v for (n, _), v in summary.items() if n.startswith("soft")), None)
fin = sorted({o for _, o in summary if math.isfinite(o)})
xmax = max(fin) * 2.5 if fin else 10
xpos = lambda o: xmax if not math.isfinite(o) else o
metrics = [("nondog", "fraction of images not a dog"), ("cat", "fraction classified cat"),
           ("whole_amb", f"whole image ambiguous ({pa_short} vs {pb_short})"), ("tile_amb", "fraction of ambiguous 128 px tiles")]
fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
for ax, (key, label) in zip(axes, metrics):
    for c, col in zip(conds, ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]):
        pts = sorted((xpos(o), v[key]) for (n, o), v in summary.items() if n == c)
        ax.plot(*zip(*pts), "-o", color=col, ms=4, label=c)
    if soft:
        ax.axhline(soft[key], color="k", ls=":", lw=1, label="soft, no smoothing")
    for mk, mn, ls in zip(args.marks, args.mark_names, ["--", "-."]):
        ax.axvline(mk, color="grey", ls=ls, lw=1, label=mn)
    ax.set_xscale("log")
    ax.set_xlabel("smoothing onset r_0 (right edge: from the start)" if args.x == "onset"
                  else "κ (half-width κ·r_t/r_ref; right edge: κ = ∞, avg)")
    ax.set_title(label, fontsize=10)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.suptitle(f"Protocol C: {pa_short} vs {pb_short}, soft gate before r_0, smoothed gate after "
             f"({len(next(iter(groups.values())))} seeds)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(args.dir, "protocol_c.png"), dpi=120)
plt.close(fig)

# --- image grid for one seed: rows = condition, columns = onset (ascending, then 'start')
s = str(args.seed)
by = {(cond_name(r), float(r[args.x])): r for r in out_rows if r["seed"] == s}
onsets = sorted({o for _, o in by if not math.isnan(o)}, key=lambda o: (not math.isfinite(o), o))
onsets = [o for o in onsets if any(n == c for c in conds for n, oo in by if oo == o)]
fig, axes = plt.subplots(len(conds), len(onsets) + 1, figsize=(1.9 * (len(onsets) + 1) + 1.5, 2.1 * len(conds) + 0.5),
                         squeeze=False)
soft_r = next((r for (n, _), r in by.items() if n.startswith("soft")), None)
for i, c in enumerate(conds):
    for j, o in enumerate([None] + onsets):
        ax = axes[i, j]
        ax.set_xticks([]), ax.set_yticks([])
        r = soft_r if o is None else by.get((c, o))
        if r is not None:
            ax.imshow(Image.open(os.path.join(args.dir, r["tag"] + ".png")).resize((256, 256)))
            ax.set_xlabel(f"{r['top']}  p_A={float(r['p_pair_A']):.2f}", fontsize=7)
        if i == 0:
            inf_name, sym = ("from start", "r0") if args.x == "onset" else ("∞ (avg)", "κ")
            ax.set_title("soft only" if o is None else (inf_name if not math.isfinite(o) else f"{sym} = {o:g}"),
                         fontsize=9)
        if j == 0:
            ax.set_ylabel(c, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
fig.suptitle(f"Protocol C, seed {s}: {pa_short} vs {pb_short} (caption: CLIP top label, p of {pa_short} vs {pb_short})",
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(args.dir, "protocol_c_grid.png"), dpi=110, bbox_inches="tight")
plt.close(fig)
print("figures:", os.path.join(args.dir, "protocol_c.png"), os.path.join(args.dir, "protocol_c_grid.png"))
