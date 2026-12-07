"""kappa x onset example figures from an onset sweep's saved example strips (no new sampling).

onset.py saves examples_<protocol>_<smoother>.png: rows = onsets (small -> large), 8 fixed trials per row. This
script crops those tiles (lossless: 3x nearest upscale of 28x28) and lays out, for one trial at a time,
    rows    = smoothing strength: exact ESF (no smoothing), S-PL kappa = 0.25, 0.5, 1, 2 [, learned UNet with --net]
    columns = onset r0 = sqrt(t0), increasing to the right
with labels on both sides (kappa left and right, r0 on top and t0 on the bottom), the start image on the left (nd
protocol), each row's t0* outlined, and the exact-ESF critical windows r_half_fine / r_half_coarse marked.

    python experiments/fmnist/kappa_onset_grid.py --onset_dir experiments/sd_out/fmnist/<run>/onset_paired
    python experiments/fmnist/kappa_onset_grid.py --onset_dir ... --cols 0 3 6 --net --protocol switch
Writes <onset_dir>/kappa_onset_<protocol>_col<j>.png.
"""

import argparse
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from PIL import Image

from esf import load_reference

p = argparse.ArgumentParser()
p.add_argument("--onset_dir", required=True)
p.add_argument("--protocol", choices=["nd", "switch"], default="nd")
p.add_argument("--cols", type=int, nargs="+", default=None,
               help="example columns (0-7) to plot; default one per class")
p.add_argument("--net", action="store_true", help="add the learned-UNet row")
p.add_argument("--all_seeds", action="store_true",
               help="switch protocol: one figure per saved noise seed (default: one figure, the most-smoothed seed)")
p.add_argument("--no_match", action="store_true", help="omit the red nearest-training-image match % on each tile")
p.add_argument("--fg", type=float, default=0.1, help="match %: foreground threshold (intensity in [0, 1])")
p.add_argument("--tol", type=float, default=0.1, help="match %: a pixel matches if |x - y_NN| < tol")
a = p.parse_args()

S = json.load(open(os.path.join(a.onset_dir, "summary.json")))
names, k, n, seed = S["classes"], len(S["classes"]), S["args"]["n"], S["args"]["seed"]
kappas = S["args"]["kappa"]
win, best = S["windows"], S["best"][a.protocol]
rows = [r for r in csv.DictReader(open(os.path.join(a.onset_dir, f"onset_{a.protocol}.csv")))
        if float(r["mem_tol"]) == S["args"]["mem_tol"][0]]
r0s = sorted({float(r["r0"]) for r in rows if r["smoother"] == "esf"})
r0s_plot = r0s  # the switch protocol also has r0 = 80 ("smooth throughout")

# the 8 example trials onset.py saved: ex_idx over the stratified starts (classes in blocks of ceil(n/k))
ex_idx = torch.linspace(0, n - 1, 8).long()
per = (n + k - 1) // k
col_class = [min(int(i) // per, k - 1) for i in ex_idx]
if a.cols is not None:
    cols = a.cols
elif a.protocol == "nd":  # one start per class
    cols = [next(j for j in range(8) if col_class[j] == c) for c in range(k)]
else:  # unconditional: all 8 noise seeds, or (default) the one chosen below once match_pct exists
    cols = list(range(8))
pick_note = ""
abbr = [("".join(w[0] for w in n.split()).upper() if " " in n else n[:2]).replace("/", "") for n in names]

starts_img = None
Y, labels = load_reference(S["class_idx"], S["args"]["n_ref"], seed)  # the ESF's training set
Yf = ((Y[:, 0, 2:-2, 2:-2] + 1) / 2).clamp(0, 1).reshape(len(Y), -1)  # [N, 784] in [0, 1]


def match_pct(img):
    """Pixel-based top match: nearest training image by L2 (over all classes); among pixels that are foreground
    (> fg) in either image, the % whose intensities differ by < tol. 100 = an exact training image.
    Also returns the nearest image's class (the mode the sample landed in)."""
    t = torch.from_numpy(np.ascontiguousarray(img)).reshape(1, -1).float()
    i = torch.cdist(t, Yf).argmin()
    y = Yf[i]
    fg = (t[0] > a.fg) | (y > a.fg)
    return 100.0 * ((t[0] - y).abs() < a.tol)[fg].float().mean().item(), int(labels[i])


def stamp(ax, img):
    if not a.no_match:
        pct, c = match_pct(img)
        ax.text(1.0, 1.0, f"{pct:.0f}%", color="red", fontsize=8, fontweight="bold", ha="left", va="top",
                transform=ax.transData)
        ax.text(1.0, 26.5, abbr[c], color="#17becf", fontsize=7, fontweight="bold", ha="left", va="bottom",
                transform=ax.transData)


if a.protocol == "nd":  # reproduce onset.py's starts to show the start image
    g = torch.Generator().manual_seed(seed)
    starts = torch.cat([torch.nonzero(labels == c).flatten()[torch.randperm(int((labels == c).sum()), generator=g)][:per]
                        for c in range(k)])[:n]
    starts_img = [((Y[starts[i], 0, 2:-2, 2:-2] + 1) / 2).clamp(0, 1).numpy() for i in ex_idx]

smoothers = [("esf", "no smoothing\n(exact ESF)")] + [(f"spl_k{kp:g}", f"S-PL\nκ = {kp:g}") for kp in kappas]
if a.net:
    smoothers.append(("net", "learned\n(UNet)"))
strips = {s: np.asarray(Image.open(os.path.join(a.onset_dir, f"examples_{a.protocol}_{s}.png")).convert("L"),
                        dtype=np.float32) / 255 for s, _ in smoothers}


def tile(strip, row, col):
    y, x = (2 + row * 30) * 3, (2 + col * 30) * 3
    return strip[y:y + 84:3, x:x + 84:3]


def frac(v, edges):
    """Position of value v on the log-onset axis, in column units (0 = centre of first column)."""
    lv, le = math.log(v), [math.log(e) for e in edges]
    if lv <= le[0] or lv >= le[-1]:
        return None
    i = max(j for j in range(len(le)) if le[j] <= lv)
    return i + (lv - le[i]) / (le[i + 1] - le[i])


if a.protocol == "switch" and a.cols is None and not a.all_seeds:
    # one unconditional figure: the seed whose S-PL outputs sit farthest from the training set (lowest mean match %)
    spl = [sname for sname, _ in smoothers if sname.startswith("spl")]
    score = [np.mean([match_pct(tile(strips[sname], r, c))[0] for sname in spl for r in range(len(r0s))]) for c in range(8)]
    cols = [int(np.argmin(score))]
    pick_note = f" — noise seed {cols[0]}, the most-smoothed of 8 (mean match {score[cols[0]]:.0f}%)"
    print("[grid] mean S-PL match % per seed: " + " ".join(f"{v:.0f}" for v in score))

for col in cols:
    nr, nc = len(smoothers), len(r0s_plot)
    lead = 2 if starts_img else 0  # start image + a spacer column for the left labels
    fig = plt.figure(figsize=(1.0 * nc + (2.9 if lead else 0) + 2.6, 1.05 * nr + 1.6))
    left, right, top, bottom = 1.25 / fig.get_figwidth(), 1 - 1.25 / fig.get_figwidth(), 1 - 0.95 / fig.get_figheight(), 0.7 / fig.get_figheight()
    gs = fig.add_gridspec(nr, nc + lead, left=left, right=right, top=top, bottom=bottom, wspace=0.06, hspace=0.08,
                          width_ratios=([1.1, 1.6] if lead else []) + [1] * nc)
    for i, (s, label) in enumerate(smoothers):
        b = best.get(s) or {}
        for j, r0 in enumerate(r0s_plot):
            ax = fig.add_subplot(gs[i, j + lead])
            im = tile(strips[s], r0s.index(r0), col)
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            stamp(ax, im)
            ax.set_xticks([]), ax.set_yticks([])
            star = s != "esf" and b and abs(b["r0"] - r0) < 1e-6
            for sp in ax.spines.values():
                sp.set_visible(bool(star))
                if star:
                    sp.set_edgecolor("#d62728"), sp.set_linewidth(2.5)
            if i == 0:
                ax.set_title(f"{r0:.2f}" if r0 < 79 else f"{r0:.0f}\n(throughout)", fontsize=8)
            if i == nr - 1:
                ax.set_xlabel(f"{r0 * r0:.2g}", fontsize=7)
            if j == 0:
                ax.set_ylabel(label, fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
            if j == nc - 1:
                ax.yaxis.set_label_position("right")
                ax.set_ylabel(label, fontsize=9, rotation=0, ha="left", va="center", labelpad=8)
        if lead and i == 0:
            fig.add_subplot(gs[0, 1]).axis("off")
            ax0 = fig.add_subplot(gs[0, 0])  # aligned with the exact-ESF row, which returns the start at small r0
            ax0.imshow(starts_img[col], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            stamp(ax0, starts_img[col])
            ax0.set_xticks([]), ax0.set_yticks([])
            ax0.set_title(f"start\n({names[col_class[col]]})", fontsize=9)
    # critical-window markers between columns
    axes0 = [ax for ax in fig.axes[:nc]]  # first row's onset axes, in column order (added before the start axes)
    xs = [ax.get_position().x0 + ax.get_position().width / 2 for ax in axes0]
    for key, ls, txt in [("r_half_fine", ":", "r½ fine"), ("r_half_coarse", "--", "r½ class"), ("r_half_group", "-.", "r½ group")]:
        f = frac(win[key], r0s_plot) if win.get(key) else None
        if f is None:
            continue
        x = xs[int(f)] + (f - int(f)) * (xs[min(int(f) + 1, nc - 1)] - xs[int(f)])
        fig.add_artist(Line2D([x, x], [bottom - 0.02, top + 0.01], ls=ls, color="#1f77b4", lw=1.3))
        fig.text(x, top + 0.075, f"{txt} = {win[key]:.2f}", ha="center", fontsize=8, color="#1f77b4")
    xc = (xs[0] + xs[-1]) / 2
    fig.text(xc, top + 0.035, "onset  r₀ = √t₀", ha="center", fontsize=9)
    fig.text(xc, 0.012, "onset  t₀  (VE time)", ha="center", fontsize=9)
    if not a.no_match:
        fig.text(0.01, 0.034, "cyan = class of that nearest training image (" +
                 ", ".join(f"{b} = {n}" for b, n in zip(abbr, names)) + ")", fontsize=7.5, color="#17becf", ha="left")
        fig.text(0.01, 0.012, f"red % = pixel match to the nearest training image (L2 over all {len(Y)}): share of foreground "
                 f"pixels (> {a.fg:g}) within ±{a.tol:g}; 100% = a training image", fontsize=7.5, color="red", ha="left")
    what = "unconditional: start from noise σ=80, exact ESF until t₀, then S-PL" if a.protocol == "switch" else "start at a training image, noise to r₀, then S-PL"
    grp = " | ".join(" / ".join(g) for g in S["scales"]["groups"]) if "groups" in S["scales"] else " / ".join(names)
    fig.suptitle(f"{grp}: κ × onset — {what}{pick_note}   (red box = t₀* "
                 f"= argmax I s.t. L_coarse ≤ {S['args']['eps']})", fontsize=10, y=0.995)
    path = os.path.join(a.onset_dir, f"kappa_onset_{a.protocol}_{'col' if a.protocol == 'nd' else 'seed'}{col}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"[grid] {path}  (column {col}" + (f": {names[col_class[col]]})" if a.protocol == "nd" else ", noise seed)"))
