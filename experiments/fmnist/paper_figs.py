"""Paper figures (PNG, 300 dpi, no titles: captions go in LaTeX) for the FashionMNIST gain-cap experiments.

    PYTHONPATH=. .venv/bin/python experiments/fmnist/paper_figs.py --run experiments/sd_out/fmnist/s2c2

Inputs (all produced earlier, sampling was data-free; the classifier, test images and UMAP are offline evaluation):
  <run>/gaincap_prob/shard_*.pt, <run>/gaincap_prob/mixing/{mixing.csv,test_reference.json}   (cap_sweep, cap_mixing)
  <run>/gaincap/seed2056{,_late}/traj_*.pt, <run>/gaincap/umap_onset/projector.pkl              (cap_seed_gif)
  <run>/gaincap/outcomes_k0.25/p_shoe.pt, outcomes_k2/p_shoe.pt (optional)                     (cap_outcomes)
Writes <run>/paper_figs/:
  fig_mixing_between.png       (a) between-group index C vs onset per kappa, (b) change from uncapped, paired 95% CI
  fig_mixing_coarse_fine.png   between- and within-group indices on one (log) C axis, test-image references
  fig_mixing_kappa_ladder.png  the same seeds at onset 9 under uncapped D_theta and kappa = 2, 1, 0.5, 0.25
  fig_traj_grid_seed2056.png   seed 2056: endpoint per (kappa, onset)
  fig_traj_paths_seed2056.png  seed 2056: UMAP x and P(shoe) of D(x_t) along each path
  fig_traj_commitment.png      when uncapped paths commit, and how capped paths move after (if outcomes exist)
"""

import argparse
import csv
import glob
import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--seed", type=int, default=2056)
p.add_argument("--ladder_r0", type=float, default=8.99)
p.add_argument("--ladder_n", type=int, default=6)
p.add_argument("--only", nargs="*", default=None, help="figure names to make (default all)")
a = p.parse_args()

out = os.path.join(a.run, "paper_figs")
os.makedirs(out, exist_ok=True)
mixdir = os.path.join(a.run, "gaincap_prob", "mixing")
want = lambda name: a.only is None or name in a.only

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a9a", "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
KAPPAS = [0.25, 0.5, 1.0, 2.0]
BLUE = {0.25: "#0e3d7e", 0.5: "#1b64be", 1.0: "#338ced", 2.0: "#84b9f3"}  # stronger cap (smaller kappa) = darker
YELLOW = {0.25: "#7a5300", 0.5: "#b07c00", 1.0: "#dba600", 2.0: "#f0cf5a"}
GREEN = {0.25: "#0b5a2c", 0.5: "#18853f", 1.0: "#3aae5e", 2.0: "#8dd3a0"}
ONSET_LAB = lambda v: "thru" if v > 79 else f"{v:.2g}"


def onset_axis(ax, xs):
    ax.set_xscale("log")
    ax.set_xticks(list(xs[::2]) + ([80] if xs[-1] > 79 else []))
    ax.set_xticklabels([ONSET_LAB(v) for v in xs[::2]] + (["thru"] if xs[-1] > 79 else []))
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 1.25)
    ax.set_xlabel(r"onset $r_0=\sqrt{t_0}$ (cap on for $\sigma\leq r_0$)")
    ax.grid(axis="y", color=GRID, lw=0.6)


rows = list(csv.DictReader(open(os.path.join(mixdir, "mixing.csv"))))
col = lambda cell, key: np.array([float(r[key]) for r in rows if r["cell"] == cell])
xs = col("ref", "r0")

# ------------------------------------------------------------------ mixing: between groups
if want("fig_mixing_between"):
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.45))
    ref, lo, hi = (100 * col("ref", "C_between" + s) for s in ("", "_lo", "_hi"))
    ax[0].fill_between(xs, lo, hi, color=INK2, alpha=0.18, lw=0)
    ax[0].plot(xs, ref, color=INK2, lw=1.4, ls="--", label=r"uncapped $D_\theta$")
    ax[1].axhline(0, color=INK2, lw=1.0, ls="--")
    for kp in KAPPAS:
        c = f"cap_k{kp:g}"
        for j, key in enumerate(("C_between", "dC_between")):
            y, lo, hi = (100 * col(c, key + s) for s in ("", "_lo", "_hi"))
            ax[j].fill_between(xs, lo, hi, color=BLUE[kp], alpha=0.18, lw=0)
            ax[j].plot(xs, y, color=BLUE[kp], lw=1.4, marker="o", ms=2.8, mec="white", mew=0.5,
                       label=rf"$\kappa={kp:g}$")
    for j, (yl, t) in enumerate([(r"$C_{\mathrm{between}}\times 100$", "(a) shoes vs tops"),
                                 (r"$\Delta C_{\mathrm{between}}\times 100$ vs uncapped", "(b) paired with uncapped, same seeds")]):
        onset_axis(ax[j], xs)
        ax[j].set_ylabel(yl)
        ax[j].set_title(t, loc="left")
    ax[0].legend(frameon=False, loc="upper left", ncol=1)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(out, "fig_mixing_between.png"))
    plt.close(fig)

# ------------------------------------------------------------------ mixing: coarse vs fine on one scale
if want("fig_mixing_coarse_fine"):
    test = json.load(open(os.path.join(mixdir, "test_reference.json")))["C"]
    fams = [("between", "C_between", "shoes vs tops", BLUE, "o"),
            ("Sneaker-Sandal", "C_Sneaker-Sandal", "Sneaker vs Sandal", YELLOW, "s"),
            ("Shirt-Coat", "C_Shirt-Coat", "Shirt vs Coat", GREEN, "^")]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, ck, lab, rmp, mk in fams:
        if key != "between":
            ax.axhline(100 * test[key], color=rmp[1.0], lw=0.9, ls=":")
        for kp in KAPPAS:
            y, lo, hi = (100 * col(f"cap_k{kp:g}", ck + s) for s in ("", "_lo", "_hi"))
            ax.fill_between(xs, lo, hi, color=rmp[kp], alpha=0.16, lw=0)
            ax.plot(xs, y, color=rmp[kp], lw=1.1, marker=mk, ms=2.4, mec="white", mew=0.4)
    onset_axis(ax, xs)
    ax.set_yscale("log")
    ax.set_ylim(1.6, 75)
    ax.set_yticks([2, 3, 5, 10, 20])
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel(r"mixing index $C\times 100$ (log)")
    h = [Line2D([], [], color=rmp[0.25], marker=mk, ms=3, lw=1.2, label=lab) for _, _, lab, rmp, mk in fams]
    leg = ax.legend(handles=h, frameon=False, loc="upper left", ncol=3, fontsize=6.2, handlelength=1.6,
                    columnspacing=0.8)
    ax.add_artist(leg)
    ax.legend(handles=[Line2D([], [], color=INK2, lw=0.9, ls=":", label="same pair, held-out test images"),
                       Line2D([], [], color="none", label=r"darker = smaller $\kappa$")],
              frameon=False, loc="upper left", bbox_to_anchor=(0, 0.88), ncol=2, fontsize=6.2, handlelength=1.6,
              columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_mixing_coarse_fine.png"))
    plt.close(fig)

# ------------------------------------------------------------------ shard images (stored seeds) + probabilities
if want("fig_mixing_kappa_ladder") or want("fig_traj_grid_seed2056"):
    shards = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(a.run, "gaincap_prob", "shard_*.pt")))]
    S0 = shards[0]
    cells, onsets, classes = S0["cells"], np.array(S0["onsets"]), S0["classes"]
    n_keep = S0["img"].shape[2]
    img = torch.cat([s["img"] for s in shards], 2)  # [cells, onsets, n_stored, 28, 28]
    seeds_st = torch.cat([s["seeds"][:n_keep] for s in shards]).tolist()
    prob = torch.cat([s["prob"][:, :, :n_keep] for s in shards], 2).float()  # stored seeds only
    pshoe = prob[..., [classes.index("Sneaker"), classes.index("Sandal")]].sum(-1)  # [cells, onsets, n_stored]
    lab = lambda i, o, j: classes[int(prob[i, o, j].argmax())]

    def tile(ax, im, text=None):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if text:
            ax.set_xlabel(text, fontsize=5.6, labelpad=1.2, color=INK)

if want("fig_mixing_kappa_ladder"):
    o = int(np.argmin(abs(onsets - a.ladder_r0)))
    i25 = cells.index("cap_k0.25")
    m = 4 * pshoe * (1 - pshoe)
    score = m[i25, o] - m[0, o]  # most mixed at kappa = 0.25 relative to the same seed uncapped
    pick = torch.argsort(-score)[:a.ladder_n].tolist()
    order = ["ref", "cap_k2", "cap_k1", "cap_k0.5", "cap_k0.25"]
    fig, axes = plt.subplots(len(pick), len(order), figsize=(3.3, 0.78 * len(pick) + 0.25))
    for r, j in enumerate(pick):
        for c, cell in enumerate(order):
            i = cells.index(cell)
            tile(axes[r, c], img[i, o, j].numpy(), f"{lab(i, o, j)} · {pshoe[i, o, j]:.2f}")
            if r == 0:
                axes[r, c].set_title("uncapped" if cell == "ref" else rf"$\kappa={cell[5:]}$", fontsize=7.5)
        axes[r, 0].set_ylabel(f"seed {seeds_st[j]}", fontsize=6.5)
    fig.tight_layout(h_pad=0.35, w_pad=0.25)
    fig.savefig(os.path.join(out, "fig_mixing_kappa_ladder.png"))
    plt.close(fig)
    print(f"[paper] ladder at r0 = {onsets[o]:.2f}: seeds {[seeds_st[j] for j in pick]}")

if want("fig_traj_grid_seed2056"):
    j = seeds_st.index(a.seed)
    use_o = [k for k, v in enumerate(onsets) if v >= 1.4]
    order = ["ref", "cap_k0.25", "cap_k0.5", "cap_k1", "cap_k2"]
    fig, axes = plt.subplots(len(order), len(use_o), figsize=(6.9, 0.98 * len(order) + 0.25))
    for r, cell in enumerate(order):
        i = cells.index(cell)
        for c, o in enumerate(use_o):
            tile(axes[r, c], img[i, o, j].numpy(), f"{lab(i, o, j)} · {pshoe[i, o, j]:.2f}")
            if r == 0:
                axes[r, c].set_title("thru" if onsets[o] > 79 else f"{onsets[o]:.1f}", fontsize=7.5)
        axes[r, 0].set_ylabel(r"uncapped $D_\theta$" if cell == "ref" else rf"$\kappa={cell[5:]}$", fontsize=7.5)
    fig.tight_layout(h_pad=0.3, w_pad=0.2, rect=(0, 0.035, 1, 0.965))
    fig.text(0.5, 0.995, r"onset $r_0=\sqrt{t_0}$", ha="center", va="top", fontsize=8)
    fig.text(0.5, 0.0, r"under each image: classifier label $\cdot$ $P(\mathrm{shoe})$", ha="center", va="bottom",
             fontsize=7, color=INK2)
    fig.savefig(os.path.join(out, "fig_traj_grid_seed2056.png"))
    plt.close(fig)

# ------------------------------------------------------------------ seed 2056 along the path
if want("fig_traj_paths_seed2056"):
    import classifier as C  # noqa: E402
    clf, _ = C.load_classifier(a.run)
    cls = torch.load(sorted(glob.glob(os.path.join(a.run, "gaincap_prob", "shard_*.pt")))[0], weights_only=False)["classes"]
    shoe = [cls.index("Sneaker"), cls.index("Sandal")]
    proj = pickle.load(open(os.path.join(a.run, "gaincap", "umap_onset", "projector.pkl"), "rb"))
    g = os.path.join(a.run, "gaincap")
    cols = {3.05: "#7b2cbf", 4.37: "#d6457a", 8.99: "#f28c28", 12.90: "#d9b400"}
    paths = [(r"uncapped $D_\theta$", os.path.join(g, f"seed{a.seed}", "traj_uncapped.pt"), INK, "-")]
    for k, ls in ((0.25, "-"), (0.5, "--")):
        for r, c in cols.items():
            d = f"seed{a.seed}" if r < 8 else f"seed{a.seed}_late"
            paths.append((rf"$\kappa={k:g}$, $r_0={r:g}$", os.path.join(g, d, f"traj_k{k:g}_r{r:.2f}.pt"), c, ls))
    fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35))
    for labl, f, c, ls in paths:
        t = torch.load(f, weights_only=False)
        seq = torch.cat([t["denoised"], t["latents"][-1:]]).float()
        s = np.r_[t["sigmas"][:len(seq) - 1].numpy(), 0.0012]
        with torch.no_grad():
            pp = clf(seq.clamp(-1, 1)).softmax(1)[:, shoe].sum(1).numpy()
        x = np.asarray(proj.transform(seq.flatten(1)))[:, 0]
        kw = dict(color=c, ls=ls, lw=1.5 if c != INK else 2.0)
        ax[0].plot(s, x, label=labl, **kw)
        ax[1].plot(s, pp, **kw)
    for j in range(2):
        ax[j].set_xscale("log")
        ax[j].set_xlim(30, 0.001)
        ax[j].set_xlabel(r"$\sigma$ (sampling runs left $\to$ right)")
        ax[j].grid(axis="y", color=GRID, lw=0.6)
    ax[0].set_ylabel(r"UMAP $x$ of $D(x_t)$")
    import matplotlib.transforms as mt  # noqa: E402
    tr = mt.blended_transform_factory(ax[0].transAxes, ax[0].transData)
    ax[0].text(1.01, 9.0, "tops", transform=tr, fontsize=6.5, color=INK2, va="center")
    ax[0].text(1.01, -0.5, "shoes", transform=tr, fontsize=6.5, color=INK2, va="center")
    ax[0].set_title("(a) UMAP view", loc="left")
    ax[1].set_ylabel(r"$P(\mathrm{shoe}\mid D(x_t))$")
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].set_title("(b) classifier view", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="center left", bbox_to_anchor=(0.995, 0.5), fontsize=6.3)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(out, "fig_traj_paths_seed2056.png"))
    plt.close(fig)

# ------------------------------------------------------------------ commitment window and capped drift (cap_outcomes.py)
if want("fig_traj_commitment"):
    runs = {}
    for d in ("outcomes_k0.25", "outcomes_k2"):
        f = os.path.join(a.run, "gaincap", d, "p_shoe.pt")
        if os.path.exists(f):
            runs[d] = torch.load(f, weights_only=False)
    if not runs:
        print("[paper] no cap_outcomes.py output yet; skipping fig_traj_commitment")
    else:
        R = runs.get("outcomes_k0.25") or next(iter(runs.values()))
        sig = R["sigmas"][:-1].numpy()
        ref = R["p_shoe"]["ref"]
        own = ref[-1] >= 0.5
        other = lambda pp: torch.where(own, 1 - pp, pp)  # P(other coarse group), per seed
        fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.45), gridspec_kw={"width_ratios": [1, 1.15]})
        agree = ((ref[:-1] >= 0.5) == own).float().mean(1).numpy()
        ax[0].axvspan(6.27, 1.48, color=BLUE[1.0], alpha=0.12, lw=0)
        ax[0].text(3.05, 0.43, "onsets where\nmixing rises", ha="center", va="bottom", fontsize=6.3, color=BLUE[0.25])
        ax[0].plot(sig, agree, color=INK, lw=1.6, marker="o", ms=2.6)
        ax[0].axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax[0].set_xscale("log")
        ax[0].set_xlim(40, 0.3)
        ax[0].set_xlabel(r"$\sigma$ (sampling runs left $\to$ right)")
        ax[0].set_ylabel("$D(x_t)$ already in the\nfinal coarse group")
        ax[0].set_ylim(0.4, 1.02)
        ax[0].grid(axis="y", color=GRID, lw=0.6)
        ax[0].set_title(r"(a) uncapped $D_\theta$: commitment window", loc="left")
        # (b) outcomes of the paths whose D(x_t) reached the other group (sigma <= min(r0, 3))
        tabs = []
        for d in ("outcomes_k0.25", "outcomes_k2"):
            f = os.path.join(a.run, "gaincap", d, "outcomes.csv")
            if os.path.exists(f):
                tabs += list(csv.DictReader(open(f)))
        n = int(tabs[0]["n"])
        bars = [("uncapped", next(r for r in tabs if r["cell"] == "ref"))]
        bars += [(rf"$\kappa$=2" + "\n" + rf"$r_0$={float(r['r0']):g}", r) for r in tabs if r["cell"] == "cap_k2"]
        bars += [(rf"$\kappa$=0.25" + "\n" + rf"$r_0$={float(r['r0']):g}", r) for r in tabs if r["cell"] == "cap_k0.25"]
        segs = [("visited_other", "commit kept (crossed)", BLUE[0.25]),
                ("visited_hybrid", "partly undone (hybrid)", BLUE[1.0]),
                ("visited_own", "fully undone (boomerang)", "#c9c9c9")]
        xb = np.arange(len(bars))
        bottom = np.zeros(len(bars))
        for key, labl, c in segs:
            v = np.array([round(float(r[key]) * n) for _, r in bars])
            ax[1].bar(xb, v, bottom=bottom, color=c, width=0.68, label=labl, edgecolor="white", lw=0.5)
            bottom += v
        for x_, tot in zip(xb, bottom):
            ax[1].text(x_, tot + 0.5, f"{int(tot)}", ha="center", va="bottom", fontsize=6.3, color=INK)
        ax[1].set_xticks(xb)
        ax[1].set_xticklabels([b_ for b_, _ in bars], fontsize=6.3)
        ax[1].set_ylabel(f"paths (of {n} seeds)")
        ax[1].set_ylim(0, bottom.max() * 1.25)
        ax[1].grid(axis="y", color=GRID, lw=0.6)
        ax[1].set_title("(b) paths whose $D(x_t)$ reached the other group", loc="left")
        ax[1].legend(frameon=False, fontsize=6.3, loc="upper left")
        fig.tight_layout(w_pad=2.0)
        fig.savefig(os.path.join(out, "fig_traj_commitment.png"))
        plt.close(fig)

print(f"[paper] wrote {sorted(f for f in os.listdir(out) if f.endswith('.png'))} in {out}")
