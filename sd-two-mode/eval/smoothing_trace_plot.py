"""Full denoising trajectories of the clean mode-switch examples, unsmoothed vs smoothed (local, $0).

Input: results/smoothing/sd/smooth_caption/trace/seed_*.pt from `modal_app.py --run s_trace`
(same seed, batch, noise as the grid; reproduction checked against the saved final latents).

    PYTHONPATH=. python eval/smoothing_trace_plot.py
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = "results/smoothing/sd/smooth_caption/trace"
OUT = "results/smoothing/trace"
C_UNS, C_USED, C_POST = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#666666"
TAU_LABEL = {"8": "τ = 8", "inf": "τ = ∞ (fixed ½/½)"}


def img(a):
    return a.permute(1, 2, 0).numpy()


def load():
    sel = json.load(open("results/smoothing/inspect/clean_mode_switches_idx.json"))
    flags = torch.load("results/smoothing/per_sample_flags.pt", weights_only=False)
    lab = lambda f: torch.where(f["p_cat"] >= 0.5, 0, torch.where(f["p_dog"] >= 0.5, 1, 2))  # noqa: E731
    base = lab(flags["baseline"])
    traces = {torch.load(f, map_location="cpu", weights_only=False)["job"]["seed"]: f
              for f in sorted(glob.glob(f"{BASE}/seed_*.pt"))}
    examples = []
    for cell, idx in sel.items():
        for i in idx:
            examples.append({"cell": cell, "gidx": i, "seed": i // 32, "b": i % 32,
                             "dir": "cat → dog" if base[i] == 0 else "dog → cat"})
    return examples, traces


def example_figure(ex, d, path):
    cell = ex["cell"]
    t_on, tau_s = cell.split("|")
    k = d["keep"].index(ex["b"])
    tr, br = d["trunk"], d[cell]
    show_t = tr["show_t"]
    n_shared = len(show_t) - len(br["show_t"])           # columns before smoothing switches on
    cols = len(show_t) + 1
    fig = plt.figure(figsize=(cols * 1.05, 7.6))
    gs = fig.add_gridspec(5, cols, height_ratios=[1, 1, 1, 1, 1.5], hspace=0.08, wspace=0.03)
    rows = [("predicted clean image x̂₀\nunsmoothed", tr["x0_hat"], tr["final"], None),
            (f"predicted clean image x̂₀\nsmoothed ({TAU_LABEL[tau_s]})", br["x0_hat"], br["final"], tr["x0_hat"]),
            ("noisy latent z_t\nunsmoothed", tr["z_t"], tr["final"], None),
            ("noisy latent z_t\nsmoothed", br["z_t"], br["final"], tr["z_t"])]
    for r, (name, seq, final, shared_src) in enumerate(rows):
        for c in range(cols):
            ax = fig.add_subplot(gs[r, c])
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == cols - 1:
                ax.imshow(img(final[k]))
                if r == 0:
                    ax.set_title("final\n(t = 0)", fontsize=7, color=INK)
                continue
            if shared_src is not None and c < n_shared:      # before t_on the smoothed run IS the unsmoothed one
                ax.imshow(img(shared_src[c, k]), alpha=0.35)
                ax.text(0.5, 0.5, "same as\nunsmoothed\n(before t_on)", ha="center", va="center",
                        fontsize=5.5, color=INK, transform=ax.transAxes)
            else:
                cc = c - n_shared if shared_src is not None else c
                ax.imshow(img(seq[cc, k]))
            if r == 0:
                ax.set_title(f"t={show_t[c]}", fontsize=7, color=INK)
            if c == 0:
                ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center", color=INK, labelpad=4)
    # weight on the cat mode along t
    ax = fig.add_subplot(gs[4, :])
    ts = np.array(d["timesteps"])
    i_on = br["i_on"]
    p_uns = d["trunk_post"][:, k, 0].exp().numpy()
    p_used = br["used"][:, k, 0].numpy()
    p_post = br["post"][:, k, 0].exp().numpy()
    ax.plot(ts, p_uns, color=C_UNS, lw=2, label="unsmoothed run: weight on cat (= its mode posterior)")
    ax.plot(ts[i_on:], p_post, color=C_POST, lw=2, label="smoothed run: two-mode posterior along its path")
    ax.plot(ts[i_on:], p_used, color=C_USED, lw=2, ls="--", label=f"smoothed run: weight actually used ({TAU_LABEL[tau_s]})")
    ax.axvline(ts[i_on], color=MUTED, lw=1, ls=":")
    ax.text(ts[i_on], 1.04, f" smoothing on (t_on={ts[i_on]})", fontsize=7, color=MUTED, ha="left", va="bottom")
    ax.set_xlim(1000, 0)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.5, 1], ["0 (dog)", "0.5", "1 (cat)"], fontsize=7)
    ax.set_xlabel("t (denoising runs left to right)", fontsize=8)
    ax.set_ylabel("weight on cat", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"seed {ex['seed']}, sample {ex['b']}: smoothing {TAU_LABEL[tau_s]} from t_on={ts[i_on]} "
                 f"switches {ex['dir']}", fontsize=10, color=INK, y=0.995)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def overview(examples, traces, path, every=2):
    """All examples, x̂₀ only, every other column; two rows per example (unsmoothed / smoothed)."""
    data = {s: torch.load(f, map_location="cpu", weights_only=False) for s, f in traces.items()}
    d0 = next(iter(data.values()))
    show_t = d0["trunk"]["show_t"]
    cidx = list(range(0, len(show_t), every))
    cols = len(cidx) + 1
    fig, axes = plt.subplots(2 * len(examples), cols, figsize=(cols * 0.9, 2 * len(examples) * 0.92))
    for e, ex in enumerate(examples):
        d = data[ex["seed"]]
        k = d["keep"].index(ex["b"])
        br = d[ex["cell"]]
        n_shared = len(show_t) - len(br["show_t"])
        for r in range(2):
            for j, c in enumerate(cidx + [None]):
                ax = axes[2 * e + r, j]
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if c is None:
                    ax.imshow(img((d["trunk"] if r == 0 else br)["final"][k]))
                elif r == 0 or c < n_shared:
                    ax.imshow(img(d["trunk"]["x0_hat"][c, k]), alpha=1 if r == 0 else 0.35)
                else:
                    ax.imshow(img(br["x0_hat"][c - n_shared, k]))
                if e == 0 and r == 0:
                    ax.set_title("final" if c is None else f"t={show_t[c]}", fontsize=6)
                if j == 0:
                    t_on, tau_s = ex["cell"].split("|")
                    lab = (f"#{e + 1} unsmoothed" if r == 0 else f"smoothed {TAU_LABEL[tau_s].split(' (')[0]}, t_on={t_on}\n{ex['dir']}")
                    ax.set_ylabel(lab, fontsize=5.5, rotation=0, ha="right", va="center")
    fig.suptitle("Predicted clean image x̂₀ along each trajectory (faded = shared with unsmoothed, before t_on)",
                 fontsize=8, y=0.998)
    fig.subplots_adjust(wspace=0.03, hspace=0.06, top=0.985)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    examples, traces = load()
    for n, ex in enumerate(examples, 1):
        d = torch.load(traces[ex["seed"]], map_location="cpu", weights_only=False)
        print(f"#{n} seed {ex['seed']} b{ex['b']} {ex['cell']} {ex['dir']}  reproduction check: {d['check']}")
        example_figure(ex, d, f"{OUT}/example_{n:02d}_seed{ex['seed']}_b{ex['b']}_{ex['cell'].replace('|', '_tau')}.png")
    overview(examples, traces, f"{OUT}/overview.png")


if __name__ == "__main__":
    main()
