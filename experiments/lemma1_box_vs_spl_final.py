"""Final-frame (sigma = 0) comparison of the box smoother (top) and Chen's S-PL (bottom) on the two-scale toy.

Reads the trajectories written by experiments/lemma1_twoscale_gif.py (--smoother box and --smoother spl: same seeds,
schedule and (onset, kappa) grid) and draws the last frame of FuzeViz.compare for each in one figure: rows = smoother,
columns = full axis | zoom on the right group. Same encodings as the GIF (colour = kappa, shape = onset, grey =
unsmoothed); the note at the end of each lane is that lane's bridge fraction on 4000 particles.

    .venv/bin/python experiments/lemma1_twoscale_gif.py --smoother box
    .venv/bin/python experiments/lemma1_twoscale_gif.py --smoother spl --no_anim
    .venv/bin/python experiments/lemma1_box_vs_spl_final.py          # -> experiments/lemma1/box_vs_spl_final.png
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from FuzeViz.compare import BASE_COLOR, BASE_MARKER, MARKERS, _fmt, _heat, _norm  # noqa: E402
from FuzeViz.viz import GRID, INK, INK2, _mpl  # noqa: E402

ROWS = [("box", "box smoother: score averaged over [x − w, x + w], w = a − κσ"),
        ("spl", "Chen's S-PL: copy core κσ at each point, linear ramp between")]


def load(d):
    base = torch.load(os.path.join(d, "traj_base.pt"), weights_only=False)
    cfgs = [torch.load(p, weights_only=False) for p in glob.glob(os.path.join(d, "traj_k*_r*.pt"))]
    cfgs.sort(key=lambda t: (t["meta"]["onset"], t["meta"]["kappa"]))
    lanes = [base] + cfgs
    return lanes, json.load(open(os.path.join(d, "stats.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--A", type=float, default=10.0)
    p.add_argument("--out", default=os.path.join(ROOT, "experiments", "lemma1", "box_vs_spl_final.png"))
    args = p.parse_args()
    A, a = args.A, 1.0
    data = {k: load(os.path.join(ROOT, "experiments", "lemma1", f"twoscale_{k}_A{args.A:g}")) for k, _ in ROWS}
    mu = np.array([-A - a, -A + a, A - a, A + a])

    plt = _mpl()
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D

    lanes0 = data["box"][0]
    kappas = sorted({t["meta"]["kappa"] for t in lanes0[1:]})
    onsets = sorted({t["meta"]["onset"] for t in lanes0[1:]})
    cm, nm = _heat("YlOrRd"), _norm(kappas, "auto")
    L = len(lanes0)
    N = lanes0[0]["latents"].shape[1]
    g = np.random.default_rng(0)                                       # same jitter as FuzeViz.compare (seed 0)
    show = np.sort(g.permutation(N)[:N])
    jit = g.uniform(-0.32, 0.32, len(show))

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 2 * (1.0 + 0.36 * L) + 1.4), squeeze=False)
    allx = np.concatenate([t["latents"][-1, :, 0].numpy() for k, _ in ROWS for t in data[k][0]] + [mu])
    span = allx.max() - allx.min()
    xlims = [(allx.min() - 0.12 * span, allx.max() + 0.12 * span), (A - 1.6 * a, A + 1.6 * a)]

    for r, (kind, rtitle) in enumerate(ROWS):
        lanes, _ = data[kind]
        assert [(t["meta"].get("onset"), t["meta"].get("kappa")) for t in lanes] == \
               [(t["meta"].get("onset"), t["meta"].get("kappa")) for t in lanes0], "box and S-PL grids differ"
        for c in range(2):
            ax = axes[r][c]
            ax.grid(False)
            ax.set_xlim(*xlims[c])
            ax.set_ylim(L - 0.45, -0.55)
            for k in range(L):
                ax.axhline(k, color=GRID, lw=0.8, zorder=0)
            for v in mu:
                ax.axvline(v, color=INK2, lw=0.9, ls=(0, (2, 2)), alpha=0.7, zorder=1)
            ax.set_yticks(range(L))
            ax.set_yticklabels([t["meta"]["label"] for t in lanes] if c == 0 else [], fontsize=8)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.set_xlabel("x_0 (samples)" if r == 1 else "")
            if c == 1:
                ax.set_title(f"zoom: [{_fmt(xlims[1][0])}, {_fmt(xlims[1][1])}]", fontsize=9, color=INK2, loc="right")
            for k, t in enumerate(lanes):
                x = t["latents"][-1, show, 0].numpy()
                if k == 0:
                    col, mk, ec = BASE_COLOR, BASE_MARKER, "white"
                else:
                    col, mk, ec = cm(nm(t["meta"]["kappa"])), MARKERS[onsets.index(t["meta"]["onset"])], INK
                ms = 34 if mk in ("^", "v", "P", "X", "p", "h") else 26
                ax.scatter(x, k + jit, s=ms, marker=mk, facecolors=[col], edgecolors=[ec], linewidths=0.5,
                           zorder=3 + (k == 0), clip_on=True)
                if c == 1 and "note" in t["meta"]:
                    ax.text(1.01, k, t["meta"]["note"], transform=ax.get_yaxis_transform(), va="center",
                            ha="left", fontsize=8, color=INK)
        axes[r][0].set_title(("(top)  " if r == 0 else "(bottom)  ") + rtitle, fontsize=10, loc="left",
                             color=INK, fontweight="bold")

    handles = [Line2D([], [], ls="", marker=BASE_MARKER, mfc=BASE_COLOR, mec="white", ms=7, label=lanes0[0]["meta"]["label"])]
    for j, v in enumerate(onsets):
        handles.append(Line2D([], [], ls="", marker=MARKERS[j], mfc=INK2, mec=INK, mew=0.5, ms=7, label=f"onset = {_fmt(v)}a"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.suptitle(f"Two-scale data D = {{±A ± a}}, A/a = {A:g}: final samples (σ = 0) of {N} pure-noise particles, "
                 f"x_T ~ N(0, ({3 * A:g})²), same seeds in every lane\ncolour = κ,  shape = onset (smoothing switched on "
                 f"at σ = onset),  grey = unsmoothed;  dashed lines = the four data points;  "
                 f"bridge = share of 4000 samples with |x − C·A| < 0.95a", fontsize=10)
    right = 0.86
    fig.tight_layout(rect=(0, 0.03, right, 0.96), h_pad=2.0)
    cax = fig.add_axes([right + 0.045, 0.3, 0.012, 0.4])
    cb = fig.colorbar(ScalarMappable(nm, cm), cax=cax)
    cb.set_label("kappa")
    cb.set_ticks(kappas)
    cb.set_ticklabels([_fmt(k) for k in kappas])
    cb.minorticks_off()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
