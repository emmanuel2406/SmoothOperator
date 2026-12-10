"""UMAP views (FuzeViz) of gain-capped vs uncapped D_theta trajectories recorded by cap_record.py.

    .venv/bin/python experiments/fmnist/cap_umap.py --run experiments/sd_out/fmnist/s2c2

The sampler never saw the training set; here (offline) it is the reference the map is fitted on and the endpoints are
categorised against. One UMAP is fitted on --fit_per_class training images per class and shared by every panel, so
positions are comparable across onsets and kappa.

Writes to <run>/gaincap/umap/:
  umap_compare.png   rows = onsets r0, columns = uncapped D_theta, each kappa, and the endpoint shift
                     (arrow: uncapped endpoint -> capped endpoint of the same seed, for the smallest and a middle kappa).
                     Lines: D(x_t), the denoiser output the sampler used, coloured by final class; markers: FuzeViz
                     endpoint category (star memorised, diamond interpolated, circle novel)
  fuzeviz_r<r0>_<cell>/   FuzeViz's own outputs (paths_umap.png, anim_umap.gif, strip, summary) for --native cells
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import store  # noqa: E402
from esf import load_reference  # noqa: E402

import FuzeViz as F  # noqa: E402
from FuzeViz import defaults as DF  # noqa: E402
from FuzeViz.viz import PALETTE, _endpoints, _limits, _mpl, _ref_layer, analyse, prepare, subsample  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--dir", default=None, help="trajectory dir (default <run>/gaincap/traj)")
p.add_argument("--r0", type=float, nargs="+", default=[1.03, 3.05, 8.99])
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--fit_per_class", type=int, default=500)
p.add_argument("--native", nargs="*", default=["3.05:ref", "3.05:cap_k0.25"], help="r0:cell pairs for FuzeViz.visualize")
p.add_argument("--out", default=None)
p.add_argument("--from_cache", action="store_true", help="reuse umap_coords.npz (no UMAP refit, no trajectory download)")
p.add_argument("--no_gif", action="store_true")
p.add_argument("--fps", type=int, default=10)
p.add_argument("--interp", type=int, default=3, help="in-between frames per recorded step")
p.add_argument("--tail", type=int, default=4, help="trail length in recorded steps")
p.add_argument("--gif_dpi", type=int, default=70)
a = p.parse_args()

tdir = a.dir or os.path.join(a.run, "gaincap", "traj")
out = a.out or os.path.join(a.run, "gaincap", "umap")
os.makedirs(out, exist_ok=True)
cfg = store.load_json(a.run, "config.json")
classes = cfg["classes"]
cells = ["ref"] + [f"cap_k{k:g}" for k in a.kappa]
cache = os.path.join(out, "umap_coords.npz")
keyname = lambda key: f"r{key[0]:g}_{key[1]}"
if a.from_cache:
    z = np.load(cache)
    ref_xy, yf = z["ref_xy"], torch.from_numpy(z["yf"])
    keys = [(r0, c) for r0 in a.r0 for c in cells]
    proj = {k: z[f"proj_{keyname(k)}"] for k in keys}
    ana = {k: {"cls": torch.from_numpy(z[f"cls_{keyname(k)}"]), "cat": torch.from_numpy(z[f"cat_{keyname(k)}"])} for k in keys}
    sigmas = {k: z[f"sig_{keyname(k)}"] for k in keys}
    n_fit = int(z["n_fit"])
    a.native = []
else:
    X, Y = load_reference(cfg["class_idx"])
    T = {(r0, c): store.load_torch(tdir, f"traj_r{r0:g}_{c}.pt") for r0 in a.r0 for c in cells}

if not a.from_cache:
    xf, yf = subsample(X.float(), Y.long(), a.fit_per_class, 0)
    print(f"[umap] fitting UMAP on {len(xf)} training images", flush=True)
    P = F.Projector("umap").fit(xf.flatten(1), yf)
    ref_xy = P.transform(xf.flatten(1)).numpy()

    proj, ana = {}, {}
    for key, tr in T.items():
        D = prepare(tr, X, Y, classes, a.fit_per_class)
        A = analyse(D)
        den = torch.cat([D["den"]]) if D["den"] is not None else D["lat"]
        proj[key] = np.stack([P.transform(den[t].flatten(1)).numpy() for t in range(len(den))])   # [T, N, 2]
        ana[key] = A
        print(f"[umap] r0={key[0]:g} {key[1]}: " + ", ".join(f"{n} {int((A['cat'] == j).sum())}" for j, n in enumerate(DF.CATEGORIES)),
              flush=True)
    sigmas = {k: np.asarray(T[k]["sigmas"], dtype=float) for k in T}
    n_fit = len(xf)
    np.savez_compressed(cache, ref_xy=ref_xy, yf=yf.numpy(), n_fit=n_fit,
                        **{f"proj_{keyname(k)}": v for k, v in proj.items()},
                        **{f"cls_{keyname(k)}": ana[k]["cls"].numpy() for k in proj},
                        **{f"cat_{keyname(k)}": ana[k]["cat"].numpy() for k in proj},
                        **{f"sig_{keyname(k)}": sigmas[k] for k in proj})

plt = _mpl()
ncol = len(cells) + 1
fig, axes = plt.subplots(len(a.r0), ncol, figsize=(3.3 * ncol, 3.3 * len(a.r0) + 0.8), squeeze=False)
xl, yl = _limits(ref_xy, *[v[-6:] for v in proj.values()])
k_arrow = [cells[1], cells[min(3, len(cells) - 1)]]
for r, r0 in enumerate(a.r0):
    for c, cell in enumerate(cells + ["shift"]):
        ax = axes[r, c]
        _ref_layer(ax, ref_xy, yf, classes)
        if cell == "shift":
            e0 = proj[(r0, "ref")][-1]
            for kc, col in zip(k_arrow, ["#c44e52", "#4c72b0"]):
                e1 = proj[(r0, kc)][-1]
                moved = np.linalg.norm(e1 - e0, axis=1) > 1e-3 * (xl[1] - xl[0])
                ax.quiver(e0[moved, 0], e0[moved, 1], (e1 - e0)[moved, 0], (e1 - e0)[moved, 1], angles="xy",
                          scale_units="xy", scale=1, color=col, width=0.006, alpha=0.85, zorder=4,
                          label=kc.replace("cap_k", "κ="))
            ax.scatter(e0[:, 0], e0[:, 1], s=10, c="k", zorder=5, label="uncapped endpoint")
            hs, ls = ax.get_legend_handles_labels()
            keep = [(h, l) for h, l in zip(hs, ls) if "training" not in l]
            ax.legend(*zip(*keep), fontsize=6, loc="upper right")
            title = "endpoint shift (same seed)"
        else:
            tr, A = proj[(r0, cell)], ana[(r0, cell)]
            cls, cat = A["cls"].numpy(), A["cat"].numpy()
            for i in range(tr.shape[1]):
                ax.plot(tr[:, i, 0], tr[:, i, 1], color=PALETTE[cls[i] % 8], lw=0.7, alpha=0.45, zorder=2)
            _endpoints(ax, tr[-1], cls, cat)
            title = "uncapped D_θ" if cell == "ref" else cell.replace("cap_k", "gain cap κ = ")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xticks([]), ax.set_yticks([])
        if r == 0:
            ax.set_title(title, fontsize=9)
        if c == 0:
            ax.set_ylabel(f"onset r₀ = {r0:g}", fontsize=9)
from matplotlib.lines import Line2D  # noqa: E402

h = [Line2D([], [], color=PALETTE[c % 8], lw=4, label=n) for c, n in enumerate(classes)]
h += [Line2D([], [], ls="", marker=DF.CATEGORY_MARKERS[n], mfc="#555", mec="white", ms=9 if n == "memorised" else 6,
             label=n) for n in DF.CATEGORIES]
fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8)
n = next(iter(proj.values())).shape[1]
fig.suptitle(f"{n} noise seeds, UMAP fitted on {n_fit} training images (shared by all panels). Lines: D(x_t) used by the "
             f"sampler, coloured by final class.\nSampling is data-free (D_θ only); the training set enters only here, as "
             f"the map's reference and for the endpoint categories.", fontsize=9)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
fig.savefig(os.path.join(out, "umap_compare.png"), dpi=140)
plt.close(fig)
print(f"[umap] wrote {out}/umap_compare.png", flush=True)

# ------------------------------------------------------------------ animation: one GIF per onset, shared UMAP
if not a.no_gif:
    from matplotlib.animation import FuncAnimation, PillowWriter

    for r0 in a.r0:
        fig, axes = plt.subplots(1, len(cells), figsize=(3.3 * len(cells), 3.9), squeeze=False)
        axes = axes[0]
        trs = [proj[(r0, c)] for c in cells]
        Tn, N = trs[0].shape[:2]
        sig = sigmas[(r0, "ref")]
        frames = [(t, f / a.interp) for t in range(Tn - 1) for f in range(a.interp)] + [(Tn - 1, 0.0)] * (2 * a.fps)
        arts = []
        for ax, c, tr in zip(axes, cells, trs):
            _ref_layer(ax, ref_xy, yf, classes)
            ax.set_xlim(*xl)
            ax.set_ylim(*yl)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title("uncapped D_θ" if c == "ref" else c.replace("cap_k", "gain cap κ = "), fontsize=9)
            cls = ana[(r0, c)]["cls"].numpy()
            cols = [PALETTE[k % 8] for k in cls]
            lines = [ax.plot([], [], color=cols[i], lw=0.8, alpha=0.6, zorder=2)[0] for i in range(N)]
            dots = ax.scatter(tr[0, :, 0], tr[0, :, 1], s=12, c=cols, edgecolors="white", linewidths=0.4, zorder=4)
            arts.append((tr, lines, dots, cls, ana[(r0, c)]["cat"].numpy(), ax))
        txt = fig.text(0.5, 0.02, "", ha="center", fontsize=10)
        fig.suptitle(f"onset r₀ = {r0:g} (cap on for σ ≤ r₀). {N} noise seeds, D(x_t) on a shared UMAP of {n_fit} training "
                     f"images; colour = final class", fontsize=9)
        fig.tight_layout(rect=(0, 0.06, 1, 0.93))
        done = {}

        def draw(fr):
            t, w = fr
            s_now = sig[t] if w == 0 or t + 1 >= len(sig) else sig[t] * (1 - w) + sig[t + 1] * w
            phase = "D_θ unchanged" if s_now > r0 else "cap active"
            txt.set_text(f"σ = {s_now:6.3f}   ({phase} in the κ panels)")
            out_arts = [txt]
            for j, (tr, lines, dots, cls, cat, ax) in enumerate(arts):
                pos = tr[t] if w == 0 else tr[t] * (1 - w) + tr[min(t + 1, Tn - 1)] * w
                lo = max(0, t - a.tail)
                for i, ln in enumerate(lines):
                    ln.set_data(np.r_[tr[lo:t + 1, i, 0], pos[i, 0]], np.r_[tr[lo:t + 1, i, 1], pos[i, 1]])
                dots.set_offsets(pos)
                if t == Tn - 1 and j not in done:
                    dots.set_visible(False)
                    done[j] = _endpoints(ax, tr[-1], cls, cat)
                out_arts += lines + [dots]
            return out_arts

        anim = FuncAnimation(fig, draw, frames=frames, blit=False)
        path = os.path.join(out, f"umap_r{r0:g}.gif")
        anim.save(path, writer=PillowWriter(fps=a.fps), dpi=a.gif_dpi)
        plt.close(fig)
        print(f"[umap] wrote {path} ({len(frames)} frames, {os.path.getsize(path) / 2**20:.1f} MB)", flush=True)

for spec in a.native:
    r0, cell = spec.split(":")
    key = (float(r0), cell)
    if key not in T:
        print(f"[umap] skip native {spec}: not recorded")
        continue
    tr = dict(T[key])
    tr["meta"] = dict(tr["meta"], tag=f"r0={r0} {cell}")
    F.visualize(tr, X, Y, classes, os.path.join(out, f"fuzeviz_r{r0}_{cell}"), methods=("umap",),
                fit_per_class=a.fit_per_class, n_show=64, interp=4, tail=6, fps=12, source=f"{tdir}/traj_r{r0}_{cell}.pt")
