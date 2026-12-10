"""2-D views of recorded trajectories: particles leaving noise and landing on, or between, training images.

Library (plain tensors, no repo assumptions):
    from FuzeViz import visualize, storage
    summary = visualize(storage.load(path), ref_x, ref_y, classes, out_dir="figs/run1")

CLI:
    python -m FuzeViz.viz --run experiments/sd_out/imagenet/ej_imagenet --tag heun18_s0_n256    # SmoothOperator run
    python -m FuzeViz.viz --traj traj.pt --ref ref.pt --out figs/                            # any trajectory + reference

Outputs (small; to --out, default <run>/fuzeviz/<tag>/):
    paths_<method>.png    trajectories in 2-D, one panel per space (x_t and D(x_t)), over the training images
    anim_<method>.gif     the same particles moving step by step; endpoint markers appear when they land
    strip.png             image filmstrip of a few particles: x_t, D(x_t) over the steps, and the nearest training image
    summary.png           vs. sigma: fraction committed to the final class; distance of D(x_t) to the final nearest image
    summary.json          per-particle final class, endpoint category, nearest training index, d1 / d2, commit sigma
    coords_<method>.npz   projected coordinates, for replotting without the big trajectory file

Encoding: class = colour only; endpoint category = marker shape only (defaults.py: CATEGORIES, thresholds).
"""

import argparse
import json
import math
import os

import numpy as np
import torch

from . import defaults as DF
from .project import Projector

SIGMA_DATA = DF.SIGMA_DATA
# Categorical slots in fixed order (dataviz reference palette, light mode); class j always gets slot j.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


# ----------------------------------------------------------------------------- data
def subsample(x, y, n_per_class=None, seed=0):
    """At most n_per_class rows of each class (fixed seed); everything if n_per_class is falsy."""
    if not n_per_class:
        return x, y
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in torch.unique(y).tolist():
        idx = torch.nonzero(y == c).flatten()
        keep.append(idx[torch.randperm(len(idx), generator=g)[:n_per_class]].sort().values)
    keep = torch.cat(keep)
    return x[keep], y[keep]


def prepare(traj, ref_x, ref_y, classes, fit_per_class=DF.FIT_PER_CLASS, seed=0):
    """Trajectory dict (record.record() format, or any {"latents": [T, N, ...], optional "denoised", "sigmas"})
    plus a reference set -> the internal bundle used by analyse() and the plots."""
    lat = traj["latents"].float()
    T, N = lat.shape[:2]
    sig = traj.get("sigmas")
    sig = torch.as_tensor(sig, dtype=torch.float64) if sig is not None else None
    den = traj.get("denoised")
    if den is not None:
        den = den.float()
        if den.shape[0] == T - 1:                                  # D at sigma = 0 is the sample itself
            den = torch.cat([den, lat[-1:]])
    xn, yn = ref_x.float(), ref_y.long()
    if xn.shape[1:] != lat.shape[2:]:
        raise ValueError(f"reference images {tuple(xn.shape[1:])} and trajectory frames {tuple(lat.shape[2:])} differ")
    xf, yf = subsample(xn, yn, fit_per_class, seed)
    print(f"[fuzeviz] {N} particles x {T} frames of {tuple(lat.shape[2:])}; reference set {len(xn)} "
          f"(projection fitted on {len(xf)})", flush=True)
    return dict(lat=lat, den=den, sig=sig, meta=traj.get("meta", {}), xn=xn, yn=yn, xf=xf, yf=yf,
                classes=list(classes))


def nearest(q, ref, k=2, chunk=1024):
    """k nearest rows of ref [M, d] for each row of q [n, d]: (L2 distances [n, k], indices [n, k])."""
    rn = (ref * ref).sum(1)
    ds, ix = [], []
    for i in range(0, q.shape[0], chunk):
        qi = q[i:i + chunk]
        d2 = (qi * qi).sum(1, keepdim=True) - 2 * qi @ ref.T + rn[None]
        v, j = d2.clamp_min(0).topk(k, dim=1, largest=False)
        ds.append(v.sqrt())
        ix.append(j)
    return torch.cat(ds), torch.cat(ix)


def categorise(ratio, top_share, memo_ratio=DF.MEMO_RATIO, mix_share=DF.MIX_SHARE):
    """Index into DF.CATEGORIES per particle: memorised, else interpolated (mixed-class neighbourhood), else novel."""
    cat = torch.full_like(ratio, DF.CATEGORIES.index("novel"), dtype=torch.long)
    cat[top_share < mix_share] = DF.CATEGORIES.index("interpolated")
    cat[ratio < memo_ratio] = DF.CATEGORIES.index("memorised")
    return cat


def analyse(D, memo_ratio=DF.MEMO_RATIO, knn=DF.KNN, mix_share=DF.MIX_SHARE):
    lat, den, sig = D["lat"], D["den"], D["sig"]
    T, N = lat.shape[:2]
    d = lat[0, 0].numel()
    xn, yn = D["xn"].flatten(1), D["yn"]
    final = lat[-1].flatten(1)
    knn = max(2, min(knn, len(xn)))
    dist, idx = nearest(final, xn, knn)
    ratio = dist[:, 0] / dist[:, 1].clamp_min(1e-8)
    cls = yn[idx[:, 0]]
    nb = yn[idx]                                                   # [N, knn] classes of the nearest training images
    top_share = torch.stack([torch.bincount(r, minlength=len(D["classes"])).max() for r in nb]).float() / knn
    cat = categorise(ratio, top_share, memo_ratio, mix_share)
    track = den if den is not None else lat
    # class of D(x_t)'s nearest training image at every step, against the same reference as the final class, so a
    # particle's last frame always agrees with its final class (the fit subset would misclassify memorised samples
    # whose training image fell outside it)
    frame_cls = torch.stack([yn[nearest(track[t].flatten(1), xn, 1)[1][:, 0]] for t in range(T)])   # [T, N]
    agree = frame_cls == cls[None]
    # first frame from which the particle's nearest-class stays its final class
    stays = torch.flip(torch.cumprod(torch.flip(agree, [0]).int(), 0), [0]).bool()
    commit = stays.int().argmax(0)
    target = xn[idx[:, 0]]
    rms_to_target = torch.stack([(track[t].flatten(1) - target).norm(dim=1) / math.sqrt(d) for t in range(T)])
    return dict(nn_idx=idx[:, 0], d1=dist[:, 0] / math.sqrt(d), d2=dist[:, 1] / math.sqrt(d), ratio=ratio,
                memorised=ratio < memo_ratio, cat=cat, top_share=top_share, cls=cls, frame_cls=frame_cls, agree=agree, commit=commit,
                commit_sigma=sig[commit] if sig is not None else None, rms_to_target=rms_to_target)


def shrink(x, sigma, mu):
    c = 1.0 / math.sqrt(1.0 + (sigma / SIGMA_DATA) ** 2)
    return mu + c * (x - mu)


def project_all(D, A, method):
    P = Projector(method).fit(D["xf"].flatten(1), D["yf"])
    T, N = D["lat"].shape[:2]
    mu = P.mu
    out = {"ref": P.transform(D["xf"].flatten(1)).numpy()}
    spaces = {}
    if D["den"] is not None:
        spaces["denoised"] = D["den"]
    spaces["xt"] = D["lat"]
    for name, X in spaces.items():
        frames = []
        for t in range(T):
            x = X[t].flatten(1)
            if name == "xt" and D["sig"] is not None:
                x = shrink(x, float(D["sig"][t]), mu)
            frames.append(P.transform(x))
        out[name] = torch.stack(frames).numpy()                     # [T, N, 2]
    return P, out


# ----------------------------------------------------------------------------- plotting helpers
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    return plt


def _limits(*arrays, q=(0.5, 99.5), pad=0.08):
    pts = np.concatenate([a.reshape(-1, 2) for a in arrays])
    lo, hi = np.percentile(pts, q[0], 0), np.percentile(pts, q[1], 0)
    span = np.maximum(hi - lo, 1e-6)
    return (lo[0] - pad * span[0], hi[0] + pad * span[0]), (lo[1] - pad * span[1], hi[1] + pad * span[1])


def _ref_layer(ax, ref, yf, classes):
    for c, name in enumerate(classes):
        m = yf.numpy() == c
        ax.scatter(ref[m, 0], ref[m, 1], s=6, c=PALETTE[c % 8], marker="o", alpha=0.18, linewidths=0,
                   label=f"{name} (training)", zorder=1, rasterized=True)


def _space_title(name):
    return {"denoised": "D(x_t): denoiser's x0-prediction", "xt": "x_t (shrunk toward data mean)"}[name]


def _show_idx(A, n_show, seed):
    """Up to n_show particles, balanced over final classes, memorised and novel both represented."""
    g = np.random.default_rng(seed)
    cls = A["cls"].numpy()
    per = max(1, n_show // max(1, len(np.unique(cls))))
    pick = []
    for c in np.unique(cls):
        ids = np.nonzero(cls == c)[0]
        pick.extend(g.permutation(ids)[:per].tolist())
    return np.array(sorted(pick[:n_show]))


def _endpoints(ax, xy, cls, cat, zorder=5):
    """One marker per final sample: colour = class, shape = endpoint category (DF.CATEGORY_MARKERS)."""
    arts = []
    for j, name in enumerate(DF.CATEGORIES):
        m = cat == j
        if not m.any():
            continue
        arts.append(ax.scatter(xy[m, 0], xy[m, 1], s=DF.CATEGORY_SIZES[name], marker=DF.CATEGORY_MARKERS[name],
                               c=[PALETTE[c % 8] for c in cls[m]], edgecolors="white", linewidths=1.0, zorder=zorder))
    return arts


def _legend(fig, classes, cat, ncol_max=8):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=PALETTE[c % 8], lw=4, label=n) for c, n in enumerate(classes)]
    h.append(Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, ms=5, label="start (noise)"))
    counts = np.bincount(cat, minlength=len(DF.CATEGORIES))
    for j, name in enumerate(DF.CATEGORIES):
        ms = 11 if DF.CATEGORY_MARKERS[name] == "*" else 7
        h.append(Line2D([], [], ls="", marker=DF.CATEGORY_MARKERS[name], mfc=INK2, mec="white", ms=ms,
                        label=f"{name} ({counts[j]})"))
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), ncol_max), bbox_to_anchor=(0.5, -0.01))


def _thresholds(a):
    return f"memorised: d1/d2 < {a['memo_ratio']:.3g};  interpolated: top class < {a['mix_share']:.0%} of {a['knn']} NN"


def plot_paths(D, A, C, P, method, out, n_show, seed):
    plt = _mpl()
    spaces = [s for s in ("xt", "denoised") if s in C]
    fig, axes = plt.subplots(1, len(spaces), figsize=(6.2 * len(spaces), 5.8), squeeze=False)
    show = _show_idx(A, n_show, seed)
    cls, cat = A["cls"].numpy(), A["cat"].numpy()
    for ax, s in zip(axes[0], spaces):
        tr = C[s]
        _ref_layer(ax, C["ref"], D["yf"], D["classes"])
        for i in show:
            ax.plot(tr[:, i, 0], tr[:, i, 1], color=PALETTE[cls[i] % 8], lw=1.0, alpha=0.55, zorder=2)
        ax.scatter(tr[0, show, 0], tr[0, show, 1], s=14, facecolors="white", edgecolors=INK2, linewidths=0.8, zorder=3)
        _endpoints(ax, tr[-1, show], cls[show], cat[show])
        xl, yl = _limits(C["ref"], tr[:, show])
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(P.axis_labels[0])
        ax.set_ylabel(P.axis_labels[1])
        ax.set_title(_space_title(s))
    _legend(fig, D["classes"], cat[show])
    m = D["meta"]
    fig.suptitle(f"{m.get('run', '')}  {m.get('tag', '')}  |  {method.upper()} fitted on {len(D['xf'])} training images  |  "
                 f"{len(show)} of {len(cls)} particles\n{_thresholds(A['thr'])}", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    path = os.path.join(out, f"paths_{method}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_anim(D, A, C, P, method, out, n_show, seed, interp, fps, tail, dpi=90):
    plt = _mpl()
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    spaces = [s for s in ("xt", "denoised") if s in C]
    show = _show_idx(A, n_show, seed)
    cls = A["cls"].numpy()[show]
    cat = A["cat"].numpy()[show]
    cols = [PALETTE[c % 8] for c in cls]
    sig = D["sig"].numpy() if D["sig"] is not None else None
    T = C[spaces[0]].shape[0]
    # sub-frame interpolation: linear in the projected plane between recorded steps
    u = np.linspace(0, T - 1, (T - 1) * interp + 1)
    def at(tr, s):
        i = np.minimum(np.floor(s).astype(int), T - 2)
        w = (s - i)[..., None, None]
        return (1 - w) * tr[i] + w * tr[i + 1]
    paths = {s: at(C[s][:, show], u) for s in spaces}                 # [F, n, 2]
    fig, axes = plt.subplots(1, len(spaces), figsize=(5.4 * len(spaces), 5.6), squeeze=False)
    arts = []
    for ax, s in zip(axes[0], spaces):
        _ref_layer(ax, C["ref"], D["yf"], D["classes"])
        xl, yl = _limits(C["ref"], C[s][:, show])
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_xlabel(P.axis_labels[0])
        ax.set_ylabel(P.axis_labels[1])
        ax.set_title(_space_title(s))
        lc = LineCollection([], colors=cols, linewidths=1.0, alpha=0.5, zorder=2)
        ax.add_collection(lc)
        sc = ax.scatter(paths[s][0, :, 0], paths[s][0, :, 1], s=22, c=cols, edgecolors="white", linewidths=1.0, zorder=3)
        ends = _endpoints(ax, paths[s][-1], cls, cat)                  # shown only once the particles have landed
        for e in ends:
            e.set_visible(False)
        arts.append((s, lc, sc, ends))
    title = fig.suptitle("", fontsize=10)
    _legend(fig, D["classes"], cat, ncol_max=4)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    nf = len(u)
    hold = max(1, fps)                                                # pause on the final frame for ~1 s

    def frame(f):
        f = min(f, nf - 1)
        landed = f == nf - 1
        for s, lc, sc, ends in arts:
            p = paths[s]
            lo = max(0, f - tail * interp)
            lc.set_segments([p[lo:f + 1, j] for j in range(p.shape[1])])
            sc.set_offsets(p[f])
            sc.set_visible(not landed)
            for e in ends:
                e.set_visible(landed)
        step = u[f]
        if sig is not None:
            i = min(int(step), T - 2)
            w = step - i
            sg = (1 - w) * sig[i] + w * sig[i + 1]
            title.set_text(f"{D['meta'].get('run', '')}  {method.upper()}  |  step {step:4.1f} / {T - 1}   sigma = {sg:7.3f}")
        else:
            title.set_text(f"{method.upper()}  |  frame {step:4.1f} / {T - 1}")
        return []

    anim = FuncAnimation(fig, frame, frames=nf + hold, blit=False)
    path = os.path.join(out, f"anim_{method}.gif")
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return path


def _to_img(x):
    """[C, H, W] in [-1, 1] -> HxWx3 float in [0, 1] (1 channel -> gray, >3 channels -> first 3)."""
    x = ((x.float().clamp(-1, 1) + 1) / 2)
    if x.shape[0] == 1:
        x = x.expand(3, -1, -1)
    return x[:3].permute(1, 2, 0).numpy()


def plot_strip(D, A, out, n_strip, n_cols):
    plt = _mpl()
    lat, den, sig = D["lat"], D["den"], D["sig"]
    T = lat.shape[0]
    order = torch.argsort(A["ratio"])                                  # most memorised -> most novel
    pick = order[torch.linspace(0, len(order) - 1, min(n_strip, len(order))).round().long()]
    cols = torch.linspace(0, T - 1, min(n_cols, T)).round().long().unique()
    rows = []
    for i in pick.tolist():
        rows.append(("x_t", i, [shrink(lat[t, i], float(sig[t]), 0.0) if sig is not None else lat[t, i] for t in cols]))
        if den is not None:
            rows.append(("D(x_t)", i, [den[t, i] for t in cols]))
    H, W = lat.shape[-2:]
    g = 2
    ncol = len(cols) + 1
    canvas = np.ones((len(rows) * (H + g) + g, ncol * (W + g) + 3 * g, 3))
    for r, (kind, i, ims) in enumerate(rows):
        for c, im in enumerate(ims):
            y0, x0 = g + r * (H + g), g + c * (W + g)
            canvas[y0:y0 + H, x0:x0 + W] = _to_img(im)
        if kind == "D(x_t)" or den is None:
            y0, x0 = g + r * (H + g), g + len(cols) * (W + g) + 2 * g
            canvas[y0:y0 + H, x0:x0 + W] = _to_img(D["xn"][A["nn_idx"][i]])
    scale = max(1.0, 48 / H)
    fig_w = canvas.shape[1] * scale / 50 + 2.2
    fig, ax = plt.subplots(figsize=(fig_w, canvas.shape[0] * scale / 50 + 0.9))
    ax.imshow(canvas, interpolation="nearest")
    ax.set_axis_off()
    for c, t in enumerate(cols.tolist()):
        lab = f"σ={float(sig[t]):.2g}" if sig is not None else f"frame {t}"
        ax.text(g + c * (W + g) + W / 2, -2, lab, ha="center", va="bottom", fontsize=7, color=INK2)
    ax.text(g + len(cols) * (W + g) + 2 * g + W / 2, -2, "nearest\ntrain", ha="center", va="bottom", fontsize=7, color=INK2)
    for r, (kind, i, _) in enumerate(rows):
        y = g + r * (H + g) + H / 2
        txt = kind
        if kind == "D(x_t)" or den is None:
            c = int(A["cls"][i])
            txt += f"\n#{i} {D['classes'][c]}\n{DF.CATEGORIES[int(A['cat'][i])]}\nd1/d2={float(A['ratio'][i]):.2f}"
        ax.text(-3, y, txt, ha="right", va="center", fontsize=6.5, color=INK)
    fig.suptitle("Particles ordered from most memorised (top) to most novel (bottom)", fontsize=9)
    fig.tight_layout()
    path = os.path.join(out, "strip.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_summary(D, A, out):
    plt = _mpl()
    sig = D["sig"]
    T = D["lat"].shape[0]
    if sig is not None:
        x = sig.numpy().copy()
        x[-1] = x[-2] / 2 if T > 1 else 1e-3                           # sigma = 0 cannot sit on a log axis
        xlabel = "sigma (noise level; time runs left to right)"
    else:
        x = np.arange(T)
        xlabel = "frame"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    cls = A["cls"]
    for c, name in enumerate(D["classes"]):
        m = cls == c
        if m.sum() == 0:
            continue
        frac = A["agree"][:, m].float().mean(1).numpy()
        rms = A["rms_to_target"][:, m].median(1).values.numpy()
        kw = dict(color=PALETTE[c % 8], lw=2, label=f"{name} (n={int(m.sum())})")
        axes[0].plot(x, frac, **kw)
        axes[1].plot(x, rms, **kw)
    axes[0].set_ylabel("fraction whose nearest-class\nalready equals its final class")
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylabel("median RMS distance of D(x_t)\nto the final nearest training image")
    for ax in axes:
        if sig is not None:
            ax.set_xscale("log")
            ax.invert_xaxis()
        ax.set_xlabel(xlabel)
    axes[0].legend(loc="lower right")
    counts = np.bincount(A["cat"].numpy(), minlength=len(DF.CATEGORIES))
    fig.suptitle(f"{D['meta'].get('run', '')}  |  " + ", ".join(f"{n} {c}" for n, c in zip(DF.CATEGORIES, counts)) + "  |  "
                 f"median commit sigma {float(A['commit_sigma'].median()) if A['commit_sigma'] is not None else float('nan'):.3g}",
                 fontsize=10)
    fig.tight_layout()
    path = os.path.join(out, "summary.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- public entry point
def visualize(traj, ref_x, ref_y, classes, out_dir, methods=DF.METHODS, fit_per_class=DF.FIT_PER_CLASS,
              memo_ratio=DF.MEMO_RATIO, knn=DF.KNN, mix_share=DF.MIX_SHARE, n_show=DF.N_SHOW, n_strip=8,
              strip_cols=10, anim=True, interp=4, fps=12, tail=3, gif_dpi=90, seed=0, source=None):
    """Write all plots and summary.json for one trajectory file to out_dir; returns the summary dict.

    traj:    dict from record.record() / storage.load() ("latents" required; "denoised", "sigmas", "meta" optional).
    ref_x:   [M, *frame shape] reference (training) images in the same space as the trajectory; ref_y: [M] labels.
    classes: class names, index = label.
    methods: any of "pca", "means", "umap" (umap is skipped with a message if umap-learn is missing).
    """
    torch.set_grad_enabled(False)
    methods = [m for m in methods]
    if "umap" in methods:
        try:
            import umap  # noqa: F401
        except ImportError:
            print("[fuzeviz] umap-learn not installed (pip install umap-learn); skipping the umap projection", flush=True)
            methods.remove("umap")
    D = prepare(traj, ref_x, ref_y, classes, fit_per_class, seed)
    os.makedirs(out_dir, exist_ok=True)
    A = analyse(D, memo_ratio, knn, mix_share)
    A["thr"] = dict(memo_ratio=memo_ratio, knn=knn, mix_share=mix_share)
    written = [plot_summary(D, A, out_dir), plot_strip(D, A, out_dir, n_strip, strip_cols)]
    for method in methods:
        P, C = project_all(D, A, method)
        np.savez_compressed(os.path.join(out_dir, f"coords_{method}.npz"),
                            sigmas=D["sig"].numpy() if D["sig"] is not None else [], ref_labels=D["yf"].numpy(),
                            final_class=A["cls"].numpy(), category=A["cat"].numpy(),
                            categories=np.array(DF.CATEGORIES), **C)
        written.append(plot_paths(D, A, C, P, method, out_dir, n_show, seed))
        if anim:
            written.append(plot_anim(D, A, C, P, method, out_dir, n_show, seed, interp, fps, tail, gif_dpi))

    sig = D["sig"]
    summary = {
        "trajectory": source, "meta": D["meta"], "classes": D["classes"], "n_particles": int(len(A["cls"])),
        "n_reference": int(len(D["xn"])), "n_fit": int(len(D["xf"])), "thresholds": A["thr"],
        "category_counts": {n: int((A["cat"] == j).sum()) for j, n in enumerate(DF.CATEGORIES)},
        "final_class_counts": {n: int((A["cls"] == c).sum()) for c, n in enumerate(D["classes"])},
        "median_commit_sigma": float(A["commit_sigma"].median()) if sig is not None else None,
        "particles": [{"i": i, "final_class": D["classes"][int(A["cls"][i])], "category": DF.CATEGORIES[int(A["cat"][i])],
                       "nn_train_index": int(A["nn_idx"][i]), "d1_rms": float(A["d1"][i]), "d2_rms": float(A["d2"][i]),
                       "ratio": float(A["ratio"][i]), "top_class_share": float(A["top_share"][i]),
                       "commit_step": int(A["commit"][i]),
                       "commit_sigma": float(A["commit_sigma"][i]) if sig is not None else None}
                      for i in range(len(A["cls"]))],
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    written.append(os.path.join(out_dir, "summary.json"))
    print(f"[fuzeviz] endpoints {summary['category_counts']}; final classes {summary['final_class_counts']}")
    for w in written:
        print(f"[fuzeviz] wrote {w}")
    summary["files"] = written
    return summary


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    from . import storage
    p = argparse.ArgumentParser(prog="python -m FuzeViz.viz", description=__doc__.split("\n")[0])
    p.add_argument("--run", help="SmoothOperator run dir experiments/sd_out/<family>/<run> (trajectory + training set)")
    p.add_argument("--tag", help="trajectory tag, i.e. <run>/fuzeviz/traj_<tag>.pt")
    p.add_argument("--traj", help="explicit trajectory file (local or under FUZEVIZ_LOCAL_ROOT on the Volume)")
    p.add_argument("--ref", help="reference set .pt {'x': [M, ...], 'y': [M], 'classes': [...]}; replaces the run's "
                                 "training set (required with --traj unless --run is given)")
    p.add_argument("--methods", default=",".join(DF.METHODS), help="comma list of pca, means, umap")
    p.add_argument("--fit_per_class", type=int, default=DF.FIT_PER_CLASS, help="reference images per class for the projection fit")
    p.add_argument("--nn_per_class", type=int, default=None, help="cap the nearest-neighbour reference (default: all)")
    p.add_argument("--memo_ratio", type=float, default=DF.MEMO_RATIO, help="memorised if d(nearest) / d(2nd nearest) < this")
    p.add_argument("--knn", type=int, default=DF.KNN, help="nearest training images for the class-mix test")
    p.add_argument("--mix_share", type=float, default=DF.MIX_SHARE,
                   help="interpolated if the top class makes up less than this share of the --knn neighbours")
    p.add_argument("--n_show", type=int, default=DF.N_SHOW, help="trajectories drawn in paths / anim")
    p.add_argument("--n_strip", type=int, default=8, help="particles in the image filmstrip")
    p.add_argument("--strip_cols", type=int, default=10, help="steps shown per filmstrip row")
    p.add_argument("--interp", type=int, default=4, help="animation sub-frames per recorded step")
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--tail", type=int, default=3, help="animation tail length in recorded steps")
    p.add_argument("--gif_dpi", type=int, default=90, help="GIF resolution (972x504 px at 90; ~50 for small low-fi GIFs)")
    p.add_argument("--no_anim", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output dir (default <run>/fuzeviz/<tag>/, or <traj>_viz/)")
    a = p.parse_args(argv)
    if not a.traj and not (a.run and a.tag):
        p.error("pass --run and --tag, or --traj (with --ref unless --run is also given)")
    if a.traj and not a.ref and not a.run:
        p.error("--traj without --run needs --ref")

    if a.run:
        from . import smoothop
    path = a.traj or smoothop.traj_path(a.run, a.tag)
    traj = storage.load(path)
    if a.ref:
        ref = torch.load(a.ref, map_location="cpu", weights_only=False)
        ref_x, ref_y = ref["x"], ref["y"]
        classes = ref.get("classes") or [str(c) for c in range(int(ref_y.max()) + 1)]
    else:
        cfg = smoothop.read_config(a.run)
        ref_x, ref_y = smoothop.load_training_set(cfg)
        classes = cfg["classes"]
    ref_x, ref_y = subsample(ref_x, ref_y, a.nn_per_class, a.seed)
    out = a.out or (os.path.join(a.run, "fuzeviz", a.tag) if a.run and a.tag else os.path.splitext(a.traj)[0] + "_viz")
    visualize(traj, ref_x, ref_y, classes, out, methods=[m.strip() for m in a.methods.split(",") if m.strip()],
              fit_per_class=a.fit_per_class, memo_ratio=a.memo_ratio, knn=a.knn, mix_share=a.mix_share,
              n_show=a.n_show, n_strip=a.n_strip, strip_cols=a.strip_cols, anim=not a.no_anim, interp=a.interp,
              fps=a.fps, tail=a.tail, gif_dpi=a.gif_dpi, seed=a.seed, source=path)
    if storage.in_modal():
        storage.commit()


if __name__ == "__main__":
    main()
