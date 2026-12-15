"""Compare sampler configurations run from the same starting noise: one GIF (and a final-frame PNG) in which colour
encodes one knob on a heat scale, marker shape encodes another, and an unsmoothed baseline is drawn alongside.

Every configuration is an ordinary trajectory dict (record() / sample_ode_cb + TrajectoryRecorder format) whose
"meta" carries the knob values, e.g. meta = {"kappa": 0.25, "onset": 5.0}. Use the same seeds for every
configuration so that particle j is the same starting noise in every lane / overlay.

Library:
    from FuzeViz import compare
    compare(trajs, "figs/sweep", baseline=base, color_by="kappa", marker_by="onset", active_by="onset",
            ref_x=atoms, zoom=(28.4, 31.6))

CLI:
    python -m FuzeViz.compare --traj figs/sweep/traj_*.pt --baseline figs/sweep/traj_base.pt \\
        --color_by kappa --marker_by onset --active_by onset --ref ref.pt --zoom 28.4,31.6 --out figs/sweep

Layouts (picked from the frame size):
    1-D frames   lanes: one horizontal lane per configuration (baseline on top), x = particle position, a fixed
                 vertical jitter per particle (the same in every lane, so lanes are paired). Reference points are
                 drawn as vertical lines. --zoom lo,hi adds a second panel restricted to [lo, hi].
    d > 1        overlay: every configuration in one panel on a 2-D projection (pca / means) fitted on --ref;
                 --zoom x0,x1,y0,y1 adds a zoomed second panel.

Encodings:
    colour       meta[color_by] on a sequential heat ramp (--cmap, light = small, dark = large; log scale when the
                 values span >= 10x and are positive, --color_scale to force), with a colour bar.
    shape        meta[marker_by]: one marker per distinct value (legend).
    baseline     neutral grey circles.
    active_by    optional meta key holding the noise level at which the configuration's intervention switches on
                 (e.g. a smoothing onset): its markers are hollow while sigma > meta[active_by] and filled after.
    note_key     optional per-configuration text (meta[note_key]) printed at the end of its lane on the last frame.

Time: --frames log_sigma (default) resamples the trajectory at --n_frames noise levels evenly spaced in log sigma
(interpolating linearly in log sigma between recorded steps), so the low-noise end, where particles commit, gets as
much screen time as the high-noise start. --frames step uses the recorded steps with --interp sub-frames each.
"""

import argparse
import glob
import math
import os

import numpy as np
import torch

from . import defaults as DF
from .viz import INK, INK2, GRID, _mpl

MARKERS = ["^", "s", "D", "v", "P", "p", "h", "X"]
BASE_COLOR, BASE_MARKER = "#8a8a8a", "o"


# ----------------------------------------------------------------------------- data
def _frames(traj, space):
    """[T, N, d] float array of the chosen space, and its sigmas [T] (or None)."""
    lat = traj["latents"].float()
    sig = traj.get("sigmas")
    sig = np.asarray(sig, dtype=float) if sig is not None else None
    if space == "denoised":
        den = traj["denoised"].float()
        if den.shape[0] == lat.shape[0] - 1:
            den = torch.cat([den, lat[-1:]])
        X = den
    else:
        X = lat
    return X.flatten(2).numpy().astype(np.float64), sig


def _timeline(sig, T, mode, n_frames, interp, sigma_stop=None):
    """Fractional frame positions u (into the recorded frames) and the sigma shown at each."""
    if mode == "log_sigma" and sig is not None and T > 2:
        s_pos = sig[:-1]                                                   # recorded sigma > 0
        stop = max(float(sigma_stop or 0), s_pos[-1])                      # then jump to the samples
        tau = np.geomspace(s_pos[0], stop, n_frames)
        ls = np.log(s_pos)
        # position of each tau between recorded frames, linear in log sigma (sigmas are decreasing)
        u = np.interp(-np.log(tau), -ls, np.arange(len(s_pos), dtype=float))
        u = np.r_[u, T - 1]
        return u, np.r_[tau, 0.0]
    u = np.linspace(0, T - 1, (T - 1) * interp + 1)
    if sig is None:
        return u, None
    i = np.minimum(np.floor(u).astype(int), T - 2)
    w = u - i
    return u, (1 - w) * sig[i] + w * sig[i + 1]


def _at(X, u):
    """X [T, N, k] sampled at fractional frames u [F] -> [F, N, k] (linear between frames)."""
    T = X.shape[0]
    i = np.minimum(np.floor(u).astype(int), T - 2)
    w = (u - i)[:, None, None]
    return (1 - w) * X[i] + w * X[i + 1]


def _shrink(X, sig, mu, sigma_data):
    """x_t -> mu + (x_t - mu) / sqrt(1 + sigma^2 / sigma_data^2), per frame (keeps the noise cloud on screen)."""
    if not sigma_data or sig is None:
        return X
    c = 1.0 / np.sqrt(1.0 + (sig / sigma_data) ** 2)
    return mu + c[:, None, None] * (X - mu)


def _heat(cmap, lo=0.3, hi=0.95):
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    return ListedColormap(colormaps[cmap](np.linspace(lo, hi, 256)), name=f"{cmap}_trunc")


def _norm(vals, scale):
    from matplotlib.colors import LogNorm, Normalize
    v = np.asarray(vals, dtype=float)
    lo, hi = float(v.min()), float(v.max())
    if hi == lo:
        lo, hi = lo - 0.5 * abs(lo or 1), hi + 0.5 * abs(hi or 1)
    if scale == "log" or (scale == "auto" and lo > 0 and hi / lo >= 10):
        return LogNorm(lo, hi)
    return Normalize(lo, hi)


def _fmt(v):
    return f"{v:.3g}" if isinstance(v, (int, float, np.floating)) else str(v)


# ----------------------------------------------------------------------------- main entry
def compare(trajs, out_dir, baseline=None, color_by="kappa", marker_by="onset", active_by=None, cmap="YlOrRd",
            color_scale="auto", ref_x=None, ref_y=None, space="latents", method="pca", zoom=None, n_show=48,
            frames="log_sigma", n_frames=120, interp=2, fps=15, hold=2.0, tail=0, sigma_data="auto",
            note_key="note", title=None, gif_dpi=90, name="compare", seed=0, anim=True, lane_order=None,
            marker_unit="", sigma_stop=None):
    """Write <out_dir>/<name>.gif and <name>_final.png; returns the list of written paths.

    trajs:      list of trajectory dicts, each with meta[color_by] and meta[marker_by] (numbers or strings).
    baseline:   optional trajectory dict drawn in grey (e.g. the unsmoothed sampler on the same seeds).
    ref_x:      optional reference points in the trajectory's space ([M, d]); 1-D: drawn as vertical lines,
                d > 1: fits the projection (with ref_y for method="means") and drawn as a grey cloud.
    space:      "latents" (x_t, shrunk toward the reference mean by sigma_data) or "denoised" (D(x_t), no shrink).
    sigma_data: shrink scale; "auto" = RMS spread of ref_x about its mean (DF.SIGMA_DATA without ref_x); 0 = off.
    zoom:       1-D (lo, hi); d > 1 (x0, x1, y0, y1): adds a second, zoomed panel.
    sigma_stop: --frames log_sigma ends its timeline at this sigma and then shows the samples (skips the static
                low-noise tail); default: the last recorded sigma > 0.
    marker_unit: suffix for the marker legend values (e.g. "a" for onsets in units of a).
    lane_order: 1-D only; "marker" (default: group lanes by marker value, then colour) or "color".
    """
    plt = _mpl()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    os.makedirs(out_dir, exist_ok=True)
    configs = list(trajs)
    for t in configs:
        for key in (color_by, marker_by):
            if key not in t.get("meta", {}):
                raise ValueError(f"trajectory meta has no {key!r} (keys: {sorted(t.get('meta', {}))})")
    by_marker = (lane_order or "marker") == "marker"
    configs.sort(key=lambda t: ((t["meta"][marker_by], t["meta"][color_by]) if by_marker
                                else (t["meta"][color_by], t["meta"][marker_by])))
    entries = ([("base", baseline)] if baseline is not None else []) + [("cfg", t) for t in configs]

    X0, sig = _frames(entries[0][1], space)
    T, N, d = X0.shape
    g = np.random.default_rng(seed)
    show = np.sort(g.permutation(N)[:min(n_show, N)])
    u, tau = _timeline(sig, T, frames, n_frames, interp, sigma_stop)

    # reference / shrink centre
    ref = None if ref_x is None else torch.as_tensor(ref_x).float().flatten(1).numpy().astype(np.float64)
    mu = ref.mean(0) if ref is not None else X0[-1].mean(0)
    if sigma_data == "auto":
        sigma_data = float(np.sqrt(((ref - mu) ** 2).sum(1).mean())) if ref is not None else DF.SIGMA_DATA
    sd = float(sigma_data or 0) if space == "latents" else 0.0

    oned = d == 1
    P = None
    if not oned:
        if ref is None:
            raise ValueError("d > 1 needs ref_x to fit the 2-D projection")
        from .project import Projector
        P = Projector(method).fit(torch.from_numpy(ref).float(), None if ref_y is None else torch.as_tensor(ref_y))

    def coords(X):
        Xs = _shrink(X, sig, mu, sd)[:, show]
        if oned:
            return Xs[..., 0]                                              # [T, n]
        flat = torch.from_numpy(Xs.reshape(-1, d)).float()
        return P.transform(flat).numpy().reshape(Xs.shape[0], len(show), 2)

    # per-entry paths at the animation times
    lanes = []
    for k, (kind, t) in enumerate(entries):
        X, s_t = _frames(t, space)
        if X.shape[:2] != (T, N) or (sig is not None and s_t is not None and not np.allclose(s_t, sig)):
            raise ValueError("all trajectories must share frame count, particle count and sigmas (same seeds/schedule)")
        c = coords(X)
        path = _at(c[..., None] if oned else c, u)
        lanes.append(dict(kind=kind, meta=t.get("meta", {}), path=path[..., 0] if oned else path))

    # encodings
    cvals = [e["meta"][color_by] for e in lanes if e["kind"] == "cfg"]
    mvals = sorted({e["meta"][marker_by] for e in lanes if e["kind"] == "cfg"}, key=lambda v: (str(type(v)), v))
    numeric_c = all(isinstance(v, (int, float, np.floating)) for v in cvals)
    cm = _heat(cmap)
    nm = _norm(cvals, color_scale) if numeric_c else None
    cats = sorted(set(cvals), key=str) if not numeric_c else None
    if len(mvals) > len(MARKERS):
        raise ValueError(f"{len(mvals)} distinct {marker_by} values; at most {len(MARKERS)} marker shapes")
    for e in lanes:
        if e["kind"] == "base":
            e["color"], e["marker"] = BASE_COLOR, BASE_MARKER
            e["label"] = e["meta"].get("label", "baseline")
        else:
            cv = e["meta"][color_by]
            e["color"] = cm(nm(cv)) if numeric_c else cm(cats.index(cv) / max(1, len(cats) - 1))
            e["marker"] = MARKERS[mvals.index(e["meta"][marker_by])]
            e["label"] = e["meta"].get("label", f"{marker_by} {_fmt(e['meta'][marker_by])}, {color_by} {_fmt(cv)}")
        e["on_at"] = (float(e["meta"][active_by]) if active_by and e["kind"] == "cfg" and active_by in e["meta"]
                      else None)

    # figure
    n_panels = 2 if zoom is not None else 1
    L = len(lanes)
    jit = g.uniform(-0.32, 0.32, len(show))
    if oned:
        fig_h = 1.6 + 0.36 * L
        fig, axes = plt.subplots(1, n_panels, figsize=(6.0 * n_panels + 1.4, fig_h), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[1.0] * n_panels))
    else:
        fig, axes = plt.subplots(1, n_panels, figsize=(5.6 * n_panels + 1.4, 5.6), squeeze=False)
    axes = list(axes[0])

    # limits
    if oned:
        allx = np.concatenate([e["path"][-1] for e in lanes] + ([ref[:, 0]] if ref is not None else []))
        span = allx.max() - allx.min() or 1.0
        full = (allx.min() - 0.12 * span, allx.max() + 0.12 * span)
        xlims = [full] + ([tuple(zoom)] if zoom is not None else [])
    else:
        ref2 = P.transform(torch.from_numpy(ref).float()).numpy()
        pts = np.concatenate([ref2] + [e["path"][-1] for e in lanes])
        lo, hi = np.percentile(pts, 0.5, 0), np.percentile(pts, 99.5, 0)
        pad = 0.1 * (hi - lo)
        xlims = [((lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1]))]
        if zoom is not None:
            xlims.append(((zoom[0], zoom[1]), (zoom[2], zoom[3])))

    arts = []
    for pi, ax in enumerate(axes):
        ax.grid(False)
        if oned:
            ax.set_xlim(*xlims[pi])
            ax.set_ylim(L - 0.45, -0.55)
            for k in range(L):
                ax.axhline(k, color=GRID, lw=0.8, zorder=0)
            if ref is not None:
                for v in np.unique(ref[:, 0]):
                    ax.axvline(v, color=INK2, lw=0.9, ls=(0, (2, 2)), alpha=0.7, zorder=1)
            ax.set_yticks(range(L))
            ax.set_yticklabels([e["label"] for e in lanes] if pi == 0 else [], fontsize=8)
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel("x_t" + (" (shrunk toward the mean)" if sd and pi == 0 else "") if space == "latents"
                          else "D(x_t)")
            ax.spines["left"].set_visible(False)
            if pi == 1:
                ax.set_title(f"zoom: [{_fmt(zoom[0])}, {_fmt(zoom[1])}]", fontsize=9, color=INK2)
        else:
            (x0, x1), (y0, y1) = xlims[pi]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.scatter(ref2[:, 0], ref2[:, 1], s=6, c="#c9c9c9", linewidths=0, zorder=1, rasterized=True)
            ax.set_xlabel(P.axis_labels[0])
            ax.set_ylabel(P.axis_labels[1])
        row = []
        for k, e in enumerate(lanes):
            p0 = e["path"][0]
            xy = np.c_[p0, k + jit] if oned else p0
            ms = 34 if e["marker"] in ("^", "v", "P", "X", "p", "h") else 26
            sc = ax.scatter(xy[:, 0], xy[:, 1], s=ms, marker=e["marker"], facecolors=[e["color"]],
                            edgecolors=[INK if e["kind"] == "cfg" else "white"], linewidths=0.5, zorder=3 + (k == 0))
            lc = None
            if tail:
                lc = LineCollection([], colors=[e["color"]], linewidths=1.0, alpha=0.5, zorder=2)
                ax.add_collection(lc)
            row.append((sc, lc))
        arts.append(row)

    notes = []
    if oned and note_key:
        ax = axes[-1]
        for k, e in enumerate(lanes):
            if note_key in e["meta"]:
                notes.append(ax.text(1.01, k, str(e["meta"][note_key]), transform=ax.get_yaxis_transform(),
                                     va="center", ha="left", fontsize=8, color=INK, visible=False))

    # legend: marker shapes + baseline; colour bar for the heat scale
    handles = []
    if baseline is not None:
        handles.append(Line2D([], [], ls="", marker=BASE_MARKER, mfc=BASE_COLOR, mec="white", ms=7,
                              label=lanes[0]["label"]))
    for j, v in enumerate(mvals):
        handles.append(Line2D([], [], ls="", marker=MARKERS[j], mfc=INK2, mec=INK, mew=0.5, ms=7,
                              label=f"{marker_by} = {_fmt(v)}{marker_unit}"))
    if active_by:
        handles.append(Line2D([], [], ls="", marker="o", mfc="white", mec=INK, mew=0.8, ms=7,
                              label=f"hollow: sigma > {active_by} (not yet on)"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 6), bbox_to_anchor=(0.5, 0.0), fontsize=8)
    sup = fig.suptitle(title or "", fontsize=10)
    clock = fig.text(0.5, 0.075 if oned else 0.06, "", ha="center", fontsize=10, color=INK)
    right = 0.86 if (oned and notes) else 0.9
    fig.tight_layout(rect=(0, 0.1 if oned else 0.08, right, 0.95))
    from matplotlib.cm import ScalarMappable
    if numeric_c:
        cax = fig.add_axes([right + 0.045, 0.25, 0.012, 0.55])
        cb = fig.colorbar(ScalarMappable(nm, cm), cax=cax)
        cb.set_label(color_by)
        vals = sorted(set(cvals))
        cb.set_ticks(vals)
        cb.set_ticklabels([_fmt(v) for v in vals])
        cb.minorticks_off()

    nf = len(u)
    tailf = int(tail * (n_frames / max(T - 1, 1) if frames == "log_sigma" else interp))

    def draw(f):
        f = min(f, nf - 1)
        s_now = tau[f] if tau is not None else None
        for pi in range(len(axes)):
            for k, e in enumerate(lanes):
                sc, lc = arts[pi][k]
                p = e["path"]
                xy = np.c_[p[f], k + jit] if oned else p[f]
                sc.set_offsets(xy)
                off = e["on_at"] is not None and s_now is not None and s_now > e["on_at"]
                sc.set_facecolors(["white"] if off else [e["color"]])
                sc.set_edgecolors([e["color"]] if off else [INK if e["kind"] == "cfg" else "white"])
                sc.set_linewidths(1.1 if off else 0.5)
                if lc is not None:
                    lo = max(0, f - tailf)
                    seg = p[lo:f + 1]
                    if oned:
                        lc.set_segments([np.c_[seg[:, j], np.full(len(seg), k + jit[j])] for j in range(seg.shape[1])])
                    else:
                        lc.set_segments([seg[:, j] for j in range(seg.shape[1])])
        last = f == nf - 1
        for t in notes:
            t.set_visible(last)
        if s_now is not None:
            msg = f"sigma = {s_now:8.4f}" if s_now > 0 else "sigma = 0 (samples)"
            if active_by:
                on = sum(1 for e in lanes if e["on_at"] is not None and s_now <= e["on_at"])
                n_cfg = sum(1 for e in lanes if e["kind"] == "cfg")
                msg += f"     {active_by} reached in {on} / {n_cfg} configurations"
            clock.set_text(msg)
        return []

    written = []
    if anim:
        from matplotlib.animation import FuncAnimation, PillowWriter
        hold_f = max(1, int(round(hold * fps)))
        ani = FuncAnimation(fig, draw, frames=nf + hold_f, blit=False)
        path = os.path.join(out_dir, f"{name}.gif")
        ani.save(path, writer=PillowWriter(fps=fps), dpi=gif_dpi)
        written.append(path)
    draw(nf - 1)
    path = os.path.join(out_dir, f"{name}_final.png")
    fig.savefig(path, dpi=150)
    written.append(path)
    plt.close(fig)
    for w in written:
        print(f"[fuzeviz] wrote {w} ({os.path.getsize(w) / 2 ** 20:.1f} MB)", flush=True)
    return written


# ----------------------------------------------------------------------------- CLI
def _floats(s):
    return tuple(float(v) for v in s.split(",")) if s else None


def main(argv=None):
    from . import storage
    p = argparse.ArgumentParser(prog="python -m FuzeViz.compare", description=__doc__.split("\n")[0])
    p.add_argument("--traj", nargs="+", required=True, help="trajectory files (globs ok), one per configuration")
    p.add_argument("--baseline", default=None, help="trajectory file of the unmodified sampler (same seeds)")
    p.add_argument("--color_by", default="kappa", help="meta key shown as colour on a heat scale")
    p.add_argument("--marker_by", default="onset", help="meta key shown as marker shape")
    p.add_argument("--active_by", default=None, help="meta key: sigma at which the configuration switches on "
                                                     "(hollow markers before)")
    p.add_argument("--cmap", default="YlOrRd", help="sequential matplotlib colormap for --color_by")
    p.add_argument("--color_scale", choices=["auto", "log", "linear"], default="auto")
    p.add_argument("--ref", default=None, help="reference set .pt {'x': [M, ...], 'y': [M]} (lines in 1-D; "
                                               "projection fit for d > 1)")
    p.add_argument("--space", choices=["latents", "denoised"], default="latents")
    p.add_argument("--method", choices=["pca", "means"], default="pca", help="2-D projection (d > 1 only)")
    p.add_argument("--zoom", default=None, help="second panel: lo,hi (1-D) or x0,x1,y0,y1 (d > 1)")
    p.add_argument("--n_show", type=int, default=48, help="particles drawn per configuration")
    p.add_argument("--frames", choices=["log_sigma", "step"], default="log_sigma")
    p.add_argument("--n_frames", type=int, default=120, help="frames for --frames log_sigma")
    p.add_argument("--sigma_stop", type=float, default=None, help="end the log_sigma timeline at this sigma, then "
                                                                   "show the samples")
    p.add_argument("--interp", type=int, default=2, help="sub-frames per recorded step for --frames step")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    p.add_argument("--tail", type=int, default=0, help="trail length in recorded steps")
    p.add_argument("--sigma_data", default="auto", help="x_t shrink scale ('auto' from --ref, 0 = off)")
    p.add_argument("--marker_unit", default="", help="suffix for marker legend values, e.g. 'a'")
    p.add_argument("--note_key", default="note", help="meta key printed at the end of each lane on the last frame")
    p.add_argument("--title", default=None)
    p.add_argument("--gif_dpi", type=int, default=90)
    p.add_argument("--no_anim", action="store_true", help="final-frame PNG only")
    p.add_argument("--name", default="compare")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    files = sorted({f for pat in a.traj for f in (glob.glob(pat) or [pat])} - {a.baseline})
    trajs = [storage.load(f) for f in files]
    base = storage.load(a.baseline) if a.baseline else None
    ref_x = ref_y = None
    if a.ref:
        ref = torch.load(a.ref, map_location="cpu", weights_only=False)
        ref_x, ref_y = ref["x"], ref.get("y")
    sd = a.sigma_data if a.sigma_data == "auto" else float(a.sigma_data)
    compare(trajs, a.out, baseline=base, color_by=a.color_by, marker_by=a.marker_by, active_by=a.active_by,
            cmap=a.cmap, color_scale=a.color_scale, ref_x=ref_x, ref_y=ref_y, space=a.space, method=a.method,
            zoom=_floats(a.zoom), n_show=a.n_show, frames=a.frames, n_frames=a.n_frames, interp=a.interp, fps=a.fps,
            hold=a.hold, tail=a.tail, sigma_data=sd, note_key=a.note_key, title=a.title, gif_dpi=a.gif_dpi,
            name=a.name, anim=not a.no_anim, marker_unit=a.marker_unit, sigma_stop=a.sigma_stop)


if __name__ == "__main__":
    main()
