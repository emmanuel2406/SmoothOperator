"""Helper figures F1 to F5 for the Experiment A slide deck (SLIDES_experiment_A_outline.md, "Figures to make").

Illustrations, not new tests. Every share or count printed on a figure is checked against the report or the named
output file before the figure is written; a mismatch stops the script.

  F1  toy stick figures: the four poses; a pixel average across modes; a per-patch recombination   (no sampler)
  F2  the test data at k = 2 with sampler paths: nearest-pair blending on a list with every combination and on a
      list with one example per coarse mode; the per-feature smoother (no smoothing) on a list missing some
      combinations. simulator.py's smoothers and Heun loop, recorded step by step. No share is printed.
  F3  the rectangle toy's end points, five panels, from rectangle_toy.py's own functions, seeds and settings;
      shares checked against out/rectangle_toy.txt
  F4  the three FuzeViz settings as stacked outcome bars, with fuzeviz_images.outcome(); counts checked against
      the outline (13, 7, 1 at >= 5% other class; 4, 0, 0 turned), which are the right-hand bars of
      out/fuzeviz/overview.png. F4_pairs: the outputs that turned into the other class, start -> output.
  F5  the Section 5 table as stacked horizontal bars

  MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_slides.py      # from the repo root, ~1 min
  -> experiments/multifeature/out/slides/F*.png

Imports engine-free parts of simulator.py, r1_product.py, rectangle_toy.py and fuzeviz_images.py; edits nothing.
"""
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "slides")
FUZ = os.path.join(HERE, "out", "fuzeviz")

# ------------------------------------------------------------------ style: the template's fonts and palette
STYLE = dict(
    font=["IBM Plex Sans", "Arial", "DejaVu Sans"],
    font_dir=os.environ.get("SLIDE_FONTS", os.path.join(os.environ.get("TMPDIR", "/tmp"), "plex")),
    ink="#1B1F2A", ink2="#6B6A64", rule="#DCD7CA", bg="#FFFDF8",   # the template's ink, muted text, rule, frame
    g1="#2D5A8C",      # one group of a feature (template blue)
    g2="#E8955A",      # the other group (template orange)
    gap="#A84A14",     # in a gap / invalid (template rust)
    part="#D9A483",    # partly from the other class (rust, lightened)
    ok="#4E7D55",      # valid in between: the one colour not in the template, which has no green
    new="#1B1F2A",     # new combination (template ink)
    copy="#A9ADB8",    # copy (template grey)
    other="#DCD7CA",   # other valid
)


def set_style(**kw):
    """IBM Plex Sans (the template's body font) if its TTFs are in font_dir; the template embeds it in a form
    matplotlib cannot read. Without them the figures fall back to Arial."""
    STYLE.update(kw)
    import glob
    for f in glob.glob(os.path.join(STYLE["font_dir"], "*.ttf")):
        font_manager.fontManager.addfont(f)
    avail = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in STYLE["font"] if f in avail] or ["DejaVu Sans"]
    print("figure font:", fam[0])
    plt.rcParams.update({"font.family": fam, "font.size": 13, "axes.edgecolor": STYLE["rule"],
                         "axes.labelcolor": STYLE["ink"], "xtick.color": STYLE["ink2"], "ytick.color": STYLE["ink2"],
                         "text.color": STYLE["ink"], "savefig.facecolor": STYLE["bg"], "figure.facecolor": STYLE["bg"],
                         "axes.facecolor": STYLE["bg"], "legend.labelcolor": STYLE["ink"],
                         "mathtext.fontset": "custom", "mathtext.it": f"{fam[0]}:italic", "mathtext.rm": fam[0]})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("wrote", os.path.relpath(p, HERE))


def check(label, got, want, tol=None):
    """Equal as printed: the source prints three decimals (counts: exactly)."""
    same = got == want if tol == 0 else f"{got:.3f}" == f"{want:.3f}"
    if not same:
        raise SystemExit(f"STOP: {label}: this run gives {got:.4f}, the source says {want}. Not drawn.")


# ------------------------------------------------------------------ F1: stick figures
POSES = {("down", "down"): "both hands down", ("up", "down"): "left hand up",
         ("down", "up"): "right hand up", ("up", "up"): "both hands up"}


def stick(left, right, px=120):
    """A stick figure as a grey image in [0, 1] (1 = ink). left/right: 'up' or 'down' (the viewer's left/right)."""
    fig = plt.figure(figsize=(1, 1), dpi=px)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-1, 1); ax.set_ylim(-1.1, 1.1); ax.axis("off")
    lw = 6
    ax.add_patch(plt.Circle((0, 0.62), 0.2, fill=False, lw=lw, color="k"))
    ax.plot([0, 0], [0.42, -0.35], color="k", lw=lw, solid_capstyle="round")
    ax.plot([0, -0.4], [-0.35, -0.95], color="k", lw=lw, solid_capstyle="round")
    ax.plot([0, 0.4], [-0.35, -0.95], color="k", lw=lw, solid_capstyle="round")
    for side, pos in ((-1, left), (1, right)):
        end = (side * 0.72, 0.75) if pos == "up" else (side * 0.62, -0.5)
        ax.plot([0, side * 0.3], [0.2, 0.2], color="k", lw=lw, solid_capstyle="round")
        ax.plot([side * 0.3, end[0]], [0.2, end[1]], color="k", lw=lw, solid_capstyle="round")
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].mean(-1) / 255.0
    plt.close(fig)
    return 1.0 - img


def show_img(ax, img, edge=None):
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(edge or STYLE["rule"]); sp.set_linewidth(1.6 if edge else 0.7)


def f1():
    """Drawn at slide size: F1_poses 2.2 x 1.9 in (slide 3), F1_stick_figures 3.0 x 2.75 in (slide 16)."""
    P = {k: stick(*k) for k in POSES}
    order = [("up", "up"), ("down", "up"), ("up", "down"), ("down", "down")]
    fig, axs = plt.subplots(2, 2, figsize=(2.2, 1.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.99, bottom=0.08, wspace=0.05, hspace=0.32)
    for ax, k in zip(axs.ravel(), order):
        show_img(ax, P[k]); ax.set_xlabel(POSES[k], fontsize=8, color=STYLE["ink2"], labelpad=1.5)
    save(fig, "F1_poses.png")
    for k, name in ((("up", "down"), "F1_pose_left_up.png"), (("down", "up"), "F1_pose_right_up.png")):
        fig = plt.figure(figsize=(0.55, 0.55)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.96]); show_img(ax, P[k])
        save(fig, name)

    a, b = P[("up", "down")], P[("down", "up")]
    blend = 0.5 * (a + b)
    w = a.shape[1] // 2
    recomb = np.concatenate([a[:, :w], b[:, w:]], 1)
    fig = plt.figure(figsize=(3.0, 2.75))
    gs = fig.add_gridspec(3, 7, width_ratios=(1, 0.3, 1, 0.3, 1, 0.3, 1), hspace=0.62, wspace=0.04,
                          left=0.02, right=0.98, top=0.92, bottom=0.08)
    rows = [("copy", None), ("blend across modes", "avg"), ("new combination", "patch")]
    for r, (title, kind) in enumerate(rows):
        if kind is None:
            for c, k in enumerate(order):
                ax = fig.add_subplot(gs[r, 2 * c]); show_img(ax, P[k])
        else:
            out = blend if kind == "avg" else recomb
            if kind == "patch":
                a_ = a.copy(); a_[:, w:] *= 0.18
                b_ = b.copy(); b_[:, :w] *= 0.18
                ins = (a_, b_)
            else:
                ins = (a, b)
            for c, img in enumerate(ins):
                ax = fig.add_subplot(gs[r, 2 * c]); show_img(ax, img)
            for c, sym in ((1, "+"), (3, "→")):
                ax = fig.add_subplot(gs[r, c]); ax.axis("off")
                ax.text(0.5, 0.5, sym, ha="center", va="center", fontsize=13, color=STYLE["ink2"])
            ax = fig.add_subplot(gs[r, 4])
            good = kind == "patch"
            show_img(ax, out, STYLE["ok"] if good else STYLE["gap"])
            ax = fig.add_subplot(gs[r, 6]); ax.axis("off")
            ax.text(0.0, 0.5, "valid pose,\nnot in a list\nof the two" if good else "no pose:\nfaint hands\nup and down",
                    ha="left", va="center", fontsize=7.5, color=STYLE["ok"] if good else STYLE["gap"],
                    linespacing=1.15)
        fig.text(0.02, gs[r, 0].get_position(fig).y1 + 0.012, title, fontsize=9, weight="bold",
                 color=STYLE["ink"], va="bottom")
    save(fig, "F1_stick_figures.png")


# ------------------------------------------------------------------ F2: k = 2 test data with sampler paths
def record(x, r0, S, spe=100):
    """simulator.integrate's Heun loop, with every position kept."""
    import simulator as sim
    steps = max(100, int(math.ceil(spe * math.log(r0 / sim.RHO))))
    sg = np.exp(np.linspace(math.log(r0), math.log(sim.RHO), steps + 1))
    path = [x.copy()]
    for s1, s2 in zip(sg[:-1], sg[1:]):
        k1 = -s1 * S(x, s1 * s1, True)
        xe = x + (s2 - s1) * k1
        x = x + (s2 - s1) * 0.5 * (k1 + -s2 * S(xe, s2 * s2))
        path.append(x.copy())
    return np.stack(path)


def classify(x, A, L):
    """Per sample: 'gap' (some coordinate more than 0.1a outside both groups' hulls, or in the wrong group is not
    possible to tell here, so wrong group counts as valid), 'between' (some coordinate not within 0.05a of a fine
    value), 'copy' (on a list combination), 'new' (on a combination not in the list)."""
    from r1_product import a, means
    mu = means(A)
    ax_ = np.abs(x)
    gap = ((ax_ < A - 1.1 * a) | (ax_ > A + 1.1 * a)).any(1)
    d = np.abs(x[..., None] - mu)
    near = d.min(-1) <= 0.05 * a
    dig = d.argmin(-1)
    keys = {tuple(r) for r in L.tolist()}
    on_list = np.array([tuple(r) in keys for r in dig.tolist()])
    out = np.where(gap, "gap", np.where(~near.all(1), "between", np.where(on_list, "copy", "new")))
    return out


def f2():
    import simulator as sim
    from r1_product import means
    A, r0, n = 3.0, sim.R0_GRID[3.0][6], 60      # onset 1.11, a grid onset of the report's runs at A = 3
    mu = means(A)
    allL = np.array([[i, j] for i in range(4) for j in range(4)], np.uint8)
    rng = np.random.default_rng(5)
    one = np.array([[2 * ci + rng.integers(2), 2 * cj + rng.integers(2)] for ci in range(2) for cj in range(2)],
                   np.uint8)                       # one example in each of the four coarse modes
    some = allL[np.sort(np.random.default_rng(3).choice(16, 6, replace=False))]
    panels = [("Whole-example blending,\nevery combination in the list", allL, "pair_k0.5"),
              ("Whole-example blending,\none example per coarse mode", one, "pair_k0.5"),
              ("Per feature, no smoothing,\n6 of the 16 combinations in the list", some, "exact")]
    col = {"gap": STYLE["gap"], "between": STYLE["ok"], "copy": STYLE["ink"], "new": STYLE["new"]}
    lab = {"gap": "ends in a gap", "between": "ends validly in between", "copy": "copy",
           "new": "new combination (not in the list)"}

    def draw(ax, title, L, sm, seed):
        x0, src = sim.start(L, 2, A, r0, n, np.random.default_rng([21, seed]))
        S = sim.build(sm, mu, L)
        P = record(x0, r0, S)
        cls = classify(P[-1], A, L)
        lim = A + 2.6
        for s in (-1, 1):
            for t in (-1, 1):
                ax.add_patch(Rectangle((s * A - 1.1, t * A - 1.1), 2.2, 2.2, color=STYLE["ink2"], alpha=0.08, lw=0))
        for i in range(n):
            ax.plot(P[:, i, 0], P[:, i, 1], color=col[cls[i]], lw=0.6, alpha=0.55)
        g = np.array(np.meshgrid(mu, mu)).reshape(2, -1).T
        ax.scatter(g[:, 0], g[:, 1], s=12, facecolor="white", edgecolor=STYLE["ink2"], lw=1.0, zorder=3)
        Y = mu[L]
        ax.scatter(Y[:, 0], Y[:, 1], s=20, color=STYLE["copy"], edgecolor=STYLE["ink2"], lw=0.6, zorder=4)
        for c in ("gap", "between", "new", "copy"):
            m = cls == c
            if m.any():
                ax.scatter(P[-1, m, 0], P[-1, m, 1], s=28 if c in ("copy", "new") else 14,
                           marker={"copy": "s", "new": "D"}.get(c, "o"),
                           facecolor="none" if c == "copy" else col[c], edgecolor=col[c], lw=0.9, zorder=5)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.set_xticks([-A, A], ["−A", "+A"], fontsize=8); ax.set_yticks([-A, A], ["−A", "+A"], fontsize=8)
        ax.tick_params(length=2, pad=1.5)
        ax.axhline(0, color=STYLE["rule"], lw=0.8, zorder=0); ax.axvline(0, color=STYLE["rule"], lw=0.8, zorder=0)
        ax.set_title(title, fontsize=8.5, color=STYLE["ink"], pad=3)
        return set(cls)

    from matplotlib.lines import Line2D
    def legend(fig, seen, y):
        h = [Line2D([], [], marker="o", ls="", color=STYLE["copy"], mec=STYLE["ink2"], ms=4.5, label="list example"),
             Line2D([], [], marker="o", ls="", mfc="white", mec=STYLE["ink2"], ms=4.5, label="valid combination")]
        h += [Line2D([], [], marker={"copy": "s", "new": "D"}.get(c, "o"), ls="-", lw=1, color=col[c],
                     mfc="none" if c == "copy" else col[c], ms=4.5, label=lab[c])
              for c in ("between", "gap", "new", "copy") if c in seen]
        fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, y),
                   handlelength=1.6, columnspacing=1.0, handletextpad=0.4)

    fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.0))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.2, wspace=0.18)
    seen = set()
    for i, (ax, p) in enumerate(zip(axs, panels)):
        seen |= draw(ax, *p, i)
    legend(fig, seen, 0.0)
    fig.text(0.99, 0.965, f"k = 2, A = 3, a = 1, onset 1.11, 60 samples per panel; illustration",
             ha="right", fontsize=7.5, color=STYLE["ink2"])
    save(fig, "F2_k2_paths.png")

    fig, axs = plt.subplots(1, 2, figsize=(4.4, 2.55))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.25, wspace=0.18)
    seen = set()
    for i, (ax, p) in enumerate(zip(axs, panels[:2])):
        seen |= draw(ax, *p, i)
    legend(fig, seen, 0.0)
    save(fig, "F2_k2_blending.png")


# ------------------------------------------------------------------ F3: rectangle toy end points
def toy_txt():
    with open(os.path.join(HERE, "out", "rectangle_toy.txt")) as f:
        return f.read().splitlines()


def toy_row(lines, label):
    for ln in lines:
        if ln.startswith(label):
            return [float(v) for v in ln[len(label):].split()]
    raise SystemExit(f"STOP: no row '{label}' in out/rectangle_toy.txt")


def f3():
    import rectangle_toy as rt
    T = toy_txt()
    A, a, R0 = rt.A, rt.a, rt.R0_MAIN
    idx, lw, u_cov, gap_cov, tilt = rt.make_list(rt.N_LIST, 0)
    x0 = rt.starts(idx, R0, rt.N_MAIN)
    idx3, lw3, *_ = rt.make_list(rt.N_LIST, 0, corners=(0, 1, 2))
    x3 = rt.starts(idx3, R0, rt.N_MAIN)
    flow = rt.flow
    res = {}
    res["fact_miss"] = flow(x3, R0, rt.RHO, lambda x, v: rt.score_factored(x, v, lw3, rt.E_L, A))
    res["joint_miss"] = flow(x3, R0, rt.RHO, lambda x, v: rt.score_seg(x, v, lw3, rt.E_L, A))
    res["iso"] = rt.run("iso", x0, R0, lw)
    res["dir"] = rt.run("dir", x0, R0, lw, u=rt.E_L, gap=A)
    u01 = rt.rot(rt.THETA + 0.01)[0]
    res["fact_eps"] = flow(x0[:rt.N_SWEEP], R0, rt.RHO, lambda x, v: rt.score_factored(x, v, lw, u01, A))

    def feats(x):
        return x @ rt.E_L, x @ rt.E_S

    def stats(x):
        zl, zs = feats(x)
        lb = np.abs(zl) <= 0.5 * A
        ss = np.abs(np.abs(zs) - a) <= 0.05 * a
        corner = (np.abs(zs - a) <= 0.05 * a) & (zl > 0) & (np.abs(zl - A) <= 0.05 * A)
        return dict(lb=lb.mean(), cond=ss[lb].mean() if lb.any() else float("nan"), ok=(lb & ss).mean(),
                    corner=corner.mean(), lbm=lb, ssm=ss, cm=corner)

    st = {k: stats(v) for k, v in res.items()}
    # every printed share against out/rectangle_toy.txt
    r7f = toy_row(T, "factored, directions handed")      # large between, sharp|between, diag, top edge, corner
    r7j = toy_row(T, "joint (the list's own score)")
    check("F3 factored, missing corner: at the missing corner", st["fact_miss"]["corner"], r7f[4])
    check("F3 factored, missing corner: sharp if in between", st["fact_miss"]["cond"], r7f[1])
    check("F3 list's own score, missing corner: at the missing corner", st["joint_miss"]["corner"], r7j[4])
    check("F3 list's own score, missing corner: sharp if in between", st["joint_miss"]["cond"], r7j[1])
    r1i = toy_row(T, "iso, c = 1  ")
    r1d = toy_row(T, "dir (handed)")
    check("F3 one radius: success", st["iso"]["ok"], r1i[4])
    check("F3 own score along the large direction: in between", st["dir"]["lb"], r1d[0])
    check("F3 own score along the large direction: sharp if in between", st["dir"]["cond"], r1d[5])
    r5 = toy_row(T, "eps = 0.01 rad (A eps = 0.1 a)")
    check("F3 factored, 0.01 rad off: in between", st["fact_eps"]["lb"], r5[3])
    check("F3 factored, 0.01 rad off: sharp if in between", st["fact_eps"]["cond"], r5[4])

    panels = {
        "fact_miss": ("Corner missing from the list:\nfactored smoother",
                      f"{st['fact_miss']['corner']:.3f} of samples end\nat the missing corner"),
        "joint_miss": ("Corner missing from the list:\nthe list's own score",
                       f"{st['joint_miss']['corner']:.3f} of samples end\nat the missing corner"),
        "iso": ("One radius\nin all directions", f"in between and sharp: {st['iso']['ok']:.3f}"),
        "dir": ("The list's own score,\nalong the large direction",
                f"in between: {st['dir']['lb']:.3f};\nsharp in {st['dir']['cond']:.3f} of those"),
        "fact_eps": ("Factored, direction\n0.01 rad off",
                     f"in between: {st['fact_eps']['lb']:.3f};\nsharp in {st['fact_eps']['cond']:.3f} of those"),
    }

    def draw(ax, key, missing=False, side=False):
        x = res[key]; s = st[key]
        zl, zs = feats(x)
        ok = s["lbm"] & s["ssm"]
        blur = s["lbm"] & ~s["ssm"]
        other = ~s["lbm"]
        jit = np.random.default_rng(0).normal(0, 0.12, len(zl))
        ax.scatter(zl[other] + jit[other], zs[other], s=1.5, color=STYLE["copy"], alpha=0.35, lw=0)
        ax.scatter(zl[blur], zs[blur], s=2, color=STYLE["gap"], alpha=0.6, lw=0)
        ax.scatter(zl[ok], zs[ok], s=2, color=STYLE["ok"], alpha=0.6, lw=0)
        if missing:
            c = s["cm"]
            ax.scatter(zl[c] + jit[c], zs[c], s=3, color=STYLE["new"], alpha=0.8, lw=0, zorder=4)
        for sl in (-1, 1):
            for ss in (-1, 1):
                gone = missing and sl > 0 and ss > 0
                ax.scatter(sl * A, ss * a, s=40, marker="o", facecolor="none",
                           edgecolor=STYLE["new"] if gone else STYLE["ink"], lw=1.0, ls="--" if gone else "-",
                           zorder=5)
        ax.axvspan(-0.5 * A, 0.5 * A, color=STYLE["ok"], alpha=0.06, lw=0)
        ax.set_xlim(-1.35 * A, 1.35 * A); ax.set_ylim(-1.9 * a, 1.9 * a)
        ax.set_xticks([-A, 0, A], ["−A", "0", "+A"], fontsize=7.5); ax.set_yticks([-a, a], ["−a", "+a"], fontsize=7.5)
        ax.tick_params(length=2, pad=1.5)
        t, note = panels[key]
        if side:                                    # stacked panels: one-line title, the shares to the right
            ax.set_title(t.replace("\n", " "), fontsize=7.5, color=STYLE["ink"], pad=3, loc="left")
            ax.text(1.05, 0.5, note, transform=ax.transAxes, ha="left", va="center", fontsize=7, linespacing=1.2,
                    color=STYLE["ink"], weight="bold")
        else:
            ax.set_title(t, fontsize=8, color=STYLE["ink"], pad=3, linespacing=1.1)
            ax.text(0.5, -0.3, note, transform=ax.transAxes, ha="center", va="top", fontsize=8, linespacing=1.15,
                    color=STYLE["ink"], weight="bold")

    from matplotlib.lines import Line2D
    def legend(fig, missing, y):
        h = [Line2D([], [], marker="o", ls="", color=STYLE["ok"], ms=6, label="large in between, small sharp"),
             Line2D([], [], marker="o", ls="", color=STYLE["gap"], ms=6, label="large in between, small blurred"),
             Line2D([], [], marker="o", ls="", color=STYLE["copy"], ms=6, label="large not in between")]
        if missing:
            h.append(Line2D([], [], marker="o", ls="", color=STYLE["new"], ms=6, label="at the missing corner"))
        fig.legend(handles=h, loc="lower center", ncol=2 if missing or fig.get_figwidth() > 3 else 1, frameon=False,
                   fontsize=7, bbox_to_anchor=(0.5, y), handletextpad=0.2, columnspacing=1.0)

    keys = ["fact_miss", "joint_miss", "iso", "dir", "fact_eps"]
    # (name, panels, figure size, grid rows): the full strip; slots of backup slides B8a (stacked) and B8b
    for name, ks, size, nr in (("F3_rectangle_toy.png", keys, (8.6, 2.4), 1),
                               ("F3_missing_corner.png", keys[:2], (3.4, 2.5), 1),
                               ("F3_reverse.png", keys[2:], (3.15, 2.85), 3)):
        fig, axs = plt.subplots(nr, len(ks) // nr, figsize=size, squeeze=False)
        if nr == 1:
            fig.subplots_adjust(left=0.08, right=0.99, top=0.79, bottom=0.47 if len(ks) < 4 else 0.4, wspace=0.28)
        else:
            fig.subplots_adjust(left=0.08, right=0.56, top=0.93, bottom=0.2, hspace=0.95)
        for ax, k in zip(axs.ravel(), ks):
            draw(ax, k, missing=k.endswith("miss"), side=nr > 1)
        legend(fig, any(k.endswith("miss") for k in ks), 0.0)
        if nr == 1:                                 # the stacked version's slide caption says this instead
            fig.text(0.01, 0.995, "Large feature across (A = 10), small feature up (a = 1, stretched); lists of 400",
                     fontsize=6.5, color=STYLE["ink2"], va="top")
        save(fig, name)


# ------------------------------------------------------------------ F4: FuzeViz outcome bars
CELLS = (("sandal_sneaker_100", "Sandal/Sneaker\n100 per class"),
         ("sandal_sneaker_1000", "Sandal/Sneaker\n1000 per class"),
         ("bag_boot_1000", "Bag/Ankle boot\n1000 per class"))
WANT_HOT, WANT_TURNED = (13, 7, 1), (4, 0, 0)       # the outline's caption, slide 12


def f4():
    import fuzeviz_images as fz
    groups = ("copied one training image", "blended within its own class",
              "at least 5% from the other class", "turned into the other class")
    cols = (STYLE["copy"], STYLE["ok"], STYLE["part"], STYLE["gap"])
    counts = []
    for (cell, _), hot, turned in zip(CELLS, WANT_HOT, WANT_TURNED):
        J = json.load(open(os.path.join(FUZ, cell, "experiment_a.json")))
        I = np.load(os.path.join(FUZ, cell, "images.npz"))
        chi = np.array([p["chi"] for p in J["particles"]]); beta = np.array([p["beta"] for p in J["particles"]])
        if not (np.allclose(chi, I["chi"]) and np.allclose(beta, I["beta"])):
            raise SystemExit(f"STOP: {cell}: experiment_a.json and images.npz disagree")
        o = fz.outcome(chi, beta, I["switched"])
        c = np.bincount(o, minlength=4)
        right = np.bincount(fz.states(I["chi_t"], I["beta_t"])[-1], minlength=4)   # overview.png's right-hand bar
        if (c != right).any():
            raise SystemExit(f"STOP: {cell}: outcome() gives {c}, overview.png's right bar {right}")
        check(f"F4 {cell}: at least 5% other class", c[2] + c[3], hot, 0)
        check(f"F4 {cell}: turned", c[3], turned, 0)
        check(f"F4 {cell}: switched_class", J["switched_class"], turned, 0)
        counts.append(c)
    counts = np.array(counts)
    fig, ax = plt.subplots(figsize=(4.3, 2.2))
    fig.subplots_adjust(left=0.01, right=0.54, top=0.97, bottom=0.17)
    for i, c in enumerate(counts):
        b = 0
        for k in range(4):
            if c[k]:
                ax.bar(i, c[k], bottom=b, width=0.62, color=cols[k], lw=0)
                big = c[k] >= 9
                ax.text(i + (0 if big else 0.36), b + c[k] / 2, str(c[k]), ha="center" if big else "left",
                        va="center", fontsize=8, weight="bold",
                        color="white" if big and k in (1, 3) else STYLE["ink"])
            b += c[k]
    ax.set_xticks(range(3), [lab for _, lab in CELLS], fontsize=7)
    ax.tick_params(length=0, pad=2)
    ax.set_yticks([]); ax.set_ylim(0, 132); ax.set_xlim(-0.55, 2.7)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=cols[k], label=groups[k]) for k in (3, 2, 1, 0)], loc="center left",
               bbox_to_anchor=(0.54, 0.56), frameon=False, fontsize=7.5, title="Final output, of 128",
               title_fontsize=8, alignment="left", handlelength=1.2, handletextpad=0.5)
    save(fig, "F4_fuzeviz_outcomes.png")

    # the outputs that turned into the other class, start -> output
    I = np.load(os.path.join(FUZ, "sandal_sneaker_100", "images.npz"))
    names = list(I["names"])
    idx = np.nonzero(I["switched"])[0]
    idx = idx[np.argsort(-I["chi"][idx])]
    nc = len(idx)                                   # one row: start -> output, four times
    nr = 1
    fig, axs = plt.subplots(nr, 4 * nc - 1, figsize=(4.5, 0.8), squeeze=False,
                            gridspec_kw=dict(width_ratios=((1, 0.42, 1, 0.5) * nc)[:4 * nc - 1]))
    fig.subplots_adjust(left=0.01, right=0.955, top=0.97, bottom=0.2, wspace=0.05)
    for a_ in np.ravel(axs):
        a_.axis("off")
    for r, i in enumerate(idx):
        row, c0 = r // nc, 4 * (r % nc)
        sc = int(I["start_class"][i])
        for c, key in ((0, "start"), (2, "output")):
            ax = axs[row, c0 + c]; ax.axis("on")
            ax.imshow(I[key][i].astype(np.float32), cmap="gray_r", vmin=-1, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(STYLE["rule"] if c == 0 else STYLE["gap"]); sp.set_linewidth(1 if c == 0 else 2)
        axs[row, c0].set_xlabel(names[sc], fontsize=6.5, labelpad=1, color=STYLE["ink2"])
        axs[row, c0 + 2].set_xlabel(f"became {names[1 - sc]}", fontsize=6, labelpad=1, color=STYLE["gap"],
                                    weight="bold")
        axs[row, c0 + 1].text(0.5, 0.55, "→", ha="center", va="center", fontsize=10, color=STYLE["ink2"])
    check("F4 pairs: turned outputs drawn", len(idx), WANT_TURNED[0], 0)
    save(fig, "F4_turned_pairs.png")


# ------------------------------------------------------------------ F5: Section 5 table as bars
F5_ROWS = (("Exact score over the list", dict(gap=0.000, copy=1.000, new=0.000, between=0.000, other=0.000)),
           ("Whole examples, nearest pair", dict(gap=0.381, copy=0.527, new=0.004, between=0.009, other=0.079)),
           ("Per feature, no smoothing", dict(gap=0.000, copy=0.001, new=0.999, between=0.000, other=0.000)),
           ("Per feature, with smoothing", dict(gap=0.000, copy=0.000, new=0.868, between=0.132, other=0.000)))


def f5():
    segs = (("copy", "copy", STYLE["copy"]), ("gap", "in a gap", STYLE["gap"]),
            ("new", "new combination", STYLE["new"]), ("between", "in between only", STYLE["ok"]),
            ("other", "other valid", STYLE["other"]))
    fig, ax = plt.subplots(figsize=(5.3, 2.25))
    fig.subplots_adjust(left=0.33, right=0.98, top=0.8, bottom=0.17)
    for i, (name, r) in enumerate(F5_ROWS):
        y = len(F5_ROWS) - 1 - i
        x = 0
        for key, _, c in segs:
            v = r[key]
            if v > 0:
                ax.barh(y, v, left=x, height=0.62, color=c, lw=0)
                if v >= 0.1:
                    ax.text(x + v / 2, y, f"{v:.3f}", ha="center", va="center", fontsize=8, weight="bold",
                            color=STYLE["ink"] if key in ("copy", "other") else "white")
            x += v
    ax.set_yticks(range(len(F5_ROWS)), [n for n, _ in F5_ROWS][::-1], fontsize=8.5)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=7.5)
    ax.set_xlabel("share of samples", fontsize=7.5, color=STYLE["ink2"], labelpad=1)
    for sp in ("right", "top", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in segs], loc="upper center", ncol=5, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.6, 1.02), handlelength=1.0, columnspacing=0.9, handletextpad=0.4)
    save(fig, "F5_section5_bars.png")


# ------------------------------------------------------------------ the one displayed equation (slide 17)
def eq():
    with plt.rc_context({"mathtext.fontset": "stix"}):
        fig = plt.figure(figsize=(3.4, 0.42))
        fig.text(0.5, 0.5, r"$\log\, p_t(x) \;=\; \ell_L(x_L) \,+\, \ell_S(x_S)$", ha="center", va="center",
                 fontsize=15, color=STYLE["ink"])
        os.makedirs(OUT, exist_ok=True)
        fig.savefig(os.path.join(OUT, "EQ_slide16.png"), dpi=300, transparent=True)
        plt.close(fig)
        print("wrote out/slides/EQ_slide16.png")


def main():
    set_style()
    only = set(sys.argv[1:])
    for name, f in (("F1", f1), ("F2", f2), ("F3", f3), ("F4", f4), ("F5", f5), ("EQ", eq)):
        if not only or name in only:
            f()


if __name__ == "__main__":
    main()
