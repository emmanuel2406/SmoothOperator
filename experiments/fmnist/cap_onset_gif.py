"""Side-by-side UMAP GIFs with the ONSET as the panel axis (one GIF per kappa), for trajectories from cap_record.py.

    .venv/bin/python experiments/fmnist/cap_onset_gif.py --run experiments/sd_out/fmnist/s2c2 \\
        --dir experiments/sd_out/fmnist/s2c2/gaincap/traj_onset --groups "Sneaker,Sandal|Shirt,Coat"

Sampling was data-free (pure Gaussian noise x_T = 80 z, D_theta / capped D_theta only). Here, offline, the training set
is the UMAP's reference and the endpoint test. An endpoint is "between groups" (e.g. shoes vs tops) when either
  kNN:        its --knn nearest training images have the top group under --mix_share of them, or
  classifier: the run's trained classifier (classifier.pt, offline) puts less than 1 - --clf_band of its probability
              on any one group (two groups: p(group 1) in [clf_band, 1 - clf_band]).
The kNN test misses pixel blends whose nearest images all come from one group; the classifier test catches those.
Between-group particles are drawn with black-edged markers and thicker trails.

Writes to <dir>/../umap_onset/:
  onset_kappa<k>.gif   panels: uncapped D_theta, then each onset r0 (cap on for sigma <= r0); one GIF per kappa
  onset_compare.png    final frame for every (kappa, onset), with the between-group count per panel
  between_groups.csv   per (kappa, onset): between-group endpoints (union, kNN, classifier), between-class (kNN), n
The fitted UMAP is pickled to <out>/projector.pkl and reused (delete it to refit).
"""

import argparse
import csv
import glob
import os
import pickle
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import classifier as C  # noqa: E402
import store  # noqa: E402
from esf import load_reference  # noqa: E402

import FuzeViz as F  # noqa: E402
from FuzeViz.viz import PALETTE, _limits, _mpl, _ref_layer, nearest, subsample  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--dir", required=True, help="trajectory dir written by cap_record.py --out")
p.add_argument("--groups", default="Sneaker,Sandal|Shirt,Coat")
p.add_argument("--knn", type=int, default=10)
p.add_argument("--mix_share", type=float, default=0.7)
p.add_argument("--clf_band", type=float, default=0.2, help="classifier test: top-group probability < 1 - clf_band")
p.add_argument("--fit_per_class", type=int, default=500)
p.add_argument("--out", default=None)
p.add_argument("--fps", type=int, default=10)
p.add_argument("--interp", type=int, default=3)
p.add_argument("--tail", type=int, default=5)
p.add_argument("--gif_dpi", type=int, default=90)
p.add_argument("--no_gif", action="store_true", help="counts + onset_compare.png only")
a = p.parse_args()

out = a.out or os.path.join(os.path.dirname(a.dir.rstrip("/")), "umap_onset")
os.makedirs(out, exist_ok=True)
cfg = store.load_json(a.run, "config.json")
classes = cfg["classes"]
X, Y = load_reference(cfg["class_idx"])
lut = {c.lower(): j for j, c in enumerate(classes)}
gid = torch.zeros(len(classes), dtype=torch.long)
for gi, grp in enumerate(a.groups.split("|")):
    for c in grp.split(","):
        gid[lut[c.strip().lower()]] = gi
gnames = [" / ".join(g.split(",")) for g in a.groups.split("|")]

files = sorted(glob.glob(os.path.join(a.dir, "traj_r*_*.pt")))
if not files:
    sys.exit(f"no trajectories in {a.dir} (pull them: modal volume get ... {a.dir})")
T = {}
for f in files:
    m = re.match(r"traj_r([0-9.]+)_(.+)\.pt", os.path.basename(f))
    T[(float(m.group(1)), m.group(2))] = torch.load(f, weights_only=False)
onsets = sorted({k[0] for k in T})
kappas = sorted({float(c[5:]) for _, c in T if c.startswith("cap_k")})
print(f"[onset_gif] onsets {onsets}, kappa {kappas}, {len(T)} trajectory files", flush=True)

pk = os.path.join(out, "projector.pkl")
xf, yf = subsample(X.float(), Y.long(), a.fit_per_class, 0)
if os.path.exists(pk):
    P = pickle.load(open(pk, "rb"))
else:
    print(f"[onset_gif] fitting UMAP on {len(xf)} training images", flush=True)
    P = F.Projector("umap").fit(xf.flatten(1), yf)
    pickle.dump(P, open(pk, "wb"))
ref_xy = P.transform(xf.flatten(1)).numpy()
Xn = X.float().flatten(1)
clf, _ = C.load_classifier(a.run)
G = torch.zeros(len(classes), int(gid.max()) + 1).scatter_(1, gid[:, None], 1.0)  # class -> group indicator


def endpoint_info(final):
    """Final class (NN1), between-class (kNN), between-group: union, kNN, classifier."""
    _, idx = nearest(final.flatten(1).float(), Xn, a.knn)
    nb = Y[idx]
    cls = nb[:, 0]
    cshare = torch.stack([torch.bincount(r, minlength=len(classes)).max() for r in nb]).float() / a.knn
    gshare = torch.stack([torch.bincount(gid[r], minlength=int(gid.max()) + 1).max() for r in nb]).float() / a.knn
    with torch.no_grad():
        pg = clf(final.float().clamp(-1, 1)).softmax(1) @ G  # [N, groups]
    bg_knn, bg_clf = (gshare < a.mix_share).numpy(), (pg.max(1).values < 1 - a.clf_band).numpy()
    return cls.numpy(), (cshare < a.mix_share).numpy(), bg_knn | bg_clf, bg_knn, bg_clf


proj, info = {}, {}
for key, tr in T.items():
    den = tr["denoised"].float()
    den = torch.cat([den, tr["latents"][-1:].float()])  # last frame: the sample itself
    proj[key] = np.stack([P.transform(den[t].flatten(1)).numpy() for t in range(len(den))])
    info[key] = endpoint_info(tr["latents"][-1])
rows = []
for kp in kappas:
    for r0 in onsets:
        cls, bc, bg, bk, bq = info[(r0, f"cap_k{kp:g}")]
        rows.append({"kappa": kp, "r0": r0, "n": len(cls), "between_groups": int(bg.sum()), "bg_knn": int(bk.sum()),
                     "bg_clf": int(bq.sum()), "between_classes": int(bc.sum())})
for r0 in onsets[:1]:
    cls, bc, bg, bk, bq = info[(r0, "ref")]
    rows.insert(0, {"kappa": "uncapped", "r0": "-", "n": len(cls), "between_groups": int(bg.sum()), "bg_knn": int(bk.sum()),
                    "bg_clf": int(bq.sum()), "between_classes": int(bc.sum())})
with open(os.path.join(out, "between_groups.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(f"[onset_gif] kappa={r['kappa']!s:9s} r0={r['r0']!s:6s} between groups {r['between_groups']:3d} / {r['n']} "
          f"(kNN {r['bg_knn']:3d}, classifier {r['bg_clf']:3d}), between classes {r['between_classes']:3d}", flush=True)

plt = _mpl()
xl, yl = _limits(ref_xy, *[v[-6:] for v in proj.values()])
lab = lambda r0: "throughout" if r0 >= 79 else f"r₀ = {r0:g}"


def endpoints(ax, xy, cls, bg, s=34):
    m = ~bg
    ax.scatter(xy[m, 0], xy[m, 1], s=s, c=[PALETTE[c % 8] for c in cls[m]], edgecolors="white", linewidths=0.8, zorder=5)
    if bg.any():
        ax.scatter(xy[bg, 0], xy[bg, 1], s=s * 2.2, c=[PALETTE[c % 8] for c in cls[bg]], marker="D", edgecolors="black",
                   linewidths=1.4, zorder=6)


# ------------------------------------------------------------------ static overview
panels = [("ref", onsets[0])] + [(None, r0) for r0 in onsets]
fig, axes = plt.subplots(len(kappas), len(panels), figsize=(3.0 * len(panels), 3.0 * len(kappas) + 0.9), squeeze=False)
for i, kp in enumerate(kappas):
    for j, (kind, r0) in enumerate(panels):
        key = (r0, "ref") if kind == "ref" else (r0, f"cap_k{kp:g}")
        ax = axes[i, j]
        _ref_layer(ax, ref_xy, yf, classes)
        cls, bc, bg = info[key][:3]
        endpoints(ax, proj[key][-1], cls, bg, s=22)
        ax.set_xlim(*xl), ax.set_ylim(*yl), ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(("uncapped D_θ" if kind == "ref" else lab(r0)) + f"\nbetween groups: {int(bg.sum())}", fontsize=8)
        if j == 0:
            ax.set_ylabel(f"κ = {kp:g}", fontsize=10)
n = len(next(iter(info.values()))[0])
fig.suptitle(f"Endpoints of {n} pure-noise seeds on a shared UMAP. Black-edged diamonds: between groups "
             f"({gnames[0]} vs {gnames[1]}: < {a.mix_share:.0%} of the {a.knn} nearest training images from one group, or "
             f"classifier group probability < {1 - a.clf_band:.0%})",
             fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(out, "onset_compare.png"), dpi=130)
plt.close(fig)
print(f"[onset_gif] wrote {out}/onset_compare.png", flush=True)

if a.no_gif:
    sys.exit(0)

# ------------------------------------------------------------------ GIFs: panels = uncapped + onsets, one per kappa
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

for kp in kappas:
    keys = [(onsets[0], "ref")] + [(r0, f"cap_k{kp:g}") for r0 in onsets]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys), 3.8), squeeze=False)
    axes = axes[0]
    trs = [proj[k] for k in keys]
    Tn, N = trs[0].shape[:2]
    sig = np.asarray(T[keys[0]]["sigmas"], dtype=float)
    frames = [(t, f / a.interp) for t in range(Tn - 1) for f in range(a.interp)] + [(Tn - 1, 0.0)] * (2 * a.fps)
    arts, done = [], set()
    for ax, k, tr in zip(axes, keys, trs):
        _ref_layer(ax, ref_xy, yf, classes)
        ax.set_xlim(*xl), ax.set_ylim(*yl), ax.set_xticks([]), ax.set_yticks([])
        cls, bc, bg = info[k][:3]
        ax.set_title(("uncapped D_θ" if k[1] == "ref" else lab(k[0])) + f"  (between groups: {int(bg.sum())})", fontsize=8)
        cols = [PALETTE[c % 8] for c in cls]
        lines = [ax.plot([], [], color=cols[i], lw=2.0 if bg[i] else 0.7, alpha=0.9 if bg[i] else 0.45,
                         zorder=3 if bg[i] else 2)[0] for i in range(N)]
        dots = ax.scatter(tr[0, :, 0], tr[0, :, 1], s=[30 if b else 10 for b in bg], c=cols,
                          edgecolors=["black" if b else "white" for b in bg], linewidths=0.6, zorder=4)
        arts.append((tr, lines, dots, cls, bg, ax))
    txt = fig.text(0.5, 0.02, "", ha="center", fontsize=10)
    fig.suptitle(f"gain cap κ = {kp:g}, onset varies by panel. {N} pure-noise seeds, D(x_t) on a shared UMAP; colour = "
                 f"final class; thick / black-edged = ends between groups ({gnames[0]} vs {gnames[1]})", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))

    def draw(fr):
        t, w = fr
        s_now = sig[t] if w == 0 or t + 1 >= len(sig) else sig[t] * (1 - w) + sig[t + 1] * w
        on = [lab(r0) for r0 in onsets if s_now <= r0]
        txt.set_text(f"σ = {s_now:6.3f}    cap active in: {', '.join(on) if on else 'none yet'}")
        for j, (tr, lines, dots, cls, bg, ax) in enumerate(arts):
            pos = tr[t] if w == 0 else tr[t] * (1 - w) + tr[min(t + 1, Tn - 1)] * w
            lo = max(0, t - a.tail)
            for i, ln in enumerate(lines):
                ln.set_data(np.r_[tr[lo:t + 1, i, 0], pos[i, 0]], np.r_[tr[lo:t + 1, i, 1], pos[i, 1]])
            dots.set_offsets(pos)
            if t == Tn - 1 and j not in done:
                done.add(j)
                dots.set_visible(False)
                endpoints(ax, tr[-1], cls, bg)
        return []

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    path = os.path.join(out, f"onset_kappa{kp:g}.gif")
    anim.save(path, writer=PillowWriter(fps=a.fps), dpi=a.gif_dpi)
    plt.close(fig)
    print(f"[onset_gif] wrote {path} ({os.path.getsize(path) / 2**20:.1f} MB)", flush=True)
