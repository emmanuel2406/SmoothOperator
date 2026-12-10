"""One seed of the cap_sweep grid (cap_grid_seed<seed>.png), re-run with its exact trajectories and animated on the
shared UMAP (FuzeViz), one path per (kappa, onset) plus uncapped D_theta.

    .venv/bin/python experiments/fmnist/cap_seed_gif.py --run experiments/sd_out/fmnist/s2c2 --seed 2056 \\
        --kappa 0.25 0.5 --r0_range 1.5 6.3

The replay reproduces cap_sweep.py exactly: x_T = 80 z (z from the seed's own generator, pure Gaussian noise), the shared
D_theta prefix with snapshots at every grid onset, then sigma_schedule(ode_steps, SIGMA_MIN, r0) with GainCap from the
snapshot, using the same power-iteration start vector the sweep used (this seed's row of its capped batch). Sampling calls
D_theta only. Offline, the endpoints are checked against the images stored in the shard, the training set is the UMAP
reference, and the run's classifier labels the final samples.

Writes to <out> (default <run>/gaincap/seed<seed>/):
  traj_<cell>_r<r0>.pt     latents / denoised / sigmas per path (FuzeViz trajectory format)
  seed<seed>_umap.gif      left: D(x_t) on the UMAP (colour = onset, marker = kappa, hollow until the cap switches on);
                           right: the current D(x_t) image of every path
"""

import argparse
import glob
import math
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import classifier as C  # noqa: E402
import store  # noqa: E402
from esf import load_reference  # noqa: E402
from gaincap import GainCap, _orth  # noqa: E402
from model import SIGMA_MAX, SIGMA_MIN, sigma_schedule  # noqa: E402
from sample import load_run  # noqa: E402

from FuzeViz.viz import _limits, _mpl, _ref_layer, subsample  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5])
p.add_argument("--r0_range", type=float, nargs=2, default=[1.5, 6.3], help="grid onsets within this range (as labelled)")
p.add_argument("--shards", default=None, help="dir with shard_*.pt (default <run>/gaincap)")
p.add_argument("--projector", default=None, help="pickled FuzeViz Projector (default <run>/gaincap/umap_onset/projector.pkl)")
p.add_argument("--fit_per_class", type=int, default=500)
p.add_argument("--out", default=None)
p.add_argument("--frames", type=int, default=120, help="animation frames from sigma = 80 to sigma_min")
p.add_argument("--fps", type=int, default=12)
p.add_argument("--dpi", type=int, default=90)
a = p.parse_args()

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
gdir = a.shards or os.path.join(a.run, "gaincap")
out = a.out or os.path.join(gdir, f"seed{a.seed}")
os.makedirs(out, exist_ok=True)

# ------------------------------------------------------------------ the shard that holds this seed, and its settings
for f in sorted(glob.glob(os.path.join(gdir, "shard_*.pt"))):
    R = torch.load(f, weights_only=False)
    hit = (R["seeds"] == a.seed).nonzero()
    if len(hit):
        j = int(hit[0, 0])
        break
else:
    sys.exit(f"seed {a.seed} is in no shard under {gdir}")
A = R["args"]
onsets = R["onsets"]
lo, hi = a.r0_range
sel = [o for o in onsets if lo - 0.05 <= round(o, 1) <= hi + 0.05]
bstart = (j // A["batch"]) * A["batch"]
bsize = min(A["batch"], A["n"] - bstart)
print(f"[seed_gif] seed {a.seed}: {os.path.basename(f)} row {j}; onsets {[round(o, 3) for o in sel]}; kappa {a.kappa}; "
      f"capped batch {A['seed0'] + bstart}.. (size {bsize}), row {j - bstart}", flush=True)

model, cfg = load_run(a.run, "cpu")
model.requires_grad_(False)
D = lambda x, t: model.denoiser(x, t)


class SeedCap(GainCap):
    """GainCap whose cold-start direction is this seed's row of the sweep's batch start (same numbers as the sweep)."""

    def __init__(self, *args, v0, **kw):
        super().__init__(*args, **kw)
        self.v0 = v0

    def _eig(self, x, t):
        if self.V is None:
            self.V, n = self.v0.clone(), self.n_power
            self.n_power = self.n_power_init  # first call: cold-start iteration count
            try:
                return super()._eig(x, t)
            finally:
                self.n_power = n
        return super()._eig(x, t)


gen = torch.Generator().manual_seed(A["seed0"] + bstart)
v0 = _orth(torch.randn((bsize, 1, 1, 32, 32), generator=gen))[j - bstart:j - bstart + 1]


@torch.no_grad()
def heun(fn, x, sig):
    """model.sample_ode's Heun loop, recording x_t and the denoiser output the sampler used at each step."""
    lat, den = [x.clone()], []
    for i in range(len(sig) - 1):
        s0, s1 = float(sig[i]), float(sig[i + 1])
        d = fn(x, s0 ** 2)
        den.append(d.clone())
        d0 = (x - d) / s0
        x_next = x + (s1 - s0) * d0
        if s1 > 0:
            x_next = x + (s1 - s0) * 0.5 * (d0 + (x_next - fn(x_next, s1 ** 2)) / s1)
        x = x_next
        lat.append(x.clone())
    return lat, den


# ------------------------------------------------------------------ replay: shared prefix, then each path
z = torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(a.seed))
r0s = sorted(A["r0"]) if A["r0"] else torch.logspace(math.log10(0.35), math.log10(18.5), 12).tolist()
psig = sorted(set(sigma_schedule(A["prefix_steps"], min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
plat, pden = heun(D, z * SIGMA_MAX, psig)
snap = {r: next(i for i, s in enumerate(psig) if abs(s - r) < 1e-9) for r in sel}

paths = {}  # name -> dict(sigmas, latents, denoised, kappa, r0)
sched = sigma_schedule(A["ode_steps"], SIGMA_MIN, SIGMA_MAX)
lat, den = heun(D, z * SIGMA_MAX, sched)
paths["uncapped"] = {"sigmas": sched.tolist(), "latents": lat, "denoised": den, "kappa": None, "r0": None}
for kp in a.kappa:
    for r0 in sel:
        i0 = snap[r0]
        sched = sigma_schedule(A["ode_steps"], SIGMA_MIN, r0)
        cap = SeedCap(D, t0=r0 * r0, kappa=kp, n_power=A["n_power"], n_power_init=A["n_power_init"],
                      delta_mode=A["delta"], v0=v0)
        lat, den = heun(cap, plat[i0], sched)
        paths[f"k{kp:g}_r{r0:.2f}"] = {"sigmas": psig[:i0] + sched.tolist(), "latents": plat[:i0] + lat,
                                       "denoised": pden[:i0] + den, "kappa": kp, "r0": r0}
        print(f"[seed_gif] kappa={kp:g} r0={r0:.2f}: done", flush=True)

# ------------------------------------------------------------------ check against the grid (shard images)
keep = lambda x: ((x[0, 0, 2:-2, 2:-2].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
oi = {round(o, 6): k for k, o in enumerate(onsets)}
checks = [("uncapped", R["cells"].index("ref"), len(onsets) - 1)] + \
         [(n, R["cells"].index(f"cap_k{P['kappa']:g}"), oi[round(P["r0"], 6)]) for n, P in paths.items() if P["kappa"]]
for n, c, o in checks:
    diff = (keep(paths[n]["latents"][-1]).int() - R["img"][c, o, j].int()).abs()
    print(f"[seed_gif] {n:14s} endpoint vs grid image: max |diff| {int(diff.max()):3d}/255, mean {diff.float().mean():.2f}",
          flush=True)

for n, P in paths.items():
    store.save_torch({"latents": torch.cat(P["latents"]).half(), "denoised": torch.cat(P["denoised"]).half(),
                      "sigmas": torch.tensor(P["sigmas"]), "labels": None,
                      "meta": {"run": a.run, "seed": a.seed, "kappa": P["kappa"], "r0": P["r0"], "solver": "heun",
                               "note": "replay of cap_sweep.py; D_theta prefix then capped schedule; VE"}},
                     out, f"traj_{n}.pt")

# ------------------------------------------------------------------ offline: UMAP projection and final labels
classes = cfg["classes"]
X, Y = load_reference(cfg["class_idx"])
xf, yf = subsample(X.float(), Y.long(), a.fit_per_class, 0)
pk = a.projector or os.path.join(gdir, "umap_onset", "projector.pkl")
P_ = pickle.load(open(pk, "rb"))
ref_xy = P_.transform(xf.flatten(1)).numpy()
clf, _ = C.load_classifier(a.run)
for P in paths.values():
    seq = torch.cat(P["denoised"] + [P["latents"][-1]])  # D(x_t) per step, then the sample itself at sigma = 0
    P["xy"] = P_.transform(seq.flatten(1).float()).numpy()
    P["img"] = seq[:, 0, 2:-2, 2:-2].float().clamp(-1, 1).numpy()
    P["ls"] = np.log(np.r_[np.asarray(P["sigmas"][:-1], float), SIGMA_MIN * 0.5])  # sigma = 0 drawn at sigma_min / 2
    with torch.no_grad():
        P["label"] = classes[int(clf(P["latents"][-1].clamp(-1, 1)).argmax(1))]


def at(P, key, ls):
    """Value of a path at log-sigma ls, linear in log sigma between recorded steps."""
    xs = P["ls"][::-1]
    v = P[key][::-1]
    k = int(np.clip(np.searchsorted(xs, ls), 1, len(xs) - 1))
    w = float(np.clip((ls - xs[k - 1]) / (xs[k] - xs[k - 1]), 0, 1))
    return v[k - 1] * (1 - w) + v[k] * w


# ------------------------------------------------------------------ GIF
plt = _mpl()
import matplotlib.gridspec as gridspec  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

cmap = plt.get_cmap("plasma")
ocol = {r0: cmap(0.08 + 0.8 * i / max(len(sel) - 1, 1)) for i, r0 in enumerate(sel)}
marks = ["o", "^", "s", "D", "P"]
kmark = {kp: marks[i % len(marks)] for i, kp in enumerate(a.kappa)}
col = lambda P: "black" if P["kappa"] is None else ocol[P["r0"]]
mk = lambda P: "*" if P["kappa"] is None else kmark[P["kappa"]]

lsf = np.r_[np.linspace(math.log(SIGMA_MAX), math.log(SIGMA_MIN), a.frames), [math.log(SIGMA_MIN * 0.5)] * (2 * a.fps)]
xl, yl = _limits(ref_xy, *[P["xy"][-8:] for P in paths.values()])

nk, no = len(a.kappa), len(sel)
fig = plt.figure(figsize=(6.2 + 1.45 * (no + 1), 1.0 + 1.75 * max(nk, 2) + 0.6))
gs = gridspec.GridSpec(max(nk, 2), 4 + 1 + 1 + no, figure=fig, wspace=0.08, hspace=0.25,
                       width_ratios=[1] * 4 + [1, 0.42] + [1] * no)
ax = fig.add_subplot(gs[:, :4])
_ref_layer(ax, ref_xy, yf, classes)
ax.set_xlim(*xl), ax.set_ylim(*yl), ax.set_xticks([]), ax.set_yticks([])
arts = {}
for n, P in paths.items():
    ln, = ax.plot([], [], color=col(P), lw=1.6 if P["kappa"] else 1.2, alpha=0.85, zorder=3)
    dot = ax.scatter([0], [0], s=150 if P["kappa"] is None else 70, marker=mk(P), c=[col(P)], edgecolors="black",
                     linewidths=0.8, zorder=5)
    arts[n] = (ln, dot)
handles = [Line2D([], [], marker="*", color="black", ls="", ms=11, label="uncapped D_θ")] + \
          [Line2D([], [], marker=kmark[k], color="grey", mec="black", ls="", ms=8, label=f"κ = {k:g}") for k in a.kappa] + \
          [Line2D([], [], marker="o", color=ocol[r], ls="", ms=8, label=f"r₀ = {r:.2f}") for r in sel]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.5, frameon=False)

ims = {}
glyph = {"o": "●", "^": "▲", "s": "■", "D": "◆", "P": "✚"}
for i, kp in enumerate(a.kappa):
    axl = fig.add_subplot(gs[i, 5])
    axl.axis("off")
    axl.text(0.5, 0.5, f"κ = {kp:g}\n{glyph[kmark[kp]]}", ha="center", va="center", fontsize=10)
axu = fig.add_subplot(gs[0, 4])
ims["uncapped"] = axu.imshow(paths["uncapped"]["img"][0], cmap="gray", vmin=-1, vmax=1)
axu.set_title("uncapped D_θ", fontsize=8)
axu.set_xticks([]), axu.set_yticks([])
for i, kp in enumerate(a.kappa):
    for k, r0 in enumerate(sel):
        n = f"k{kp:g}_r{r0:.2f}"
        axi = fig.add_subplot(gs[i, 6 + k])
        ims[n] = axi.imshow(paths[n]["img"][0], cmap="gray", vmin=-1, vmax=1)
        axi.set_xticks([]), axi.set_yticks([])
        for s in axi.spines.values():
            s.set_edgecolor(ocol[r0]), s.set_linewidth(3)
        if i == 0:
            axi.set_title(f"r₀ = {r0:.2f}", fontsize=8, color="black")
ltxt = {n: im.axes.text(0.03, 0.03, "", transform=im.axes.transAxes, color="cyan", fontsize=7) for n, im in ims.items()}
txt = fig.text(0.5, 0.97, "", ha="center", va="top", fontsize=10)
fig.text(0.5, 0.925, f"seed {a.seed}: pure-noise start, same path as cap_grid_seed{a.seed}.png. Left: D(x_t) on a shared "
         f"UMAP of training images (offline); markers hollow until the cap switches on (σ ≤ r₀). Right: D(x_t).",
         ha="center", va="top", fontsize=8)
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.12)


def draw(f):
    ls = lsf[f]
    s = math.exp(ls)
    final = ls < math.log(SIGMA_MIN)
    on = [f"{r:.2f}" for r in sel if s <= r]
    txt.set_text("final samples (σ = 0)" if final else
                 f"σ = {s:7.3f}    cap on for r₀ ∈ {{{', '.join(on)}}}" if on else f"σ = {s:7.3f}    cap off everywhere")
    for n, P in paths.items():
        ln, dot = arts[n]
        m = P["ls"] >= ls
        pos = at(P, "xy", ls)
        trail = np.vstack([P["xy"][m], pos[None]])
        ln.set_data(trail[:, 0], trail[:, 1])
        dot.set_offsets(pos[None])
        if P["kappa"] is not None:
            dot.set_facecolors([col(P) if s <= P["r0"] else (1, 1, 1, 0)])
            dot.set_edgecolors([col(P) if s > P["r0"] else "black"])
        ims[n].set_data(at(P, "img", ls))
        ltxt[n].set_text(P["label"] if final else "")
    return []


anim = FuncAnimation(fig, draw, frames=len(lsf), blit=False)
path = os.path.join(out, f"seed{a.seed}_umap.gif")
anim.save(path, writer=PillowWriter(fps=a.fps), dpi=a.dpi)
draw(len(lsf) - 1)
fig.savefig(os.path.join(out, f"seed{a.seed}_final.png"), dpi=120)
plt.close(fig)
print(f"[seed_gif] wrote {path} ({os.path.getsize(path) / 2**20:.1f} MB) and seed{a.seed}_final.png", flush=True)
