"""Between-group mixing index of gain-capped samples, per (kappa, onset). Offline evaluation only.

    .venv/bin/python experiments/fmnist/cap_mixing.py --run experiments/sd_out/fmnist/s2c2

Measure (per endpoint x; groups A = shoes {Sneaker, Sandal}, B = tops {Shirt, Coat})
  p(x)   = P(A | x), the run's classifier (trained on the training set, applied offline) summed over the group's classes
  m(x)   = 4 p (1 - p)                 in [0, 1]; 0 for a clean member of either group, 1 for a 50/50 blend
  n(x)   = 1[ d(x, NN1) / d(x, NN2) >= 1/3 ]   0 if x copies a training image (NN1, NN2 = two nearest training images)
  c(x)   = m(x) n(x)                   0 if x memorises, 0 if x is clean shoe or clean top, maximal for a novel 50/50 mix
  C      = E_seeds[c(x)]               the mixing index of a sampler configuration (pure-noise seeds)
Why m: for two modes mu_A, mu_B = m -/+ Delta v of width s, the Bayes posterior is logistic in u = v^T (x - m),
  p = sigmoid(-2 Delta u / s^2), so 4 p (1 - p) = sech^2(Delta u / s^2): a bump at the gap midpoint (u = 0) that is ~0 at
  either mode. Uncapped D_theta drives u to +-Delta as sigma -> 0 (gain > 1 commits), so C ~ 0; the gain cap keeps a
  finite gain in the gap, so particles there keep |u| < Delta and C > 0. The classifier is the learned stand-in for the
  Bayes posterior. The same construction on the classes inside a group (Sneaker vs Sandal, Shirt vs Coat) gives the
  within-group index, reported alongside.

Shards that carry per-seed class probabilities and d2 (cap_sweep.py from this version on) give every seed; older shards
fall back to the stored endpoint images (first n_keep seeds per shard: 4 x 64 = 256 per cell). Either way the same seeds
are in every cell, so cells are paired with uncapped D_theta. 95% intervals: bootstrap over seeds.
Writes <shards>/mixing/: mixing.csv, mixing_index.png, mixing_coarse_fine.png (between- and within-group indices on
one C axis, with the same index on held-out test images as a reference), test_reference.json, per_sample.pt
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import classifier as C  # noqa: E402
import data  # noqa: E402
from esf import load_reference  # noqa: E402

from FuzeViz.viz import nearest  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--groups", default="Sneaker,Sandal|Shirt,Coat")
p.add_argument("--memo_ratio", type=float, default=1 / 3)
p.add_argument("--boot", type=int, default=2000)
p.add_argument("--shards", default=None, help="dir with shard_*.pt (default <run>/gaincap)")
p.add_argument("--out", default=None)
a = p.parse_args()

gdir = a.shards or os.path.join(a.run, "gaincap")
out = a.out or os.path.join(gdir, "mixing")
os.makedirs(out, exist_ok=True)
shards = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(gdir, "shard_*.pt")))]
R = shards[0]
classes, cells, kappas, onsets = R["classes"], R["cells"], R["kappa"], R["onsets"]
full = all("prob" in s and "d2" in s for s in shards)
grp = [[classes.index(c.strip()) for c in g.split(",")] for g in a.groups.split("|")]
clf, acc = C.load_classifier(a.run)
if full:  # every seed: probabilities and NN distances computed in the sweep (offline part)
    prob = torch.cat([s["prob"] for s in shards], 2).float()  # [cells, onsets, N, k]
    ratio = torch.cat([s["d1"].float() / s["d2"].float().clamp_min(1e-8) for s in shards], 2)
    nC, nO, N = prob.shape[:3]
else:  # stored images only
    img = torch.cat([s["img"] for s in shards], 2)  # [cells, onsets, N, 28, 28] uint8
    nC, nO, N = img.shape[:3]
    x = img.float() / 127.5 - 1  # back to [-1, 1]
    x32 = torch.nn.functional.pad(x, (2, 2, 2, 2), value=-1.0).reshape(-1, 1, 32, 32)  # the 2-pixel background border
    with torch.no_grad():
        prob = torch.cat([clf(x32[i:i + 4096]).softmax(1) for i in range(0, len(x32), 4096)]).reshape(nC, nO, N, -1)
print(f"[mix] {len(shards)} shards, {N} seeds per cell ({'all seeds' if full else 'stored images only'}), "
      f"cells {cells}, {nO} onsets", flush=True)
pA = prob[..., grp[0]].sum(-1)
m_between = 4 * pA * (1 - pA)
m_within = torch.zeros_like(pA)  # within the group the sample is in: 4 q (1 - q), q = share of the first class
m_pair = {}  # the same per group (e.g. Sneaker/Sandal, Shirt/Coat), weighted by the sample's share in that group
for g in grp:
    s = prob[..., g].sum(-1).clamp_min(1e-12)
    q = prob[..., g[0]] / s
    m_pair["/".join(classes[i] for i in g)] = (s / prob[..., sum(grp, [])].sum(-1)) * 4 * q * (1 - q)
    m_within += m_pair[list(m_pair)[-1]]

if not full:
    X, _ = load_reference(R["class_idx"])
    Xc = X[:, 0, 2:-2, 2:-2].float().flatten(1)
    d, _ = nearest(x.reshape(-1, 784), Xc, 2)
    ratio = (d[:, 0] / d[:, 1].clamp_min(1e-8)).reshape(nC, nO, N)
novel = (ratio >= a.memo_ratio).float()
c_between, c_within = m_between * novel, m_within * novel
c_pair = {k: v * novel for k, v in m_pair.items()}
torch.save({"pA": pA, "m_between": m_between, "m_within": m_within, "ratio": ratio, "cells": cells, "onsets": onsets},
           os.path.join(out, "per_sample.pt"))

rng = np.random.default_rng(0)
B = rng.integers(0, N, (a.boot, N))


def ci(v):  # v [N] -> mean, lo, hi
    v = v.numpy()
    bs = v[B].mean(1)
    return v.mean(), *np.percentile(bs, [2.5, 97.5])


rows = []
for ci_, cell in enumerate(cells):
    for o, r0 in enumerate(onsets):
        cb, cw = ci(c_between[ci_, o]), ci(c_within[ci_, o])
        db = ci(c_between[ci_, o] - c_between[0, o])  # paired with uncapped D_theta at the same onset (same seeds)
        rows.append({"cell": cell, "kappa": "" if cell == "ref" else kappas[ci_ - 1], "r0": round(r0, 3), "n": N,
                     "C_between": cb[0], "C_between_lo": cb[1], "C_between_hi": cb[2],
                     "dC_between": db[0], "dC_between_lo": db[1], "dC_between_hi": db[2],
                     "C_within": cw[0], "C_within_lo": cw[1], "C_within_hi": cw[2],
                     "frac_between_0.2_0.8": float(((pA[ci_, o] > 0.2) & (pA[ci_, o] < 0.8)).float().mean()),
                     "memorised": float(1 - novel[ci_, o].mean())})
        for name, cv in c_pair.items():  # within-group index per group, same seeds
            name = name.replace("/", "-")
            rows[-1].update(zip([f"C_{name}", f"C_{name}_lo", f"C_{name}_hi"], ci(cv[ci_, o])))
with open(os.path.join(out, "mixing.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"[mix] classifier test acc {acc:.3f}; memorised endpoints anywhere: {int((1 - novel).sum())}", flush=True)
print(f"{'cell':10s} " + " ".join(f"{o:6.2f}" for o in onsets) + "   (C_between x 100)")
for ci_, cell in enumerate(cells):
    print(f"{cell:10s} " + " ".join(f"{100 * c_between[ci_, o].mean():6.2f}" for o in range(nO)))

# ------------------------------------------------------------------ figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ramp = {0.25: "#0e3d7e", 0.5: "#1b64be", 1.0: "#338ced", 2.0: "#84b9f3"}  # stronger cap (small kappa) = darker
xs = np.array(onsets)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
panels = [("C_between", "Mixing index C: shoes vs tops (Shirt, Coat)", "C × 100 (95% bootstrap over seeds)"),
          ("dC_between", "Change from uncapped D_θ on the same seeds", "ΔC × 100 (95% paired bootstrap)")]
for ax, (key, title, ylab) in zip(axes, panels):
    if key == "C_between":
        rr0 = [r for r in rows if r["cell"] == "ref"]
        ref = 100 * np.array([r[key] for r in rr0])
        ax.fill_between(xs, 100 * np.array([r[key + "_lo"] for r in rr0]), 100 * np.array([r[key + "_hi"] for r in rr0]),
                        color=INK2, alpha=0.18, lw=0, zorder=1)
        ax.plot(xs, ref, color=INK2, lw=2, ls="--", zorder=2)
        ax.annotate("uncapped D_θ", (xs[-1], ref[-1]), xytext=(6, -9), textcoords="offset points", fontsize=8.5,
                    color=INK2, va="center")
    else:
        ax.axhline(0, color=INK2, lw=1.2, ls="--", zorder=2)
        ax.annotate("uncapped D_θ", (xs[0], 0), xytext=(2, -9), textcoords="offset points", fontsize=8.5, color=INK2)
    ends = []
    for kp in kappas:
        rr = [r for r in rows if r["cell"] == f"cap_k{kp:g}"]
        y = 100 * np.array([r[key] for r in rr])
        col = ramp.get(kp, "#338ced")
        lo, hi = 100 * np.array([r[key + "_lo"] for r in rr]), 100 * np.array([r[key + "_hi"] for r in rr])
        ax.fill_between(xs, lo, hi, color=col, alpha=0.2, lw=0, zorder=1)
        ax.plot(xs, y, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3, label=f"κ = {kp:g}")
        ends.append([y[-1], kp])
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels at least ~0.22 units apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.22)
    for yv, kp in ends:
        ax.annotate(f"κ={kp:g}", (xs[-1], yv), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=INK)
    ax.set_xscale("log")
    ax.set_xticks(xs[::2].tolist() + [80])
    ax.set_xticklabels([f"{v:.2g}" for v in xs[::2]] + ["80\n(throughout)"], fontsize=8.5, color=INK2)
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.85, 80 * 2.3)
    ax.set_xlabel("onset r₀ = √t₀ (cap on for σ ≤ r₀)", fontsize=9.5, color=INK)
    ax.set_ylabel(ylab, fontsize=9.5, color=INK)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8.5)
axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("Between-group mixing index C = E[4p(1−p) · 1(not memorised)] by onset and κ  (p = P(shoe | x))",
             fontsize=11.5, color=INK, x=0.01, ha="left")
fig.text(0.01, 0.015, f"{N} pure-noise seeds per point, the same seeds in every cell. p from the run's classifier "
         f"(test accuracy {acc:.2f}), applied offline.\nMemorised = d(x, NN1) / d(x, NN2) < 1/3: "
         f"{int((1 - novel).sum())} of {novel.numel()} endpoints. Shaded: 95% bootstrap intervals over seeds (right: paired "
         f"with uncapped on the same seeds).\nWithin-group index (Sneaker/Sandal, Shirt/Coat) "
         f"on the same C scale: mixing_coarse_fine.png.", fontsize=8, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.1, 1, 0.94))
path = os.path.join(out, "mixing_index.png")
fig.savefig(path, dpi=150)
print(f"[mix] wrote {path} and mixing.csv", flush=True)

# ------------------------------------------------------------------ figure 2: coarse vs fine mixing on one C axis
# Every index is a mean of 4q(1-q) in [0, 1], so all share one scale. Reference: the same index on held-out test images
# (real data, offline), i.e. how mixed the classifier already calls real members of each pair.
xte, _ = data.load_subset(R["class_idx"], "test")
with torch.no_grad():
    pte = torch.cat([clf(xte[i:i + 1000].float()).softmax(1) for i in range(0, len(xte), 1000)])
ref_test = {"between": float((4 * pte[:, grp[0]].sum(1) * (1 - pte[:, grp[0]].sum(1))).mean())}
for g in grp:
    s_ = pte[:, g].sum(1).clamp_min(1e-12)
    q_ = pte[:, g[0]] / s_
    ref_test["-".join(classes[i] for i in g)] = float((s_ / pte[:, sum(grp, [])].sum(1) * 4 * q_ * (1 - q_)).mean())
with open(os.path.join(out, "test_reference.json"), "w") as f:
    json.dump({"n_test": len(xte), "C": ref_test}, f, indent=1)
print("[mix] same index on held-out test images (C x 100): "
      + ", ".join(f"{k} {100 * v:.2f}" for k, v in ref_test.items()), flush=True)
fams = [("between", "shoes vs tops", ramp, "o")]
fam_ramps = [{0.25: "#7a5300", 0.5: "#b07c00", 1.0: "#dba600", 2.0: "#f0cf5a"},   # yellow, stronger cap = darker
             {0.25: "#0b5a2c", 0.5: "#18853f", 1.0: "#3aae5e", 2.0: "#8dd3a0"}]   # green
fams += [(n.replace("/", "-"), n.replace("/", " vs "), fam_ramps[i % 2], "s^"[i % 2]) for i, n in enumerate(c_pair)]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
handles = []
for key, lab, rmp, mk in fams:
    col_key = "C_between" if key == "between" else f"C_{key}"
    rr0 = [r for r in rows if r["cell"] == "ref"]
    mid = rmp.get(1.0, INK2)
    if key != "between":  # reference for the within-group pairs: the index on real (held-out) images
        ax.axhline(100 * ref_test[key], color=mid, lw=1.1, ls=":", zorder=2)
    for kp in kappas:
        rr = [r for r in rows if r["cell"] == f"cap_k{kp:g}"]
        y = 100 * np.array([r[col_key] for r in rr])
        lo, hi = (100 * np.array([r[col_key + s_] for r in rr]) for s_ in ("_lo", "_hi"))
        col = rmp.get(kp, INK2)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.16, lw=0, zorder=1)
        h, = ax.plot(xs, y, color=col, lw=1.8, marker=mk, ms=4.5, mec="white", mew=0.8, zorder=3,
                     label=f"{lab}, κ = {kp:g}")
        handles.append(h)
from matplotlib.lines import Line2D  # noqa: E402
refs = [Line2D([], [], color=INK2, lw=1.1, ls=":", label="same pair on held-out test images")]
ax.set_xscale("log")
ax.set_xticks(xs[::2].tolist() + [80])
ax.set_xticklabels([f"{v:.2g}" for v in xs[::2]] + ["80\n(throughout)"], fontsize=8.5, color=INK2)
ax.minorticks_off()
ax.set_xlim(xs[0] * 0.85, 80 * 1.3)
ax.set_yscale("log")
ax.set_ylim(1.5, 70)  # headroom above for the legend
ax.set_yticks([2, 3, 5, 10, 20])
ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("onset r₀ = √t₀ (cap on for σ ≤ r₀)", fontsize=9.5, color=INK)
ax.set_ylabel("mixing index C × 100 (log scale; 95% bootstrap over seeds)", fontsize=9.5, color=INK)
ax.grid(axis="y", color=GRID, lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#bdbdbd")
ax.tick_params(colors=INK2, labelsize=8.5)
leg = ax.legend(handles=handles, ncol=len(fams), frameon=False, fontsize=7.6, loc="upper left", columnspacing=1.4)
ax.add_artist(leg)
ax.legend(handles=refs, frameon=False, fontsize=7.6, loc="upper right")
ax.set_title("Coarse vs fine mixing on one scale: C = E[4q(1−q)], every index in [0, 1]", fontsize=11, color=INK,
             loc="left")
fig.text(0.01, 0.012, "Within a group, q = classifier share of the first class, weighted by the sample's share in that "
         "group; between groups, q = P(shoe). Memorised endpoints score 0.\nDotted: the same within-group index on "
         f"{len(xte)} held-out test images, i.e. how mixed the classifier already calls real images:\n"
         "(" + ", ".join(f"{lab} {100 * ref_test[key]:.1f}" for key, lab, _, _ in fams if key != "between") + ").",
         fontsize=8, color=INK2, va="bottom")
fig.tight_layout(rect=(0, 0.09, 1, 1))
path = os.path.join(out, "mixing_coarse_fine.png")
fig.savefig(path, dpi=150)
print(f"[mix] wrote {path}", flush=True)
