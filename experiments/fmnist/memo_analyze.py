"""Aggregate memo_switch.py shards: does the smoothing timeline change *which* training image gets memorised?

    python experiments/fmnist/memo_analyze.py --run experiments/sd_out/fmnist/s2c2 --groups "Sneaker,Sandal|Shirt,Coat"

Reads <run>/memo/shard_*.pt (local files, else streamed from the Modal Volume) and writes to <run>/memo/:
  memo_summary.csv   per (smoother, onset): fractions memorised-same-image / new image (same class, other class same
                     group, other group) / interpolated (class kept or lost vs the exact endpoint's classifier label),
                     distinct memorised images, median neighbour rank of new images
  memo_breakdown.png stacked outcome fractions vs onset, one panel per smoother, with the exact-ESF windows
  memo_timeline.png  example seeds: their endpoint at every onset for one kappa, tagged by outcome
"""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import store
from esf import load_reference

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--memo", default=None, help="shard dir (default <run>/memo)")
p.add_argument("--onset_dir", default=None, help="for the windows (default <run>/onset_groups)")
p.add_argument("--groups", default=None, help="'A,B|C,D' superclasses")
p.add_argument("--mem_tol", type=float, default=0.025)
p.add_argument("--fig_kappa", default="spl_k0.25", help="cell shown in memo_timeline.png")
p.add_argument("--fig_seeds", type=int, default=8)
a = p.parse_args()

memo = a.memo or os.path.join(a.run, "memo")
onset_dir = a.onset_dir or os.path.join(a.run, "onset_groups")
if os.path.isdir(memo) and any(f.startswith("shard_") and f.endswith(".pt") for f in os.listdir(memo)):
    files = sorted(f for f in os.listdir(memo) if f.startswith("shard_") and f.endswith(".pt"))
else:
    files = sorted(os.path.basename(e["filename"]) for e in store.ls(store.remote_path(memo))
                   if os.path.basename(e["filename"]).startswith("shard_"))
shards = [store.load_torch(memo, f) for f in files]
S0 = shards[0]
cells, onsets, classes = S0["cells"], S0["onsets"], S0["classes"]
cat = lambda key: torch.cat([s[key] for s in shards], dim=2)
nn1, rho, pred, rank = cat("nn1").long(), cat("rho").float(), cat("pred").long(), cat("rank").long()
img = torch.cat([s["img"] for s in shards], dim=2)  # [cell, onset, n_keep * shards, 28, 28]
ex = {key: torch.cat([s["exact"][key] for s in shards]) for key in ["nn1", "rho", "pred", "img"]}
e_nn, e_pred = ex["nn1"].long(), ex["pred"].long()
n = nn1.shape[2]
print(f"[memo] {len(files)} shards, {n} seeds, cells {cells}, {len(onsets)} onsets")

_, labels = load_reference(S0["class_idx"], S0.get("n_ref"))
k = len(classes)
gid = torch.arange(k)
if a.groups:
    lut = {c.lower(): j for j, c in enumerate(classes)}
    for gi, grp in enumerate(a.groups.split("|")):
        for c in grp.split(","):
            gid[lut[c.strip().lower()]] = gi
cls = labels[nn1]                       # class of each endpoint's nearest training image
e_cls = labels[e_nn]
mem = rho < a.mem_tol
same = mem & (nn1 == e_nn)
new = mem & (nn1 != e_nn)
new_c = new & (cls == e_cls)
new_g = new & (cls != e_cls) & (gid[cls] == gid[e_cls])
new_o = new & (gid[cls] != gid[e_cls])
itp_keep = ~mem & (pred == e_pred)
itp_lost = ~mem & (pred != e_pred)
OUT = [("same image", same, "#4c72b0"), ("new image, same class", new_c, "#55a868"),
       ("new image, other class (same group)", new_g, "#dd8452"), ("new image, other group", new_o, "#c44e52"),
       ("interpolated, class kept", itp_keep, "#b0b0b0"), ("interpolated, class lost", itp_lost, "#6e6e6e")]

e_mem = (ex["rho"].float() < a.mem_tol)
print(f"[memo] exact endpoint: memorised {e_mem.float().mean():.3f}, distinct images {len(set(e_nn[e_mem].tolist()))} / {n}")
rows = []
for c, name in enumerate(cells):
    for o, r0 in enumerate(onsets):
        m = mem[c, o]
        r = {"smoother": name, "r0": r0, "t0": r0 * r0, "n": n}
        r.update({lab.split(" (")[0].replace(", ", "_").replace(" ", "_"): v[c, o].float().mean().item() for lab, v, _ in OUT})
        r["memorised"] = m.float().mean().item()
        r["new_given_mem"] = (new[c, o].sum() / m.sum().clamp_min(1)).item()
        r["distinct_mem"] = len(set(nn1[c, o][m].tolist()))
        r["rank_med_new"] = rank[c, o][new[c, o]].float().median().item() if new[c, o].any() else float("nan")
        rows.append(r)
with open(os.path.join(memo, "memo_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for name in cells:
    print(f"[memo] {name}:  r0 / memorised / new|mem / same / new-class / new-group / interp  (distinct, rank)")
    for r in [r for r in rows if r["smoother"] == name]:
        print(f"         {r['r0']:6.2f}  {r['memorised']:.2f}  {r['new_given_mem']:.2f}  {r['same_image']:.2f}  "
              f"{r['new_image_other_class']:.2f}  {r['new_image_other_group']:.2f}  "
              f"{r['interpolated_class_kept'] + r['interpolated_class_lost']:.2f}   ({r['distinct_mem']}, {r['rank_med_new']:.0f})")
# per-seed: how many different memorised images does one seed reach across the onset timeline of one smoother?
per_seed = {}
for c, name in enumerate(cells):
    ids = [set(nn1[c, :, s][mem[c, :, s]].tolist()) | {int(e_nn[s])} for s in range(n)]
    per_seed[name] = np.bincount([len(x) for x in ids]).tolist()
    print(f"[memo] {name}: distinct memorised images per seed across onsets (incl. exact) -> counts {per_seed[name]}")

win = {}
try:
    win = store.load_json(onset_dir, "summary.json")["windows"]
except Exception:
    pass
json.dump({"n_seeds": n, "cells": cells, "onsets": onsets, "mem_tol": a.mem_tol, "windows": win,
           "exact_distinct": len(set(e_nn[e_mem].tolist())), "per_seed_distinct_hist": per_seed},
          open(os.path.join(memo, "memo_summary.json"), "w"), indent=2)

# ---------------------------------------------------------------- breakdown figure
on = [o for o in onsets if o < 79]
fig, axes = plt.subplots(1, len(cells), figsize=(3.6 * len(cells), 3.8), sharey=True)
for ax, (c, name) in zip(np.atleast_1d(axes), enumerate(cells)):
    xs = list(range(len(onsets)))
    bottom = np.zeros(len(onsets))
    for lab, v, col in OUT:
        y = v[c].float().mean(1).numpy()
        ax.bar(xs, y, bottom=bottom, color=col, width=0.9, label=lab)
        bottom += y
    ax.set_xticks(xs, [f"{o:.1f}" if o < 79 else "thru" for o in onsets], rotation=90, fontsize=7)
    for key, ls in [("r_half_fine", ":"), ("r_half_coarse", "--"), ("r_half_group", "-.")]:
        if win.get(key):
            j = np.interp(np.log(win[key]), np.log(on), range(len(on)))
            ax.axvline(j, color="k", ls=ls, lw=1)
    ax.set_title(name.replace("spl_k", "S-PL κ=").replace("net", "UNet"), fontsize=10)
    ax.set_xlabel("onset r₀ = √t₀")
ax0 = np.atleast_1d(axes)[0]
ax0.set_ylabel("fraction of seeds")
handles, labs = ax0.get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=len(OUT), fontsize=8, frameon=False)
fig.suptitle(f"{n} random initialisations: endpoint vs the exact-ESF endpoint of the same seed "
             f"(memorised: ρ < {a.mem_tol}; lines: r½ fine / class / group)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(memo, "memo_breakdown.png"), dpi=130)
plt.close(fig)

# ---------------------------------------------------------------- timeline figure for example seeds
c = cells.index(a.fig_kappa)
kept = img.shape[2]
n_keep = S0["img"].shape[2]
kept_seed = torch.cat([torch.arange(i * len(s["seeds"]), i * len(s["seeds"]) + n_keep) for i, s in enumerate(shards)])
n_new = new[c][:, kept_seed].sum(0) + (~mem[c][:, kept_seed]).sum(0) * 0.01  # most memorised-image switches
order = torch.argsort(-n_new)[:a.fig_seeds]
TAG = [(same, "same", "#4c72b0"), (new_c, "new img", "#55a868"), (new_g, "new class", "#dd8452"),
       (new_o, "new group", "#c44e52"), (~mem, "interp", "#888888")]
fig, axes = plt.subplots(len(order), len(onsets) + 1, figsize=(0.95 * (len(onsets) + 1), 1.08 * len(order) + 0.8))
for i, j in enumerate(order.tolist()):
    s = int(kept_seed[j])
    ax = axes[i, 0]
    ax.imshow(ex["img"][j], cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_ylabel(f"seed {int(torch.cat([sh['seeds'] for sh in shards])[s])}", fontsize=7)
    ax.text(0.5, 1.5, classes[int(e_cls[s])][:7], color="#17becf", fontsize=6, va="top")
    if i == 0:
        ax.set_title("exact\nendpoint", fontsize=7)
    for o in range(len(onsets)):
        ax = axes[i, o + 1]
        ax.imshow(img[c, o, j], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        for v, t, col in TAG:
            if v[c, o, s]:
                ax.text(0.5, 1.5, t, color=col, fontsize=6, va="top", fontweight="bold")
                if t != "interp":
                    ax.text(0.5, 27, classes[int(cls[c, o, s])][:7], color="#17becf", fontsize=5.5, va="bottom")
                break
        if i == 0:
            ax.set_title(f"{onsets[o]:.1f}" if onsets[o] < 79 else "thru", fontsize=7)
fig.suptitle(f"{a.fig_kappa.replace('spl_k', 'S-PL κ=')}: endpoint at each onset r₀ (columns)\nfor the seeds that switch "
             f"memorised image most often;\ntag = outcome vs the exact endpoint of the same seed (cyan: class of the memorised image)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(memo, "memo_timeline.png"), dpi=130)
plt.close(fig)
print(f"[memo] wrote memo_summary.csv/json, memo_breakdown.png, memo_timeline.png in {memo}")
