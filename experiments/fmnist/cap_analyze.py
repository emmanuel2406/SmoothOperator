"""Aggregate cap_sweep.py shards: what does the gain cap change, as a function of kappa and the onset r0 = sqrt(t0)?

    python experiments/fmnist/cap_analyze.py --run experiments/sd_out/fmnist/s2c2

Reads <run>/gaincap/shard_*.pt (local files, else streamed from the Modal Volume) and writes to <run>/gaincap/:
  cap_summary.csv     per (cell, r0): cap active / mean shrink (1 - rho_t) over capped calls, distance moved from the
                      uncapped D_theta endpoint of the same seed and onset, class changed vs that endpoint (classifier),
                      memorised fraction and median rho = d(x, NN1) / |NN1 - NN2| (offline, training set)
  cap_gain.png        (a) top Jacobian gain g(sigma) of D_theta along unchanged trajectories (> 1: something to cap),
                      (b) cap activity, (c) distance moved, (d) class changes, vs onset, one line per kappa
  cap_grid_seed<j>.png  rows = uncapped D_theta + one per kappa, columns = onsets, for the seeds the cap moves most;
                      cyan: class; yellow: cap strength (mean 1 - rho_t over the capped steps; 0 = cap never acted),
                      both explained in a key under the grid
  cap_seeds_<cell>.png  per kappa: rows = seeds, columns = uncapped D_theta, then each onset
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import store

TAG = dict(boxstyle="square,pad=0.1", facecolor="black", alpha=0.65, lw=0)

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--dir", default=None, help="shard dir (default <run>/gaincap)")
p.add_argument("--mem_tol", type=float, default=0.025)
p.add_argument("--fig_seeds", type=int, default=4, help="kappa x onset grids for the seeds the cap moves most")
p.add_argument("--fig_seeds_overview", type=int, default=8, help="rows of the per-kappa seeds x onset figures")
a = p.parse_args()

d = a.dir or os.path.join(a.run, "gaincap")
os.makedirs(d, exist_ok=True)  # outputs go here even when the shards exist only on the Volume
if any(f.startswith("shard_") for f in os.listdir(d)):
    files = sorted(f for f in os.listdir(d) if f.startswith("shard_") and f.endswith(".pt"))
else:
    files = sorted(os.path.basename(e["filename"]) for e in store.ls(store.remote_path(d))
                   if os.path.basename(e["filename"]).startswith("shard_"))
shards = [store.load_torch(d, f) for f in files]
S0 = shards[0]
cells, onsets, classes, kappas = S0["cells"], S0["onsets"], S0["classes"], S0["kappa"]
cat = lambda key: torch.cat([s[key] for s in shards], dim=2)
pred, rho, move = cat("pred").long(), cat("rho").float(), cat("move").float()
img = cat("img")
cap = {c: {k: torch.cat([s["cap"][c][k] for s in shards], dim=1).float() for k in S0["cap"][c]} for c in S0["cap"]}
n = pred.shape[2]
print(f"[cap] {len(files)} shards, {n} seeds, cells {cells}, {len(onsets)} onsets")

rows = []
for i, c in enumerate(cells):
    for o, r0 in enumerate(onsets):
        r = {"cell": c, "r0": r0, "t0": r0 * r0, "n": n,
             "class_changed": (pred[i, o] != pred[0, o]).float().mean().item(),
             "move_mean": move[i, o].mean().item(), "move_median": move[i, o].median().item(),
             "memorised": (rho[i, o] < a.mem_tol).float().mean().item(), "rho_median": rho[i, o].median().item()}
        if c in cap:
            r.update({"cap_active": cap[c]["active"][o].mean().item(), "cap_shrink": cap[c]["shrink"][o].mean().item(),
                      "gap_seen": (~cap[c]["delta"][o].isnan()).float().mean().item(),
                      "delta_median": cap[c]["delta"][o].nanmedian().item(), "g_onset_median": cap[c]["g0"][o].median().item()})
        rows.append(r)
fields = list(dict.fromkeys(k for r in rows for k in r))
with open(os.path.join(d, "cap_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
for c in cells[1:]:
    print(f"[cap] {c}:  r0 / active / shrink / move / class changed / memorised")
    for r in [r for r in rows if r["cell"] == c]:
        print(f"        {r['r0']:6.2f}  {r['cap_active']:.2f}  {r['cap_shrink']:.3f}  {r['move_mean']:.3f}  "
              f"{r['class_changed']:.3f}  {r['memorised']:.3f}")

# ------------------------------------------------------------------ gain / activity figure
x_on = list(range(len(onsets)))
lab_on = [f"{o:.1f}" if o < 79 else "thru" for o in onsets]
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
pg = torch.cat([s["probe"]["g"] for s in shards], dim=1).float()  # [calls, seeds]
sg = S0["probe"]["sigma"].numpy()
q = np.quantile(pg.numpy(), [0.1, 0.5, 0.9], axis=1)
ax[0].fill_between(sg, q[0], q[2], alpha=0.3, color="#4c72b0", label="10-90%")
ax[0].plot(sg, q[1], color="#4c72b0", label="median")
ax[0].axhline(1, color="k", lw=0.8, ls="--")
ax[0].set_xscale("log")
ax[0].set_xlabel("σ")
ax[0].set_ylabel("top gain ĝ of D_θ")
ax[0].set_title("(a) gain along uncapped D_θ trajectories", fontsize=9)
ax[0].legend(fontsize=7)
for k, c in zip(kappas, cells[1:]):
    ax[1].plot(x_on, [cap[c]["active"][o].mean() for o in x_on], marker="o", label=f"κ={k:g}")
    ax[2].plot(x_on, [move[cells.index(c), o].mean() for o in x_on], marker="o", label=f"κ={k:g}")
    ax[3].plot(x_on, [(pred[cells.index(c), o] != pred[0, o]).float().mean() for o in x_on], marker="o", label=f"κ={k:g}")
for j, (t, yl) in enumerate([("(b) capped calls with the cap active", "fraction"),
                             ("(c) distance to the uncapped endpoint", "‖x̃₀ − x₀‖"),
                             ("(d) class changed vs uncapped endpoint", "fraction")], start=1):
    ax[j].set_xticks(x_on, lab_on, rotation=90, fontsize=7)
    ax[j].set_xlabel("onset r₀ = √t₀")
    ax[j].set_ylabel(yl)
    ax[j].set_title(t, fontsize=9)
    ax[j].legend(fontsize=7)
fig.suptitle(f"Gain-capped D_θ ({n} seeds from pure noise; sampling is data-free)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(d, "cap_gain.png"), dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ kappa x onset grids
n_keep = S0["img"].shape[2]
kept = torch.cat([torch.arange(i * len(s["seeds"]), i * len(s["seeds"]) + n_keep) for i, s in enumerate(shards)])
all_seeds = torch.cat([s["seeds"] for s in shards])
order = torch.argsort(-move[1:, :, kept].sum((0, 1)))[:a.fig_seeds]
for j in order.tolist():
    s = int(kept[j])
    fig, axes = plt.subplots(len(cells), len(onsets), figsize=(0.95 * len(onsets) + 1.2, 1.05 * len(cells) + 0.9))
    for i, c in enumerate(cells):
        for o in range(len(onsets)):
            axx = axes[i, o]
            axx.imshow(img[i, o, j], cmap="gray", vmin=0, vmax=255)
            axx.set_xticks([]), axx.set_yticks([])
            axx.text(0.5, 27, classes[int(pred[i, o, s])][:7], color="#17becf", fontsize=5.5, va="bottom", bbox=TAG)
            if c in cap:
                axx.text(27, 27, f"{cap[c]['shrink'][o, s]:.2f}", color="#f0c000", fontsize=5.5, va="bottom", ha="right", bbox=TAG)
            if i == 0:
                axx.set_title(lab_on[o], fontsize=7)
            if o == 0:
                axx.set_ylabel("D_θ" if c == "ref" else c.replace("cap_k", "κ="), fontsize=8)
            if o == len(onsets) - 1:
                axx.yaxis.set_label_position("right")
                axx.set_ylabel("D_θ" if c == "ref" else c.replace("cap_k", "κ="), fontsize=8)
    fig.suptitle(f"seed {int(all_seeds[s])}: endpoint per onset r₀ = √t₀ (columns) and κ (rows; top = uncapped D_θ)",
                 fontsize=8)
    key = dict(boxstyle="square,pad=0.3", facecolor="black", alpha=0.85, lw=0)
    fig.text(0.01, 0.045, "Coat  bottom-left, cyan: classifier label of the final image", color="#17becf",
             fontsize=7, va="bottom", bbox=key)
    fig.text(0.01, 0.008, "0.91  bottom-right, yellow: cap strength = mean of (1 − ρₜ) over the steps where the cap was on. "
             "0 = the cap never changed D_θ; 1 = it removed all of D_θ's excess gain along the top direction "
             "(gain ĝ pushed down to 1)", color="#f0c000", fontsize=7, va="bottom", bbox=key)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(os.path.join(d, f"cap_grid_seed{int(all_seeds[s])}.png"), dpi=130)
    plt.close(fig)

# ------------------------------------------------------------------ per kappa: seeds (rows) x onsets (columns)
rows_s = list(range(min(a.fig_seeds_overview, len(kept))))
for c in cells[1:]:
    i = cells.index(c)
    fig, axes = plt.subplots(len(rows_s), len(onsets) + 1, figsize=(0.95 * (len(onsets) + 1) + 1.0, 1.0 * len(rows_s) + 0.9),
                             squeeze=False)
    for r, j in enumerate(rows_s):
        s = int(kept[j])
        for o in range(-1, len(onsets)):
            axx = axes[r, o + 1]
            ii, oo = (0, 0) if o < 0 else (i, o)  # first column: uncapped D_theta from the smallest onset (shared prefix)
            axx.imshow(img[ii, oo, j], cmap="gray", vmin=0, vmax=255)
            axx.set_xticks([]), axx.set_yticks([])
            axx.text(0.5, 27, classes[int(pred[ii, oo, s])][:7], color="#17becf", fontsize=5.5, va="bottom", bbox=TAG)
            if o >= 0:
                axx.text(27, 27, f"{cap[c]['shrink'][o, s]:.2f}", color="#f0c000", fontsize=5.5, va="bottom", ha="right", bbox=TAG)
            if r == 0:
                axx.set_title("D_θ (uncapped)" if o < 0 else lab_on[o], fontsize=7, fontweight="bold" if o < 0 else None)
        axes[r, 0].set_ylabel(f"seed {int(all_seeds[s])}", fontsize=7)
    fig.suptitle(f"{c.replace('cap_k', 'gain cap κ = ')}: one noise seed per row; first column uncapped D_θ, then onset r₀ = √t₀\n"
                 f"(each onset is compared with its own uncapped endpoint on the same schedule; 'thru' starts at σ = 80 without the shared prefix)\n"
                 f"cyan: classifier label; yellow: cap strength (mean 1 − ρₜ over capped steps)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, f"cap_seeds_{c}.png"), dpi=130)
    plt.close(fig)
print(f"[cap] wrote cap_summary.csv, cap_gain.png, {len(order)} cap_grid_seed*.png, cap_seeds_*.png in {d}")
