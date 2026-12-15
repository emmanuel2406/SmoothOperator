"""Figure 8: Stable Diffusion commit levels (PLAN.md E1). Left: retention against the switch level, the share of seeds
whose prompt-switch image still reads as the first prompt, both orders pooled. Right: the commit level of each pair,
the Spearman-Karber mean of the retention drop as in sd_eval.py commit, with its 90% bootstrap interval over seeds, next
to the team's level where one exists. Reads out/sd/commit.json. Writes out/fig8_sd_commit.png.
"""
import json, math, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PAIRS = [("dragon_donkey", "dragon × donkey", "#257de0", "o"), ("cat_dog", "cat × dog", "#f47230", "s"),
         ("lab_poodle", "labrador × poodle", "#00b894", "^"), ("heli_cat", "helicopter × cat", "#f2a600", "D")]
TEAM = {"lab_poodle": 1.59, "cat_dog": 2.12, "heli_cat": 3.7}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def nonincreasing(ys):
    blocks = []
    for y in ys:
        blocks.append([float(y), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, n2 = blocks.pop(); v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return [v for v, n in blocks for _ in range(n)]


def spearman_karber(xs, ys):
    """Same estimator as sd_eval.py commit."""
    y = nonincreasing(ys); u = np.log(xs); d = [y[i] - y[i + 1] for i in range(len(y) - 1)]
    return None if sum(d) < 0.5 else float(math.exp(sum(di * (u[i] + u[i + 1]) / 2 for i, di in enumerate(d)) / sum(d)))


C = json.load(open(os.path.join(HERE, "out", "sd", "commit.json")))
rows = [(k, lab, col, mk, C[k]) for k, lab, col, mk in PAIRS if k in C]
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
ticks = [0.5, 1, 2, 4, 8]

a = ax[0]
for k, lab, col, mk, c in rows:
    rc = spearman_karber(c["r"], c["retention"])
    a.plot(c["r"], c["retention"], color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.5, label=f"{lab}, {c['seeds']} seed{'s' if c['seeds'] != 1 else ''}")
    if rc:
        a.plot([rc], [0.5], marker=mk, ms=9, color=col, mec=INK, mew=1, zorder=5)
a.axhline(0.5, color=AXIS, lw=1)
a.set_xscale("log"); a.set_xticks(ticks); a.set_xticklabels([f"{t:g}" for t in ticks]); a.minorticks_off()
a.set_ylim(-0.03, 1.03); a.grid(color=GRID, lw=1); a.set_axisbelow(True)
a.set_xlabel("Switch level r = σ/α"); a.set_ylabel("Share still read as the first prompt")
a.set_title("Retention after a prompt switch", color=INK, fontsize=10, loc="left")
a.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")

a = ax[1]
for i, (k, lab, col, mk, c) in enumerate(rows):
    y = len(rows) - 1 - i
    rc = spearman_karber(c["r"], c["retention"]); ci = c.get("ci") if "r_commit_cross" in c else None
    ym, yt = (y + 0.13, y - 0.13) if k in TEAM else (y, y)
    if ci:
        a.plot(ci, [ym, ym], color=col, lw=2, solid_capstyle="round")
    if rc:
        a.plot([rc], [ym], marker=mk, ms=9, color=col, mec="white", mew=1.5, zorder=5)
        a.text(max(rc, ci[1] if ci else rc) * 1.06, ym, f"{rc:.2f}", color=INK, fontsize=8, va="center")
    if k in TEAM:
        a.plot([TEAM[k]], [yt], marker=mk, ms=9, mfc="none", mec=INK2, mew=1.2, zorder=4)
        a.text(TEAM[k] * 1.09, yt, f"{TEAM[k]:.2f}", color=INK2, fontsize=8, va="center")
a.plot([], [], marker="o", ms=8, color=INK2, ls="none", label="Mine, 90% interval over seeds")
a.plot([], [], marker="o", ms=8, mfc="none", mec=INK2, ls="none", label="Team, 16 seeds")
a.set_yticks(range(len(rows))); a.set_yticklabels([lab for _, lab, *_ in rows][::-1], color=INK)
a.set_ylim(-0.6, len(rows) - 0.4)
a.set_xscale("log"); a.set_xlim(0.8, 6); a.set_xticks([1, 2, 4]); a.set_xticklabels(["1", "2", "4"]); a.minorticks_off()
a.grid(axis="x", color=GRID, lw=1); a.set_axisbelow(True)
a.set_xlabel("Commit level r"); a.set_title("Commit level by pair", color=INK, fontsize=10, loc="left")
a.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")

fig.tight_layout()
out = os.path.join(HERE, "out", "fig8_sd_commit.png")
fig.savefig(out, dpi=200); print("wrote", out)
for k, lab, col, mk, c in rows:
    print(f"{lab:18s} seeds {c['seeds']} r_commit {spearman_karber(c['r'], c['retention'])} team {TEAM.get(k)}")
