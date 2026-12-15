"""D5 ladder figure from out/d5_ladder.json and out/fmnist_net_gain_ladder{step}.json.
  out/fig_d5_ladder.png   gain by training step; onset and gain = 1 point by step; near copies against Gamma
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, YELLOW = "#257de0", "#f47230", "#f2a600"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
D = json.load(open(os.path.join(OUT, "d5_ladder.json"))); W = D["w_fine"]; rows = D["rows"]
steps = [r["step"] for r in rows]
show = [3000, 6000, 9000, steps[-1]]
fig, ax = plt.subplots(1, 3, figsize=(14.4, 4.6))


def grid(a): a.grid(color=GRID, lw=1); a.set_axisbelow(True)


a = ax[0]; grid(a)
G = json.load(open(os.path.join(OUT, f"fmnist_net_gain_ladder{steps[0]}.json")))
s = np.array(G["sigmas"]) / W
a.plot(s, [q["g_med"] for q in G["gain_orth"]["exact"]], color=INK2, lw=2, label="Exact score")
full = os.path.join(OUT, "fmnist_net_gain_full_cpu.json")
if os.path.exists(full):
    F = json.load(open(full)); wf = json.load(open(os.path.join(OUT, "fmnist_cond_s2c2_full.json")))["windows"]["fine"]
    a.plot(np.array(F["sigmas"]) / wf, [q["g_med"] for q in F["gain_orth"]["gen"]], color=YELLOW, lw=2, label="General U-Net, all images")
for st, col in zip(show, RAMP):
    r = next(x for x in rows if x["step"] == st)
    a.plot(r["sigma_w"], r["g"], color=col, lw=2, label=f"Memorising U-Net, {st:,} steps")
a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.005, 300); a.minorticks_off()
t = [0.15, 0.3, 1, 3, 6]; a.set_xticks(t); a.set_xticklabels([f"{v:g}" for v in t])
a.axhline(1, color=AXIS, lw=1); a.axvline(1, color=AXIS, lw=1); a.text(1.06, 200, "fine window", color=INK2, fontsize=8, va="top")
a.set_xlabel("Noise level (fine windows)"); a.set_ylabel("Gain along the gap, median")
a.set_title("Gain by training step", color=INK, fontsize=10, loc="left")
a.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")

a = ax[1]; grid(a)
k = np.array(steps) / 1000
on = [r["onset_w"] for r in rows]; c1 = [r["cross1_w"] for r in rows]
a.plot(k, on, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, label="Onset")
a.plot(k, c1, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2, label="Gain = 1")
a.axhline(rows[0]["cross1_exact_w"], color=INK2, lw=1, ls=(0, (4, 3)))
a.text(k[0], rows[0]["cross1_exact_w"] + 0.03, f"Gain = 1, exact score ({rows[0]['cross1_exact_w']:.2f})", color=INK2, fontsize=8)
a.text(k[-1] + 0.2, on[-1], f"Onset at {on[-1]:.2f}", color=INK, fontsize=8, va="center")
a.text(k[-1] + 0.2, c1[-1], f"Gain = 1 at {c1[-1]:.2f}", color=INK, fontsize=8, va="center")
a.set_xlim(k[0] - 0.5, k[-1] + 2.6); a.set_ylim(0, 1.6)
a.set_xlabel("Training steps (thousands)"); a.set_ylabel("Noise level (fine windows)")
a.set_title("Onset and gain = 1 point", color=INK, fontsize=10, loc="left")
a.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")

a = ax[2]; grid(a)
gm = [r["gamma"] for r in rows]; nc = [r["share_third"] for r in rows]
a.plot(gm, nc, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
for i in (0, len(rows) - 1):
    a.annotate(f"{steps[i]:,} steps", (gm[i], nc[i]), xytext=(0, 12) if i == 0 else (-30, 10), textcoords="offset points", color=INK, fontsize=8,
               ha="center" if i == 0 else "left")
a.axvline(0, color=AXIS, lw=1)
a.set_ylim(0, 1); a.set_xlim(gm[0] - 0.4, max(gm) + 0.4); a.set_xlabel("Γ, stretch below the fine window"); a.set_ylabel("Near copies, copy ratio < 1/3")
a.set_title("Near copies against Γ", color=INK, fontsize=10, loc="left")

fig.suptitle(f"The memorising U-Net keeps its onset near {np.mean(on):.1f} fine windows while Γ rises from {gm[0]:+.2f} to {gm[-1]:+.2f}".replace("-", "−"),
             x=0.01, y=0.99, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(OUT, "fig_d5_ladder.png"); fig.savefig(out, dpi=170, facecolor="white"); print(out)
