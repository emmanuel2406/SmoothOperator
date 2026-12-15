"""Figure: FashionMNIST interpolation rate and coarse damage against the onset, measured and predicted, windows marked.

    python fig_fmnist_curves.py --json out/fmnist_cond_s2c2_full.json --pred event --kappa 0.5 1
    python fig_fmnist_curves.py --json out/fmnist_onset_s2c2.json --pred snap --kappa 0.25 0.5 1 2
"""
import argparse, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--json", default="out/fmnist_onset_s2c2.json")
p.add_argument("--pred", default="snap")
p.add_argument("--pred_name", default=None)
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--out", default=None)
args = p.parse_args()
s = json.load(open(args.json))
w = s["windows"]; win = [("fine", w.get("fine", w.get("r_half_fine"))), ("class", w.get("class", w.get("r_half_class"))), ("group", w.get("group", w.get("r_half_group")))]
INK, INK2, GRID, AXIS, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
K = len(args.kappa)
fig, ax = plt.subplots(2, K, figsize=(3.1 * K + 0.6, 5.4), sharex=True, sharey="row")
pred_name = args.pred_name or {"snap": "Predicted from the onset state", "event": "Predicted from the onset state", "relax": "Predicted from the onset state"}[args.pred]
for j, kp in enumerate(args.kappa):
    rr = [r for r in s["rows"] if abs(r["kappa"] - kp) < 1e-9 and r["r0"] < 79]
    x = [r["r0"] for r in rr]
    for i, key in enumerate(("I", "L")):
        a = ax[i, j]
        a.grid(axis="y", color=GRID, lw=1); a.set_axisbelow(True)
        for nm, v in win:
            if v:
                a.axvline(v, color=AXIS, lw=1)
                if i == 0: a.text(v, 1.01, nm, transform=a.get_xaxis_transform(), ha="center", va="bottom", color=INK2, fontsize=8)
        if key == "L":
            a.axhline(0.1, color=AXIS, lw=1)
            if j == 0: a.text(x[0], 0.108, "limit 0.1", ha="left", va="bottom", color=INK2, fontsize=8)
        a.plot(x, [r[f"{key}_{args.pred}"] for r in rr], color=ORANGE, lw=2, solid_capstyle="round", label=pred_name)
        a.plot(x, [r[key] for r in rr], color=BLUE, lw=0, marker="o", ms=6.5, mec="white", mew=1.2, label="Measured")
        a.set_xscale("log"); a.set_ylim(0, 1 if key == "I" else 0.6)
        a.set_xticks([0.5, 1, 2, 5, 10]); a.set_xticklabels(["0.5", "1", "2", "5", "10"]); a.minorticks_off()
        if i == 0: a.set_title(f"κ = {kp:g}", color=INK, fontsize=10, pad=16, loc="left")
        if i == 1: a.set_xlabel("Smoothing onset r₀")
    ax[0, 0].set_ylabel("Interpolation rate I"); ax[1, 0].set_ylabel("Coarse damage L")
h, l = ax[0, 0].get_legend_handles_labels()
fig.suptitle("FashionMNIST, exact score above the onset and S-PL below", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
fig.legend(h[::-1], l[::-1], loc="upper left", ncol=2, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.0, 0.955))
fig.tight_layout(rect=(0, 0, 1, 0.9))
out = args.out or os.path.splitext(args.json)[0] + f"_curves_{args.pred}.png"
fig.savefig(out, dpi=170, facecolor="white"); print(out)
