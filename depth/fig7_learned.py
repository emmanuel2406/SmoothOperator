"""Figure 7: learned smoothers. Four-point toy (plan_d1.json, A/a = 5): core width read from the trained network's slope
at the middle of the fine gap against the noise level, next to the exact score; and interpolation of the switched sampler
(exact score above the onset, the network below). A third panel shows the FashionMNIST U-Net gain (fmnist_net gain) once
out/fmnist_net_gain_full.json exists.
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {0.0: "#257de0", 1e-3: "#f47230", 1e-2: "#00b894"}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
D = [c for c in json.load(open(os.path.join(HERE, "out", "plan_d1.json"))) if c["A"] == 5.0]
gain_file = next((f for f in (os.path.join(HERE, "out", n) for n in ("fmnist_net_gain_full.json", "fmnist_net_gain_full_cpu.json"))
                  if os.path.exists(f) and "gain_orth" in json.load(open(f))), None)
npan = 3 if gain_file else 2
W_FINE = json.load(open(os.path.join(HERE, "out", "fmnist_cond_s2c2_full.json")))["windows"]["fine"]
fig, ax = plt.subplots(1, npan, figsize=(4.8 * npan, 4.6))
FINE = 1.08


def xaxis(a, lo, hi, ticks):
    a.set_xscale("log"); a.set_xlim(lo, hi); a.set_xticks(ticks); a.set_xticklabels([f"{v:g}" for v in ticks]); a.minorticks_off()
    a.grid(color=GRID, lw=1); a.set_axisbelow(True)


a = ax[0]; xaxis(a, 0.02, 3, [0.03, 0.1, 0.3, 1, 3])
r = np.array([row["r0"] for row in D[0]["rows"]]); s = np.argsort(r)
a.plot(r[s], np.array([row["keff_fine_exact"] for row in D[0]["rows"]])[s], color=INK2, lw=2, label="Exact score")
for c in D:
    if c["wd"] in COL:
        a.plot(r[s], np.array([row["keff_fine"] for row in c["rows"]])[s], color=COL[c["wd"]], lw=2, label=f"Network, weight decay {c['wd']:g}")
a.set_ylim(0, 2.5); a.axvline(FINE, color=AXIS, lw=1); a.text(FINE * 1.06, 2.42, "fine window", color=INK2, fontsize=8, va="top")
a.set_xlabel("Noise level r / a"); a.set_ylabel("Core width κ"); a.set_title("Core width along the fine gap", color=INK, fontsize=10, loc="left")

a = ax[1]; xaxis(a, 0.02, 3, [0.03, 0.1, 0.3, 1, 3])
for c in D:
    if c["wd"] in COL:
        rr = sorted(c["rows"], key=lambda q: q["r0"]); rr = [q for q in rr if q["r0"] <= 3]
        a.plot([q["r0"] for q in rr], [q["I"] for q in rr], color=COL[c["wd"]], lw=2)
a.set_ylim(0, 0.7); a.axvline(FINE, color=AXIS, lw=1); a.text(FINE * 1.06, 0.68, "fine window", color=INK2, fontsize=8, va="top")
a.set_xlabel("Onset r₀ / a"); a.set_ylabel("Interpolation rate I"); a.set_title("Exact score above the onset, network below", color=INK, fontsize=10, loc="left")

if npan == 3:
    G = json.load(open(gain_file)); h = G["h_med"]; sig = np.array(G["sigmas"]) / h; a = ax[2]
    xaxis(a, sig.min() / 1.1, sig.max() * 1.1, [0.1, 0.2, 0.5, 1, 2])
    style = {"exact": (INK2, "-", "Exact score"), "spl_0.5": (INK2, (0, (5, 2)), "S-PL, κ = 0.5"), "spl_1": (INK2, (0, (1, 1.5)), "S-PL, κ = 1"),
             "gen": ("#f2a600", "-", "U-Net")}
    for nm, (col, ls, lab) in style.items():
        if nm in G["gain_orth"]: a.plot(sig, [q["g_med"] for q in G["gain_orth"][nm]], color=col, lw=2, ls=ls, label=lab)
    a.set_yscale("log"); a.set_ylim(0.005, 300); a.axhline(1, color=AXIS, lw=1); a.axvline(W_FINE / h, color=AXIS, lw=1)
    a.text(W_FINE / h * 1.06, 200, "fine window", color=INK2, fontsize=8, va="top")
    a.set_xlabel("Noise level r / half-gap"); a.set_ylabel("Gain along the gap, median")
    a.set_title("FashionMNIST, nearest-neighbour gaps", color=INK, fontsize=10, loc="left")
    h3, l3 = a.get_legend_handles_labels(); a.legend(h3, l3, frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=4, frameon=False, fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.0, 0.945))
fig.suptitle("A trained network follows the exact score down to its fine window and smooths below it" if npan == 3 else
             "A trained network is the exact score above 0.78a and a smoother with a capped core width below", x=0.01, y=0.995, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.02, 1, 0.89))
out = os.path.join(HERE, "out", "fig7_learned.png"); fig.savefig(out, dpi=170, facecolor="white"); print(out)
