"""Figures and image sheets for the three mode-set experiments -> results/sets/.

    PYTHONPATH=. python eval/sets_plots.py
"""
from __future__ import annotations

import io
import json

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.sets_metrics import ROOT, SETS  # noqa: E402
from eval.sets_sheets import FONT, sheet  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # reference categorical order
GRAY, INK = "#777777", "#222222"
S = json.load(open(f"{ROOT}/summary.json"))
PAIR = {"cat-dog": "cat / dog", "cat-tiger": "cat / tiger", "cat-lamp": "cat / lamp", "cat-car": "cat / car"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#aaaaaa",
                     "axes.titlesize": 11, "axes.titlelocation": "left", "text.color": INK})


def val(cell, key):
    m = cell[key]
    return m["mean"], m["mean"] - m["ci95"][0], m["ci95"][1] - m["mean"]


def line(ax, x, cells, key, color, label, dx=0.0):
    v = np.array([val(c, key) for c in cells])
    ax.errorbar(np.array(x) + dx, 100 * v[:, 0], yerr=100 * v[:, 1:].T.clip(0), color=color, lw=2, marker="o", ms=5,
                elinewidth=1, label=label)


def base(ax, cell, key):
    y = 100 * cell[key]["mean"]
    ax.axhline(y, color=GRAY, ls="--", lw=1)
    ax.set_ylim(top=ax.get_ylim()[1] + 3)
    ax.text(0.995, ax.get_ylim()[1] - 1.2, "dashed: no smoothing", color=GRAY, fontsize=8, ha="right", transform=ax.get_yaxis_transform())
    del y


def exp1():
    G = S["sets"]["cat-dog"]["cells"]
    taus = ["4", "8", "16", "32", "inf"]
    x = np.arange(5)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for k, (off, lab) in enumerate([("800", "off at t=800"), ("600", "off at t=600"), ("400", "off at t=400"), ("0", "never off")]):
        cs = [G[f"999|{t}|{off}"] for t in taus]
        line(ax[0], x, cs, "realistic", C[k], lab, 0.05 * (k - 1.5))
        line(ax[1], x, cs, "changed", C[k], lab, 0.05 * (k - 1.5))
        X, Y = [100 * c["changed"]["mean"] for c in cs], [100 * c["realistic"]["mean"] for c in cs]
        ax[2].plot(X, Y, "-o", color=C[k], lw=2, ms=5, label=lab)
    base(ax[0], G["trunk"], "realistic")
    ax[0].set_title("Realistic (well-formed) images")
    ax[1].set_title("Visibly different from the unsmoothed image")
    for a in ax[:2]:
        a.set_xticks(x, ["4", "8", "16", "32", "∞"])
        a.set_xlabel("smoothing level τ")
        a.set_ylabel("% of samples")
    ax[2].axhline(100 * G["trunk"]["realistic"]["mean"], color=GRAY, ls="--", lw=1)
    ax[2].set(xlabel="% visibly different", ylabel="% realistic")
    ax[2].set_title("Trade-off (each dot is one τ; up and right is better)")
    ax[0].legend(frameon=False, fontsize=9, loc="lower left", title="smoothing on from t=999")
    for a in ax:
        a.grid(alpha=0.2)
    fig.suptitle("Experiment 1, cat/dog: switching smoothing off again keeps images realistic  (256 paired samples per point, 95% CI)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/exp1_levels_and_windows.png", dpi=150)


def exp2():
    order = ["cat-dog", "cat-tiger", "cat-lamp", "cat-car"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    grid_t = np.arange(999, 0, -4)
    for k, n in enumerate(order):
        s = S["sets"][n]
        st = np.array(s["settle_all"])
        ax[0].plot(grid_t, [100 * (st >= t).mean() for t in grid_t], color=C[k], lw=2, label=f"{PAIR[n]} (median {s['settle_t']['median']:.0f})")
        line(ax[1], np.arange(5), [s["cells"][c] for c in ("trunk", "999|2|0", "999|8|0", "999|32|0", "999|inf|0")], "realistic",
             C[k], PAIR[n], 0.05 * (k - 1.5))
        new = [s["cells"][c]["new_real"]["mean"] for c in ("999|inf|600", "999|inf|0")]
        for j, (v, hatch) in enumerate(zip(new, (None, "///"))):
            ax[2].bar(k + (j - 0.5) * 0.38, 100 * v, 0.35, color=C[k], alpha=1 if j == 0 else 0.45, hatch=hatch, edgecolor="white")
            ax[2].text(k + (j - 0.5) * 0.38, 100 * v + 1, f"{100 * v:.0f}", ha="center", fontsize=9)
    ax[0].invert_xaxis()
    ax[0].set(xlabel="diffusion time t (noise → image)", ylabel="% of unsmoothed samples")
    ax[0].set_title("Mode already settled (posterior > 0.99 from here on)")
    ax[1].set_xticks(range(5), ["none", "2", "8", "32", "∞"])
    ax[1].set(xlabel="smoothing level τ (never switched off)", ylabel="% of samples", ylim=(0, 102))
    ax[1].set_title("Realistic images")
    ax[2].set_xticks(range(4), [PAIR[n] for n in order])
    ax[2].set(ylabel="% of samples")
    ax[2].set_title("New and realistic at τ=∞\n(solid: off at t=600, hatched: never off)")
    for a in ax[:2]:
        a.legend(frameon=False, fontsize=9, loc="lower left" if a is ax[1] else "center right")
        a.grid(alpha=0.2)
    fig.suptitle("Experiment 2: modes that are further apart settle earlier and are damaged more by constant smoothing"
                 "  (cat/dog 256, others 128 samples per point)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/exp2_distance.png", dpi=150)


def exp3():
    fam = {"all animals": [("cat-dog", "k=2"), ("cat-dog-tiger", "k=3: + tiger"), ("cat-dog-tiger-rabbit", "k=4: + tiger, rabbit")],
           "with objects": [("cat-dog", "k=2"), ("cat-dog-lamp", "k=3: + lamp"), ("cat-dog-lamp-car", "k=4: + lamp, car")]}
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    cells = ("trunk", "999|2|0", "999|8|0", "999|32|0", "999|inf|0")
    for a, (title, sets) in zip(ax[:2], fam.items()):
        for k, (n, lab) in enumerate(sets):
            c = S["sets"][n]["cells"]
            line(a, np.arange(5), [c[x] for x in cells], "realistic", C[k], lab, 0.05 * (k - 1))
            m, lo, hi = val(c["999|inf|600"], "realistic")
            a.errorbar([5 + 0.12 * (k - 1)], [100 * m], yerr=[[100 * lo], [100 * hi]], color=C[k], marker="D", ms=7, elinewidth=1)
        a.axvline(4.5, color="#cccccc", lw=1)
        a.set_xticks(range(6), ["none", "2", "8", "32", "∞", "∞, off\nat 600"])
        a.set(xlabel="smoothing level τ", ylabel="% of samples", ylim=(0, 102))
        a.set_title(f"Realistic images, {title}")
        a.legend(frameon=False, fontsize=9, loc="lower left")
        a.grid(alpha=0.2)
    for cell, mk, ls in (("999|inf|600", "D", "-"), ("999|inf|0", "o", ":")):
        for names, col, lab in ((["cat-dog", "cat-dog-tiger", "cat-dog-tiger-rabbit"], C[0], "animals"),
                                (["cat-dog", "cat-dog-lamp", "cat-dog-lamp-car"], C[1], "with objects")):
            y = [100 * S["sets"][n]["cells"][cell]["switch_real"]["mean"] for n in names]
            ax[2].plot([2, 3, 4], y, color=col, ls=ls, marker=mk, lw=2, label=f"{lab}, {'off at 600' if cell.endswith('600') else 'never off'}")
    ax[2].set_xticks([2, 3, 4])
    ax[2].set(xlabel="number of modes k", ylabel="% of samples", ylim=(0, 60))
    ax[2].set_title("Clean switch to another mode (τ=∞)")
    ax[2].legend(frameon=False, fontsize=8.5, loc="upper left")
    ax[2].grid(alpha=0.2)
    col = {"cat": C[0], "dog": C[1], "lamp": C[2], "car": C[3]}
    y, labs = 0, []
    for n in ("cat-dog-lamp", "cat-dog-lamp-car"):
        for c, lab in (("trunk", "no smoothing"), ("999|inf|600", "∞, off at 600"), ("999|inf|0", "∞, never off")):
            left = 0
            for nm, f in zip(SETS[n], S["sets"][n]["cells"][c]["mode_frac"]):
                ax[3].barh(y, 100 * f, left=left, color=col[nm], edgecolor="white", lw=2, height=0.75)
                ax[3].text(left + 50 * f, y, f"{nm} {100 * f:.0f}" if f > 0.1 else f"{100 * f:.0f}", ha="center", va="center", fontsize=8, color=INK)
                left += 100 * f
            labs.append(lab)
            y += 1
        y += 0.5
    ax[3].set_yticks([0, 1, 2, 3.5, 4.5, 5.5], labs)
    ax[3].invert_yaxis()
    ax[3].set(xlabel="% of samples (model's final mode)", xlim=(0, 100))
    ax[3].set_title("Smoothing moves samples to the dog mode")
    fig.suptitle("Experiment 3: more modes (cat/dog 256, others 128 samples per point, 95% CI)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{ROOT}/exp3_more_modes.png", dpi=150)


def sheets():
    sheet("cat-dog", ["trunk", "999|4|0", "999|8|0", "999|32|0", "999|inf|0", "999|inf|400", "999|inf|600", "999|inf|800"],
          list(range(64, 74)), f"{ROOT}/exp1_images.jpg", w=170, transpose=True)
    for out, sets in (("exp2_images", ["cat-dog", "cat-tiger", "cat-lamp", "cat-car"]),
                      ("exp3_images", ["cat-dog", "cat-dog-tiger", "cat-dog-tiger-rabbit", "cat-dog-lamp", "cat-dog-lamp-car"])):
        rows = [(n, c) for n in sets for c in ("trunk", "999|inf|600", "999|inf|0")]
        w, left, idx = 150, 190, list(range(32, 43))                # same noise in every row; seed chosen in advance
        im = Image.new("RGB", (left + len(idx) * (w + 3), sum(w + (3 if k % 3 < 2 else 16) for k in range(len(rows)))), "white")
        d, y = ImageDraw.Draw(im), 0
        for k, (n, c) in enumerate(rows):
            J = torch.load(f"{ROOT}/judge/{n}/seed_{idx[0] // 32:04d}.pt", map_location="cpu", weights_only=False)["cells"][c]
            d.multiline_text((4, y + w // 2 - 16), n.replace("-", " / ") + "\n" + {"trunk": "no smoothing", "999|inf|600": "tau=inf, off at t=600",
                                                                                "999|inf|0": "tau=inf, never off"}[c], fill="black", font=FONT)
            for x, i in enumerate(idx):
                im.paste(Image.open(io.BytesIO(J["jpg"][i % 32])).resize((w, w), Image.LANCZOS), (left + x * (w + 3), y))
            y += w + (3 if k % 3 < 2 else 16)
        im.save(f"{ROOT}/{out}.jpg", quality=90)


def combos():
    """Every smoothed image the blind audit confirmed as a real combination, above its unsmoothed pair."""
    items, rat = json.load(open(f"{ROOT}/audit/key.json")), json.load(open(f"{ROOT}/audit/ratings.json"))
    hit = sorted({(n, c, i) for k, (p, n, c, i) in enumerate(items) if rat[str(k + 1)] in ("W2", "WH") and c != "trunk"})
    w = 220
    im = Image.new("RGB", (len(hit) * (w + 4), 2 * w + 60), "white")
    d = ImageDraw.Draw(im)
    for x, (n, c, i) in enumerate(hit):
        J = torch.load(f"{ROOT}/judge/{n}/seed_{i // 32:04d}.pt", map_location="cpu", weights_only=False)["cells"]
        d.multiline_text((x * (w + 4) + 2, 2), f"{n} #{i}\n" + ("off at 600" if c.endswith("600") else "never off"), fill="black", font=FONT)
        for r, cell in enumerate(("trunk", c)):
            im.paste(Image.open(io.BytesIO(J[cell]["jpg"][i % 32])).resize((w, w), Image.LANCZOS), (x * (w + 4), 38 + r * (w + 4)))
    im.save(f"{ROOT}/true_combinations.jpg", quality=92)
    print("true combinations:", hit)


if __name__ == "__main__":
    exp1()
    exp2()
    exp3()
    sheets()
    combos()
