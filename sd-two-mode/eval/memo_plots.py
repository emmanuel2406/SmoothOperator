"""Figure and image sheets for the memorization experiment -> results/memo/."""
from __future__ import annotations

import io
import json

import matplotlib
import torch
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.memo_analyze import CELLS, OUTCOMES, ROOT, load  # noqa: E402
from eval.sets_sheets import FONT  # noqa: E402

LAB = {"trunk": "no smoothing", "fresh|1|600": "no smoothing,\nfresh noise from 600", "999|8|0": "τ=8, never off",
       "999|inf|600": "τ=∞, off at 600", "999|inf|0": "τ=∞, never off"}
COL = ["#257de0", "#8fbff0", "#f47230", "#00b894", "#c9c9c9"]


def bars():
    S = json.load(open(f"{ROOT}/summary.json"))["models"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for a, (key, title) in zip(ax, (("n16|16", "Trained on 16 cats + 16 dogs (memorizes)"), ("n512|512", "Trained on 512 cats + 512 dogs (does not)"))):
        for y, c in enumerate(CELLS):
            left = 0
            for k, o in enumerate(OUTCOMES):
                v = 100 * S[key]["cells"][c]["outcome"][o]
                a.barh(y, v, left=left, color=COL[k], edgecolor="white", lw=1.5, height=0.72, label=o if y == 0 else None)
                if v >= 4:
                    a.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=10)
                left += v
        a.set(xlim=(0, 100), xlabel="% of 256 samples")
        a.set_title(title, loc="left", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_yticks(range(5), [LAB[c] for c in CELLS])
    ax[0].invert_yaxis()
    h, n = ax[0].get_legend_handles_labels()
    names = ["copies the same photo", "copies another photo, same animal", "copies another photo, other animal", "not a copy, realistic", "not a copy, broken"]
    fig.legend(h, names, ncol=5, frameon=False, loc="lower center", fontsize=9.5)
    fig.suptitle("Where samples end up, relative to the photos the model was trained on", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{ROOT}/outcomes.png", dpi=150)


def sheet(n: int, seed: int, idx: list[int], w: int = 165):
    P = load(f"{ROOT}/per_sample.pt")[f"n{n}|{n}"]
    ph = load(f"{ROOT}/judge/train{n}_photos.pt")["cells"]["ref"]["jpg"]
    J = load(f"{ROOT}/judge/n{n}/seed_{seed:04d}.pt")["cells"]
    rows = [("nearest training photo\n(to the unsmoothed image)", None)] + [(LAB[c].replace("τ=∞", "tau=inf").replace("τ", "tau"), c) for c in CELLS] \
        + [("nearest training photo\n(to 'off at 600')", "near600")]
    left = 190
    im = Image.new("RGB", (left + len(idx) * (w + 3), len(rows) * (w + 17)), "white")
    d = ImageDraw.Draw(im)
    for y, (lab, c) in enumerate(rows):
        d.multiline_text((4, y * (w + 17) + w // 2 - 12), lab, fill="black", font=FONT)
        for x, i in enumerate(idx):
            g = seed * 32 + i
            if c in (None, "near600"):
                b, t = ph[P["trunk" if c is None else "999|inf|600"]["idx"][g]], ""
            else:
                b, t = J[c]["jpg"][i], f"similarity {P[c]['sim'][g]:.2f}"
            im.paste(Image.open(io.BytesIO(b)).resize((w, w), Image.LANCZOS), (left + x * (w + 3), y * (w + 17)))
            d.text((left + x * (w + 3) + 2, y * (w + 17) + w), t, fill="black", font=FONT)
    im.save(f"{ROOT}/images_n{n}.jpg", quality=90)


def new_sheet(w: int = 150):
    """Every 'not a copy, realistic' sample of the 16-photo model, above its nearest training photo."""
    P = load(f"{ROOT}/per_sample.pt")["n16|16"]
    ph = load(f"{ROOT}/judge/train16_photos.pt")["cells"]["ref"]["jpg"]
    J = [load(f"{ROOT}/judge/n16/seed_{s:04d}.pt")["cells"] for s in range(8)]
    hit = [(c, i) for c in CELLS for i in torch.where(P[c]["outcome"] == 3)[0].tolist()]
    cols = 12
    im = Image.new("RGB", (cols * (w + 3), -(-len(hit) // cols) * (2 * w + 40)), "white")
    d = ImageDraw.Draw(im)
    for k, (c, i) in enumerate(hit):
        x, y = k % cols * (w + 3), k // cols * (2 * w + 40)
        d.multiline_text((x + 2, y), f"{LAB[c].replace(chr(10), ' ').replace('∞', 'inf').replace('τ', 'tau')[:22]}\n#{i} sim {P[c]['sim'][i]:.2f}", fill="black", font=FONT)
        for r, b in enumerate((J[i // 32][c]["jpg"][i % 32], ph[P[c]["idx"][i]])):
            im.paste(Image.open(io.BytesIO(b)).resize((w, w), Image.LANCZOS), (x, y + 32 + r * (w + 2)))
    im.save(f"{ROOT}/not_copies_n16.jpg", quality=90)
    print({c: sum(h[0] == c for h in hit) for c in CELLS})


if __name__ == "__main__":
    bars()
    for n in (16, 512):
        sheet(n, 1, list(range(10)))             # seed and samples fixed in advance, not selected
    new_sheet()
