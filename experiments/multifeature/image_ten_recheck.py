"""Second route to the headline numbers of the ten-class image run (image_ten.py).

image_ten.py's report reads the per-sample files, averages per start and interpolates with its own functions. This
file reads only the per-cell summaries in out/image10_runs.json (means over samples, written by the sampler stage),
interpolates with numpy.interp, and prints both next to each other. No sampler, no judge, no per-sample file.

  .venv/bin/python experiments/multifeature/image_ten_recheck.py        -> out/image10_recheck.txt
"""
import json
import os
import re

import numpy as np

OUT = os.environ.get("MULTIFEATURE_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
UPPER = ("T-shirt/top", "Pullover", "Coat", "Shirt")
LEVEL, ACTIVE = 0.20, 0.05
PAIR_NAMES = dict(trouser="Trouser", bag="Bag", sneaker="Sneaker", boot="Ankle boot", pullover="Pullover", coat="Coat",
                  sandal="Sandal", dress="Dress", tshirt="T-shirt/top", shirt="Shirt")


def at_level(rows, level, field):
    """rows sorted by r0. The onset where beta first reaches `level` (straight lines in log r0), and `field` there."""
    lx = np.log([r["r0"] for r in rows])
    beta = np.array([r["beta"] for r in rows])
    hit = np.nonzero(beta >= level)[0]
    if len(hit) == 0 or hit[0] == 0:
        return None, None
    i = hit[0]
    x = lx[i - 1] + (level - beta[i - 1]) * (lx[i] - lx[i - 1]) / (beta[i] - beta[i - 1])
    vals = np.array([r[field] for r in rows], float)
    return float(np.exp(x)), np.stack([np.interp(x, lx, v) for v in vals.reshape(len(rows), -1).T]).reshape(vals.shape[1:])


def main():
    runs = json.load(open(os.path.join(OUT, "image10_runs.json")))
    summ = json.load(open(os.path.join(OUT, "image10_summary.json")))
    names = runs["sets"]["ten"]["names"]
    cells = list(runs["cells"].values())
    sizes = runs["config"]["sizes"]
    L = ["Second route to the headline numbers of the ten-class image run: per-cell summaries of out/image10_runs.json and",
         "numpy.interp, against the report's own figures (out/image10_summary.json). Differences come from averaging per",
         "sample here and per start there, which is the same mean, so they should be at rounding level.", ""]
    w = L.append
    act = [c for c in cells if c["chi"] >= ACTIVE]
    for f in ("chi_hat", "src"):
        r = [c[f] / c["chi"] for c in act]
        w(f"{f} over chi in the {len(act)} of {len(cells)} cells with chi >= {ACTIVE}: {min(r):.3f} to {max(r):.3f}, median {np.median(r):.3f}")
        worst = min(act, key=lambda c: c[f] / c["chi"]), max(act, key=lambda c: c[f] / c["chi"])
        w("   lowest and highest: " + "; ".join(f"n={c['size']}, r0 = {c['rel']:.2f} h_n: {f} {c[f]:.4f}, chi {c['chi']:.4f}" for c in worst))
    w("")
    chi = {}
    worst = 0.0
    for n in sizes:
        rows = sorted((c for c in cells if c["size"] == n), key=lambda c: c["r0"])
        r0, v = at_level(rows, LEVEL, "chi")
        ref = summ["measures"][str(n)]["at"]["b0.20"]
        chi[n] = None if r0 is None else float(v)
        if r0 is None or ref is None:
            w(f"n={n}: blending {LEVEL} not reached (here {r0 is None}, report {ref is None})")
            continue
        worst = max(worst, abs(chi[n] - ref["chi"]), abs(r0 - ref["r0"]))
        w(f"n={n}: blending {LEVEL} at r0 {r0:.4f} (report {ref['r0']:.4f}); chi there {chi[n]:.4f} (report {ref['chi']:.4f})")
    if all(chi[n] is not None for n in sizes):
        w(f"chi at {sizes[-1]} over chi at {sizes[0]} per class: {chi[sizes[-1]] / chi[sizes[0]]:.3f}")
    big = sizes[-1]
    rows = sorted((c for c in cells if c["size"] == big), key=lambda c: c["r0"])
    r0, F = at_level(rows, LEVEL, "flow")
    if r0 is not None:
        off = np.array(F)
        np.fill_diagonal(off, 0.0)
        U = [i for i, nm in enumerate(names) if nm in UPPER]
        frm, within = off[U].sum() / off.sum(), off[np.ix_(U, U)].sum() / off[U].sum()
        ref = np.array(summ["measures"][str(big)]["at"]["b0.20"]["flow"])
        worst = max(worst, float(np.abs(np.array(F) - ref).max()))
        w(f"n={big}: upper-body starts carry {frm:.4f} of the other-class weight; {within:.4f} of theirs lands on upper-body classes")
        w(f"   mean of the classes' chi from the table: {off.sum() / len(names):.4f}; largest |table here - table in the report| {np.abs(np.array(F) - ref).max():.2e}")
        w("   chi per start class: " + ", ".join(f"{nm} {v:.3f}" for nm, v in zip(names, off.sum(1))))
    w("")
    w(f"largest difference from the report over r0, chi and the table: {worst:.2e}")
    if r0 is not None:
        w("")
        w("POST HOC (read after the results, not a prediction): do the class pairs add up? Per pair run on its own, chi at")
        w(f"blending {LEVEL} and 1000 per class (out/image10_calibration.txt) against the same pair inside the ten-class list:")
        w("half the weight the two classes pass to each other. The lists, the seed and the onset differ, so this is rough.")
        tot2 = tot10 = 0.0
        for line in open(os.path.join(OUT, "image10_calibration.txt")):
            m = re.match(r"\s+image\d?_(\w+)\s+100 per class [\d.]+, 1000 per class ([\d.]+)", line)
            if not m:
                continue
            a, b = (names.index(PAIR_NAMES[t]) for t in m.group(1).split("_"))
            v10, v2 = (off[a, b] + off[b, a]) / 2, float(m.group(2))
            tot2, tot10 = tot2 + v2, tot10 + v10
            w(f"   {names[a]} / {names[b]}: alone {v2:.3f}, in the ten-class list {v10:.3f}")
        w(f"   the ten pairs: alone {tot2:.3f}, in the ten-class list {tot10:.3f} ({tot10 / tot2:.2f}); the other 35 pairs: {off.sum() / 2 - tot10:.3f}")
        w(f"   0.2 x the sum over all 45 pairs = {0.2 * off.sum() / 2:.4f}, the mean chi (an identity, as a check)")
    text = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "image10_recheck.txt"), "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
