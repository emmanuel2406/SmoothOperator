"""Experiment A, image run: two follow-up readings made AFTER the results were seen (not among the four predictions
of out/image_predictions.txt). Reads the saved lists, judges and out/image_summary.json; runs no sampler.

  1. Why other-class blends look valid in 5a: which images are the nearest other-class partners, whether the judge
     places them in their labelled class, and the same blends with a random other-class image.
  2. Per cell, the invalid share against the predicted other-class weight used as is (no fitted number), beside the
     report's predictor and its two baselines, on all cells and on the cells where something happens.

  uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_followup.py
Writes out/image_followup.txt.
"""
import json
import sys

import numpy as np
import torch

import image_run as ir

LINES = []


def print(*a):                                     # every line goes to the file as well
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    sys.stdout.write(s + "\n")


def partners():
    print("== 1. Nearest other-class partners (the 5a starts: 500 per class, or all at 100 per class)")
    say = lambda s="": None
    for name in ir.CLASS_SETS:
        S = ir.load_set(name)
        clf, acc = ir.get_judge(name, S, "image_", say)
        for n in ir.SIZES:
            Y, lab = S["lists"][n]
            rows = ir.blend_rows(S, n, ir.N_BLEND)
            i_same, i_other = ir.nearest_split(Y, lab, rows)
            jc, jt = ir.judge(clf, Y)
            acc_list = (jc == lab).float().mean().item()
            part = i_other
            acc_part = (jc[part] == lab[part]).float().mean().item()          # judge agrees with the partner's label
            uniq, cnt = torch.unique(part, return_counts=True)
            top = cnt.sort(descending=True).values
            # the same blends with a RANDOM other-class image, at weights 0.5 and 1
            g = torch.Generator().manual_seed(0)
            rnd = torch.empty(len(rows), dtype=torch.long)
            for c in range(S["k"]):
                m = lab[rows] == c
                pool = torch.nonzero(lab != c).flatten()
                rnd[m] = pool[torch.randint(len(pool), (int(m.sum()),), generator=g)]
            sc, st = jc[rows], jt[rows]
            res = []
            for idx in (part, rnd):
                for w in (0.5, 1.0):
                    oc, ot = ir.judge(clf, ir.blend(Y[rows], Y[idx], w))
                    s, v = ir.invalid_rule(sc, st, oc, ot)
                    res.append((s | v).float().mean().item())
            back = (Y > -0.9).float().mean(1)                                   # share of pixels that are not background
            print(f"{name:14s} n={n:4d}: judge right on list {acc_list:.3f}, on nearest other-class partners {acc_part:.3f}; "
                  f"{len(uniq)} distinct partners for {len(rows)} starts, top 5 take {top[:5].sum().item()/len(rows):.2f}; "
                  f"ink share partners {back[part].mean():.2f} vs list {back.mean():.2f}; "
                  f"invalid nearest w=.5/1: {res[0]:.3f}/{res[1]:.3f}, random other-class w=.5/1: {res[2]:.3f}/{res[3]:.3f}")


def cells():
    print("\n== 2. Absolute error of the predicted invalid share per cell (post hoc)")
    C = list(json.load(open(ir.out("summary.json")))["cells"].values())
    inv = np.array([c["inv"] for c in C]); r0 = np.array([c["r0"] for c in C])
    P = {"report's predictor (blend curves)": np.array([c["pred"] for c in C]),
         "predicted other-class weight, as is": np.array([c["chi_hat"] for c in C]),
         "exact other-class weight, as is": np.array([c["chi"] for c in C]),
         "crossing share x fitted scale": np.asarray(ir.scale_fit(np.array([c["cross_hat"] for c in C]), inv)[1]),
         "onset alone, monotone fit": np.asarray(ir.isotonic(r0, inv))}
    for lab, m in (("all 72 cells", inv >= 0), ("cells with invalid >= 0.02", inv >= 0.02), ("last two onsets", np.array([c["onset_i"] >= 6 for c in C]))):
        print(f"{lab} ({int(m.sum())}):")
        for k, p in P.items():
            e = np.abs(p - inv)[m]
            print(f"   {k:38s} median {np.median(e):.4f}  mean {e.mean():.4f}  largest {e.max():.4f}")
    src = np.array([c["src"] for c in C]); chi = np.array([c["chi"] for c in C])
    print("source loss vs exact chi: largest |diff|", np.abs(src - chi).max().round(4), " corr", np.corrcoef(src, chi)[0, 1].round(4))
    print("corr invalid vs chi_hat", np.corrcoef(inv, P["predicted other-class weight, as is"])[0, 1].round(4))


if __name__ == "__main__":
    partners()
    cells()
    open(ir.out("followup.txt"), "w").write("\n".join(LINES) + "\n")
