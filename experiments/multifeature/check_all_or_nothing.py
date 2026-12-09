"""Check of the nearest-pair "all-or-nothing" prediction on the saved S1 samples (no new runs).

Prediction (PLAN.md, S1): the nearest-pair denoiser moves a sample along the line between its two nearest training
points with one shared fraction lambda, so the fine features in which the pair differs are in between together or
not at all.

report_s1_r2a.py counts in-between features over all k features. This script recomputes each sample's final pair
from its final position, splits the features into fine-differing, straddling (the pair differs in group) and
agreeing, and asks which kind carries a "some but not all" count. Writes out/all_or_nothing_check.txt.

  python3 experiments/multifeature/check_all_or_nothing.py
"""
import collections
import json
import os

import numpy as np

import simulator as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
a = 1.0
TIGHT = 0.05   # fine features "agree on lambda" if their positions along the pair's line differ by at most this


def one_run(r):
    k, A, N = r["k"], r["A"], r["N"]
    z = np.load(os.path.join(OUT, "raw", "s1", f"{S.setting_name(k, A, N, r['rep'])}_r{r['r0']:.4f}_pair_k0.5.npz"))
    src = z["src"]
    C = np.where(src >= 2, 1.0, -1.0)
    side = np.unpackbits(z["side"], axis=1)[:, :k].astype(bool)
    g = z["g"].astype(np.float64)
    x = np.where(side, C, -C) * (A + g)
    T = S.means(A)[np.asarray(S.get_list(k, N, A, r["rep"]))]
    d2 = (x * x).sum(1)[:, None] - 2 * x @ T.T + (T * T).sum(1)[None]
    i2 = np.argpartition(d2, 1, axis=1)[:, :2]
    y1, y2 = T[i2[:, 0]], T[i2[:, 1]]
    diff = np.abs(y1 - y2) > 1e-9
    strad = diff & (np.sign(y1) != np.sign(y2))
    fine = diff & ~strad
    nstr = z["nstr_end"].astype(int)
    nfine = z["ndiff_end"].astype(int) - nstr
    same_pair = (diff.sum(1) == z["ndiff_end"]) & (strad.sum(1) == nstr)   # recomputed pair equals the recorded one
    inb = side & (np.abs(g) <= 0.5 * a)                                    # the report's in-between flag
    multi = z["ramp_end"].astype(bool) & (nfine >= 2)
    n_all, n_fine, n_str = inb.sum(1), (inb & fine).sum(1), (inb & strad).sum(1)
    some = multi & (n_all > 0) & (n_all != nfine)                          # the report's "some but not all"
    split = multi & (n_fine > 0) & (n_fine != nfine)                       # the fine features themselves split
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(fine & multi[:, None], (x - y2) / (y1 - y2), np.nan)  # position along the pair's line
    t = np.where(np.isnan(t).all(1)[:, None], 0.5, t)
    wide = multi & (np.nanmax(t, 1) - np.nanmin(t, 1) > TIGHT)             # fine features disagree on lambda
    rsw = z["ramp_switch"] > 0
    return dict(multi=multi.sum(), same_pair=(multi & same_pair).sum(), some=some.sum(),
                some_strad=(some & ~split & (n_str > 0)).sum(), split=split.sum(), split_tight=(split & ~wide).sum(),
                wide=wide.sum(), wide_rsw=(wide & rsw).sum(), multi_rsw=(multi & rsw).sum())


def main():
    runs = [r for r in json.load(open(os.path.join(OUT, "s1_runs.json")))["runs"]
            if r["smoother"] == "pair_k0.5" and r["N"] is not None]
    acc = collections.defaultdict(collections.Counter)
    for r in runs:
        acc[(r["A"], r["k"], r["N"])].update({q: int(v) for q, v in one_run(r).items()})
    L = ["Nearest pair, all-or-nothing: S1 samples on the ramp at the end whose final pair differs in two or more fine features,",
         f"pooled over onsets and lists ({len(runs)} runs). 'fine features' are those where the final pair differs inside one group.",
         "",
         "(1) samples   (2) recomputed pair equals the recorded pair   (3) 'some but not all' counting every feature (the report's count)",
         "(4) share of (3) where the extra count is a feature in which the pair straddles groups",
         "(5) the fine features themselves split, share of (1)   (6) share of (5) where they agree on lambda within "
         f"{TIGHT} and sit at the 0.5a cut",
         "(7) fine features disagree on lambda, share of (1)   (8) share of (7) whose pair changed while on the ramp [same share over (1)]",
         "",
         f"{'A':<5}{'k':<5}{'N':<7}{'(1)':<8}{'(2)':<8}{'(3)':<8}{'(4)':<8}{'(5)':<9}{'(6)':<8}{'(7)':<9}(8)"]
    for (A, k, N), c in sorted(acc.items()):
        m = max(c["multi"], 1)
        f = lambda num, den: "   -    " if den == 0 else f"{num / den:<8.3f}"
        L.append(f"{A:<5g}{k:<5d}{N:<7d}{c['multi']:<8d}{f(c['same_pair'], m)}{f(c['some'], m)}{f(c['some_strad'], c['some'])}"
                 f"{c['split'] / m:<9.4f}{f(c['split_tight'], c['split'])}{c['wide'] / m:<9.4f}"
                 f"{f(c['wide_rsw'], c['wide']).strip()} [{c['multi_rsw'] / m:.3f}]")
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "all_or_nothing_check.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
