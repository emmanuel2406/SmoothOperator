"""Mixed feature scales from the R1 results, with no new simulation.

R1 gives every feature the same fine half-gap a = 1 and coarse half-separation A. Real features come at different
scales but share one noise level. Feature j with (a_j, A_j = R a_j) at onset r0 behaves exactly like R1's (a = 1, A = R)
feature at onset r0 / a_j: every length in the flow (data, noise, box width h, S-PL ramp delta, the thresholds) scales
together, and only rho / a_j changes, which matters for the memorised test alone. Features are independent
coordinates, so for any mix of scales
    total coarse loss          1 - prod_j (1 - l_j(r0 / a_j))
    P(feature group g has >= 1 interpolated feature)   1 - prod_{j in g} (1 - p_j(r0 / a_j))
with l (per-feature coarse loss) and p (per-feature interpolation rate) read off R1's pooled rates at ratio R and
interpolated in log r0. Per-feature loss is the analytic wrong-group rate e(r0) (R1 matches it to 0.7%) plus the
measured hull-exit rate.

Two-scale mix: k/2 fine features (a = 1) and k/2 coarse features (a = s), same ratio R. Windows (r0 in units of the
fine a):
    any     total coarse loss <= eps and P(at least one of the k features interpolated) >= 1/2   (R1's criterion)
    every   total coarse loss <= eps and, for each scale, P(at least one of its features interpolated) >= 1/2
Also a two-ratio mix at one scale: k/2 features at R = 3 and k/2 at R = 10.

Run after r1_product.py --stage report:  python3 experiments/multifeature/r1_mixed_scale.py
"""
import json
import os

import numpy as np

import r1_product as R1

K = 64
SPREADS = [1, 1.5, 2, 3, 5, 10, 30]
SMOOTHERS = ["box", "splw_k0.5", "splw_k1.2"]
GRID = np.geomspace(0.01, 200, 4000)


def curves(runs, A, sm, level):
    """Per-feature (loss, interpolation) as functions of r0 for R1's (a = 1, A) feature."""
    rr = sorted([r for r in runs if r["A"] == A and r["smoother"] == sm], key=lambda r: r["r0"])
    lr = np.log([r["r0"] for r in rr])
    hull = np.array([r["pooled"]["hull_exit"] for r in rr])
    p = np.array([r["pooled"]["levels"][level] for r in rr])

    def at(r0):
        x = np.clip(np.log(r0), lr[0], lr[-1])  # below the grid p, hull -> first value (0); above -> last value
        return (np.minimum(1.0, R1.e_theory(r0, A) + np.interp(x, lr, hull)), np.interp(x, lr, p))
    return at


def window(ok):
    """[lo, hi] of the first run of True in a boolean array over GRID, or None."""
    if not ok.any():
        return None
    i = int(np.argmax(ok))
    j = i + int(np.argmax(~ok[i:])) if (~ok[i:]).any() else len(ok)
    return GRID[i], GRID[j - 1]


def mix(groups):
    """groups: list of (count, curve, scale). Returns (window_any, window_every)."""
    keep, none_any, every = np.ones_like(GRID), np.ones_like(GRID), np.ones_like(GRID, dtype=bool)
    for n, cur, s in groups:
        loss, p = cur(GRID / s)
        keep *= (1 - loss) ** n
        miss = (1 - p) ** n
        none_any *= miss
        every &= (1 - miss) >= 0.5
    coarse_ok = (1 - keep) <= R1.EPS
    return window(coarse_ok & ((1 - none_any) >= 0.5)), window(coarse_ok & every)


def fmt(w):
    return "  empty      " if w is None else f"[{w[0]:5.2f},{w[1]:6.2f}]"


def main():
    runs = json.load(open(os.path.join(R1.OUT, "r1_runs.json")))["runs"]
    levels = [f"{L:g}" for L in R1.levels_of(runs)]
    lines = [f"Two-scale mix: {K // 2} fine features (a = 1) + {K // 2} coarse (a = s), same ratio R = A/a. "
             f"r0 in units of the fine a. Window 'any': coarse loss <= {R1.EPS} and >= 1 of {K} features interpolated "
             "w.p. >= 1/2; 'every': >= 1 feature of each scale."]
    for level in levels:
        for sm in SMOOTHERS:
            lines.append(f"\n== {sm}, interpolated = |z| <= {level}a")
            lines.append("   s     " + "".join(f"R = {A:g}: any / every{' ' * 22}" for A in R1.AS))
            for s in SPREADS:
                row = []
                for A in R1.AS:
                    cur = curves(runs, A, sm, level)
                    w_any, w_every = mix([(K // 2, cur, 1.0), (K // 2, cur, float(s))])
                    row.append(f"{fmt(w_any)} {fmt(w_every)}   ")
                lines.append(f"  {s:4g}   " + "".join(row))
        lines.append(f"\n== two ratios at one scale: {K // 2} features at R = 3, {K // 2} at R = 10 "
                     f"(interpolated = |z| <= {level}a)")
        for sm in SMOOTHERS:
            w_any, w_every = mix([(K // 2, curves(runs, 3.0, sm, level), 1.0),
                                  (K // 2, curves(runs, 10.0, sm, level), 1.0)])
            lines.append(f"  {sm:10s} any {fmt(w_any)}  every {fmt(w_every)}")
    txt = "\n".join(lines)
    open(os.path.join(R1.OUT, "r1_mixed_scale.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
