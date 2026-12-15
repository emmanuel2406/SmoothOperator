"""Experiment A, a two-point check of nearest-pair blending's reach. Made 2026-12-11 for OVERVIEW_experiment_A.md,
step 4; not in the report.

Question: when the second-nearest training example is far away, does nearest-pair blending leave the sample on its
own example (a copy), as a smoother with a width would?

Setting: two training points 2h apart. The smoother is simulator.Pair's formula at kappa = 0.5: with u the sample's
position along the line between the two points (-1 and +1 at the points) and delta = kappa * sigma / h, the denoiser
is the point at clip(u / (1 - delta), -1, 1). A start is the first point plus noise of size r0, and the flow is the
probability-flow equation dx/dsigma = (x - D)/sigma by Heun steps, from r0 down to 0.001.

No prediction was written before this check.

  .venv/bin/python experiments/multifeature/pair_reach_check.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("MULTIFEATURE_OUT", os.path.join(HERE, "out"))
KAPPA, N, DIM, STEPS = 0.5, 20000, 4, 400
CASES = ((10.0, 0.33), (10.0, 2.44), (100.0, 2.44))     # (half-gap h, onset r0)


def denoise(x, s, y1, y2, h):
    m, e = (y1 + y2) / 2, (y1 - y2) / 2
    u = ((x - m) * e).sum(1) / h ** 2
    lam = (1 + np.clip(u / max(1 - KAPPA * s / h, 1e-6), -1, 1)) / 2
    return lam[:, None] * y1 + (1 - lam[:, None]) * y2


def main():
    rng = np.random.default_rng(0)
    lines = ["Experiment A, two-point check of nearest-pair blending (kappa = 0.5). "
             f"{N} starts per row; a start is 'shifted' if it ends more than 0.02 from its own point.",
             "   half-gap  onset   shifted  mean shift  in onsets  largest shift  ended on the other point"]
    for h, r0 in CASES:
        y1, y2 = np.zeros(DIM), np.zeros(DIM)
        y2[0] = 2 * h
        x = y1 + r0 * rng.standard_normal((N, DIM))
        sig = np.geomspace(r0, 1e-3, STEPS)
        for a, b in zip(sig[:-1], sig[1:]):
            k1 = (x - denoise(x, a, y1, y2, h)) / a
            xe = x + (b - a) * k1
            x = x + (b - a) * (k1 + (xe - denoise(xe, b, y1, y2, h)) / b) / 2
        off = x[:, 0]
        sh = off > 0.02
        lines.append(f"   {h:<9.0f} {r0:<7} {sh.mean():<8.3f} {off[sh].mean():<11.2f} {off[sh].mean() / r0:<10.2f} "
                     f"{off.max():<14.2f} {np.mean(off > 2 * h - 0.02):.3f}")
    print("\n".join(lines))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "pair_reach_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
