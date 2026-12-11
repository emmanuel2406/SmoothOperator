"""Exact one-split terminal bridge mass (beta = 0.95, rho = 1e-3) of the box rule h = max(1 - lam sqrt v, 0) across onsets."""
import math, numpy as np
from scipy.special import ndtr
from common import flow2, invert_monotone
for lam in (0.25, 0.5, 1.0, 2.0):
    top = 1.0 / lam
    rs = [0.25 * top, 0.5 * top, 0.7 * top, 0.85 * top, 0.95 * top, top, 1.5 * top]
    row = []
    for r in rs:
        hf = lambda v: max(1.0 - lam * math.sqrt(v), 0.0)
        fun = lambda xs: flow2(xs, r * r, 1e-6, hf, rtol=1e-9, atol=1e-11)[0]
        q = invert_monotone(fun, 0.95, 0.0, 1 + 10 * r, 40, 4)
        row.append(float(ndtr((q - 1) / r) - ndtr((-q - 1) / r)))
    print(f"lam {lam}: onsets/top {[0.25,0.5,0.7,0.85,0.95,1.0,1.5]} -> {np.round(row, 4)}")
