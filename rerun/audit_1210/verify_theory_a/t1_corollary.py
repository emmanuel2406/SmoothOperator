"""Referee test of Corollary 1.1: terminal bridge mass vs onset r and lambda, one split {-1,1}; and 4 atoms A=3."""
import math, time, sys
import numpy as np
from scipy.special import ndtr
from common import flow, flow2, invert_monotone
t0 = time.time()

def q_end2(r, lam, b, rho):
    hf = lambda v: max(1.0 - lam * math.sqrt(v), 0.0)
    fun = lambda xs: flow2(xs, r * r, rho * rho, hf, rtol=1e-9, atol=1e-11)[0]
    return invert_monotone(fun, b, 0.0, 1 + 10 * r, npts=40, passes=4)

def mass(lo, hi, mu, r):
    return float(ndtr((hi - mu) / r) - ndtr((lo - mu) / r))

rs = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9]
print("one split, rho=1e-3")
tab = {}
for lam in (0.0, 0.25, 0.5):
    for b in (0.5, 0.95):
        row = []
        for r in rs:
            q = q_end2(r, lam, b, 1e-3)
            row.append(mass(-q, q, 1.0, r))
        tab[(lam, b)] = row
        print(f"lam {lam} beta {b}:", np.round(row, 4), "monotone in r:", bool(np.all(np.diff(row) > -1e-9)), round(time.time() - t0, 1))
for b in (0.5, 0.95):
    a = np.array([tab[(l, b)] for l in (0.0, 0.25, 0.5)])
    print(f"beta {b} nonincreasing in lam:", bool(np.all(np.diff(a, axis=0) < 1e-9)))

bad = 0; n = 0
for rho in (1e-2, 0.2):
    for lam in (0.0, 0.3, 0.9):
        for b in (0.1, 0.5, 1.0, 1.5):
            rr = np.geomspace(max(rho * 1.05, 0.15), 3.0, 9)
            row = []
            for r in rr:
                q = q_end2(r, lam, b, rho)
                row.append(mass(-q, q, 1.0, r))
            n += 1
            if np.any(np.diff(row) < -1e-7):
                bad += 1; print("NON-MONOTONE", rho, lam, b, np.round(row, 5))
    print("rho", rho, "done", round(time.time() - t0, 1))
print(f"wide sweep: {n} sweeps, non-monotone {bad}")

four = np.array([-4.0, -2.0, 2.0, 4.0])
for r in (1.0, 1.4, 1.9):
    hf = lambda v: 1.0
    fun = lambda xs: flow(four, xs, r * r, 1e-6, hf, rtol=1e-9, atol=1e-11)[0]
    lo = invert_monotone(fun, 3 - 0.95, -4 - 10 * r, 4 + 10 * r, 40, 4)
    hi = invert_monotone(fun, 3 + 0.95, -4 - 10 * r, 4 + 10 * r, 40, 4)
    p_in = mass(lo, hi, 2.0, r); p_out = mass(lo, hi, 4.0, r)
    print(f"4 atoms A=3 lam=0 r={r}: preimage [{lo:.4f},{hi:.4f}] leaf 2: {p_in:.4f} leaf 4: {p_out:.4f} mean {(p_in+p_out)/2:.4f} min {min(p_in,p_out):.4f}")
print("time", round(time.time() - t0, 1))
