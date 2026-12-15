"""Theorem 7: true window / law window c(K, q).  Usage: t7_ratio2.py K1 K2 ... --n=N --q=Q --seed=S --lo=1.0 --hi=1.12"""
import sys, math, time
import numpy as np
import simplex2 as sx

opt = dict(n=40000, q=0.5, seed=1000, lo=1.0, hi=1.12, grid=9)
Ks = []
for a in sys.argv[1:]:
    if a.startswith("--"):
        k, v = a[2:].split("="); opt[k] = float(v)
    else:
        Ks.append(int(a))
n = int(opt["n"]); q = opt["q"]
for K in Ks:
    t0 = time.time()
    sl = sx.law_s(K, q)
    s_true, se, sg, mean, sem = sx.true_crossing(K, q, n, seed=int(opt["seed"]) + K, s_lo=sl / opt["hi"], s_hi=sl / opt["lo"],
                                                 n_grid=int(opt["grid"]))
    ratio = sl / s_true
    se_ratio = ratio * se / s_true
    lk = math.log(K) if K > 1 else float("nan")
    print(f"K {K:6d} q {q}: s_law {sl:.4f} s_true {s_true:.4f} +- {se:.4f}  ratio {ratio:.4f} +- {se_ratio:.4f}  "
          f"(ratio-1)lnK {(ratio - 1) * lk:.3f} +- {se_ratio * lk:.3f}  "
          f"2/s {2 / s_true:.4f}   [{time.time() - t0:.0f}s, n={n}]", flush=True)
