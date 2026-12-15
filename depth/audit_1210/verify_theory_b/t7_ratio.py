"""Theorem 7: true window / law window at q = 1/2 for a list of K.  Usage: t7_ratio.py K1 K2 ... [--n N]"""
import sys, math, time
import numpy as np
import simplex as sx

args = [a for a in sys.argv[1:] if not a.startswith("--")]
n = 40000
q = 0.5
SEED = 1000
for a in sys.argv[1:]:
    if a.startswith("--n="):
        n = int(a[4:])
    if a.startswith("--seed="):
        SEED = int(a[7:])
    if a.startswith("--q="):
        q = float(a[4:])
for K in map(int, args):
    t0 = time.time()
    sl = sx.law_s(K, q)
    # true window is above the law's, so s_true below s_law: bracket ratio in [0.90, 1.20]
    s_true, se, sg, mean, sem = sx.true_crossing(K, q, n, seed=SEED + K, s_lo=sl / 1.12, s_hi=sl / 0.98, n_grid=15)
    ratio = sl / s_true
    se_ratio = ratio * se / s_true
    print(f"K {K:6d} q {q}: s_law {sl:.4f} s_true {s_true:.4f} +- {se:.4f}  ratio {ratio:.4f} +- {se_ratio:.4f}  "
          f"(ratio-1)lnK {(ratio - 1) * math.log(K):.3f} +- {se_ratio * math.log(K):.3f}  "
          f"fine window/half-gap 2/s {2 / s_true:.4f}   [{time.time() - t0:.0f}s, n={n}]", flush=True)
