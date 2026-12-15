"""Theorem 7 table: E w0 at r/r_K = theta.  Usage: t7_sharp.py K n [theta...]"""
import sys, math, time
import numpy as np
import simplex2 as sx
K = int(sys.argv[1]); n = int(sys.argv[2])
th = np.array([float(x) for x in sys.argv[3:]] or [0.8, 0.9, 1.0, 1.1, 1.25])
s = 2 * math.sqrt(math.log(K)) / th          # r = theta r_K  <=>  s = 2 sqrt(ln K) / theta
order = np.argsort(s)
t0 = time.time()
res = sx.ew0_curve(K, s[order], n, seed=4242 + K)
mean = np.empty(len(th)); sem = np.empty(len(th))
mean[order] = res.mean(0); sem[order] = res.std(0, ddof=1) / math.sqrt(res.shape[0])
print(f"K {K:6d}: " + "  ".join(f"theta {t:g}: {m:.4f}+-{e:.4f}" for t, m, e in zip(th, mean, sem)) + f"   [{time.time()-t0:.0f}s n={n}]", flush=True)
