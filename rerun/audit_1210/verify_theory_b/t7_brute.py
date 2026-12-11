"""Plain Monte Carlo of E w0 (no G0 integration) as a cross-check of simplex.py.  Usage: t7_brute.py K s n seed"""
import sys, math
import numpy as np
K = int(sys.argv[1]); s = float(sys.argv[2]); n = int(sys.argv[3]); seed = int(sys.argv[4])
rng = np.random.default_rng(seed)
tot = 0.0; tot2 = 0.0; done = 0
chunk = max(1, 2_000_000 // K)
while done < n:
    m = min(chunk, n - done)
    G0 = rng.standard_normal(m); G = rng.standard_normal((m, K))
    L = -s * s / 2 + s * (G0[:, None] + G) / math.sqrt(2)
    mx = np.maximum(L.max(1), 0.0)
    lse = mx + np.log(np.exp(-mx) + np.exp(L - mx[:, None]).sum(1))
    w0 = np.exp(-lse)
    tot += w0.sum(); tot2 += (w0 ** 2).sum(); done += m
mean = tot / n; sd = math.sqrt(tot2 / n - mean ** 2)
print(f"K {K} s {s}: E w0 = {mean:.5f} +- {sd / math.sqrt(n):.5f}  (n={n})")
