"""Diagnosis only: the author's estimator (copied verbatim from theory_ext2_check.py, mean_share) run with its fixed
seed 1 and with other seeds, to see whether the gaps between the write-up's table and my values are seed noise."""
import math
import numpy as np
from scipy.special import logsumexp
SQ2 = math.sqrt(2)

def mean_share(s, K, n, seed=1):
    rng = np.random.default_rng(seed); tot = 0.0; done = 0
    while done < n:
        m = min(n - done, max(1, 4_000_000 // max(K, 1)))
        G0 = rng.standard_normal(m)
        if K == 1:
            L = (-s * s / 2 + s * G0)[:, None]
        else:
            L = -s * s / 2 + s * (G0[:, None] + rng.standard_normal((m, K), dtype=np.float32)) / SQ2
        lse = np.logaddexp(0.0, logsumexp(L, axis=1))
        tot += float(np.exp(-lse).sum()); done += m
    return tot / n

for K, th, n, mine in [(10, 1.0, 20000, 0.5889), (100, 1.0, 20000, 0.5751), (10, 0.8, 20000, 0.7682), (1000, 1.0, 20000, 0.5640)]:
    s = 2 * math.sqrt(math.log(K)) / th
    v = [mean_share(s, K, n, seed) for seed in range(1, 13)]
    print(f"K {K} theta {th}: seed 1 -> {v[0]:.4f}; seeds 2..12 -> mean {np.mean(v[1:]):.4f}, sd {np.std(v[1:], ddof=1):.4f}, "
          f"range {min(v[1:]):.4f}..{max(v[1:]):.4f}; my value {mine}")
# the crossing for K = 1, q = 0.625 (exact s = 1.13318): author's estimator at the exact crossing
v = [mean_share(1.13318, 1, 400000, seed) for seed in range(1, 9)]
print("K 1, s = 1.13318 (exact crossing of 0.625): seed 1 ->", round(v[0], 5), "; seeds 2..8 ->", np.round(v[1:], 5))
