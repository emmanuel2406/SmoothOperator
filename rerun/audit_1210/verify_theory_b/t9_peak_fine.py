"""Sharper peak location for chosen K (Rao-Blackwellised, 2e6 draws, 20 batches)."""
import sys, math
import numpy as np
from t9 import top_two, I_cond
tau = 0.05
fw = {63: 0.5261, 127: 0.4819, 1023: 0.3960, 5999: 0.3505}
for K in [int(k) for k in sys.argv[1].split(",")]:
    rng = np.random.default_rng(8080 + K)
    n, nb = 2_000_000, 20
    M1, M2 = top_two(K, n, rng)
    for kappa, (lo, hi) in ((0.5, (0.42, 0.62)), (1.0, (0.40, 0.52))):
        x = np.linspace(lo, hi, 61)
        cur = np.zeros((nb, len(x)))
        for i, xi in enumerate(x):
            cur[:, i] = I_cond(M1, M2, kappa, tau, xi).reshape(nb, -1).mean(1)
        tot = cur.mean(0)
        # quadratic fit near the top for a stable argmax; jackknife over batches for its error
        def peak(y):
            c = np.polyfit(x, y, 4); xx = np.linspace(lo, hi, 4001); return xx[np.polyval(c, xx).argmax()]
        p = peak(tot)
        jk = np.array([peak((tot * nb - cur[b]) / (nb - 1)) for b in range(nb)])
        se = math.sqrt((nb - 1) / nb * ((jk - jk.mean()) ** 2).sum())
        print(f"K {K} kappa {kappa}: peak {p:.4f} +- {se:.4f} h = {p / fw[K]:.3f} +- {se / fw[K]:.3f} fine windows; I max {tot.max():.4f}; "
              f"I at grid ends {tot[0]:.4f} {tot[-1]:.4f}", flush=True)
