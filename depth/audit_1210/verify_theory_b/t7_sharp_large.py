"""Theorem 7 Part 1 at very large K: E w0 at r = theta r_K, by the tail + Gaussian-bulk split of t7_large.py."""
import sys, math
import numpy as np
from scipy.special import ndtri, log_ndtr
import simplex2 as sx
th = np.array([0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0])
for lgK in (4, 6, 12, 20, 50, 100, 300):
    K = 10.0 ** lgK; lnK = math.log(K); NT = 1500.0; p_c = NT / K; c = -ndtri(p_c)
    rng = np.random.default_rng(4040 + lgK); n = 8000; Nmax = int(NT + 8 * math.sqrt(NT))
    out = []; worst = 0.0
    cnt = np.minimum(rng.binomial(int(K), p_c, size=n) if K < 9e18 else rng.poisson(NT, size=n), Nmax)
    acc = np.zeros(len(th))
    for st in range(0, n, 400):
        cn = cnt[st:st + 400]; m = len(cn)
        G = -ndtri(p_c * rng.random((m, Nmax))); mask = np.arange(Nmax)[None, :] < cn[:, None]; zb = rng.standard_normal(m)
        for i, t in enumerate(th):
            s = 2 * math.sqrt(lnK) / t; a = s / sx.SQ2
            ltail = np.log(np.maximum((np.exp(np.minimum(a * (G - c), 700)) * mask).sum(1), 1e-300))
            lm1 = a * a / 2 + log_ndtr(c - a) - log_ndtr(c) - a * c
            lm2 = 2 * a * a + log_ndtr(c - 2 * a) - log_ndtr(c) - 2 * a * c
            lmean = math.log(K) + lm1                                   # log of bulk mean / e^{ac}
            relsd = math.sqrt(max(math.exp(min(lm2 - 2 * lm1, 700)) - 1, 0) / K)
            worst = max(worst, relsd if lmean > np.median(ltail) - 5 else 0.0)
            lbulk = lmean + np.log(np.maximum(1 + relsd * zb, 1e-12))
            lnX = -a * a + a * c + np.logaddexp(ltail, lbulk)
            # E over G0 of 1/(1+exp(lnX + a G0)) = P(a G0 + Logistic < -lnX): direct grid integral per draw is costly for
            # many thetas, so use the table when |lnX| is moderate and the exact limits otherwise
            tab = sx.F_table(a, b_lo=-60 * max(a, 1), b_hi=60 * max(a, 1), nb=6001) if st == 0 else tabs[i]
            if st == 0:
                if i == 0: tabs = []
                tabs.append(tab)
            lim = 60 * max(a, 1) - 1e-6
            acc[i] += tab(np.clip(lnX, -lim, lim)).sum()
    print(f"K 1e{lgK}: " + "  ".join(f"theta {t:g}: {v:.4f}" for t, v in zip(th, acc / n)) + f"   (largest relevant bulk rel. sd {worst:.3f})", flush=True)
