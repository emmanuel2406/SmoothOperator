"""Theorem 8.  R_K(kappa) = 1 - E[Phi(sqrt2 kappa - G0)^K] by quadrature; effective K; direct geometric simulation."""
import math
import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import ndtr, log_ndtr

phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)

def R(K, kappa):
    f = lambda g: math.exp(K * log_ndtr(math.sqrt(2) * kappa - g)) * phi(g)
    return 1 - integrate.quad(f, -12, 12, limit=400, epsabs=1e-13, epsrel=1e-12)[0]

Ks = [1, 2, 4, 8, 16, 32, 64, 128, 256]
print("K        ", Ks)
print("R_K(0.5) ", [round(R(K, 0.5), 3) for K in Ks])
print("R_K(1)   ", [round(R(K, 1.0), 3) for K in Ks])
print("Phi(-0.5), Phi(-1):", ndtr(-0.5), ndtr(-1.0), " R_1:", R(1, 0.5), R(1, 1.0))
print("other kappa, K=1,10,100,1000,1e5:", {k: [round(R(K, k), 3) for K in (1, 10, 100, 1000, 100000)] for k in (0.1, 0.25, 2.0, 3.0)})

# effective K (real-valued) from the measured kappa = 0.5 share, then the kappa = 1 prediction
meas05 = [0.46, 0.67, 0.82, 0.90, 0.95, 0.97]
meas1 = [0.32, 0.51, 0.69, 0.78, 0.85, 0.87]
onsets = [0.35, 0.78, 1.32, 1.72, 2.24, 2.92]
for r0, m05, m1 in zip(onsets, meas05, meas1):
    ke = brentq(lambda K: R(K, 0.5) - m05, 1.0, 1e5)
    lo = brentq(lambda K: R(K, 0.5) - (m05 - 0.005), 1.0, 1e5); hi = brentq(lambda K: R(K, 0.5) - (m05 + 0.005), 1.0, 1e5)
    print(f"onset {r0}: share0.5 {m05} -> K_eff {ke:.1f} (rounding range {lo:.1f}..{hi:.1f}); pred kappa=1 {R(ke, 1.0):.3f} "
          f"(range {R(lo, 1.0):.3f}..{R(hi, 1.0):.3f}); measured {m1}; diff {R(ke, 1.0) - m1:+.3f}")

# direct simulation in real coordinates: simplex vertices y_j = (D/sqrt2) e_j in R^(K+1), x = y_0 + r0 z.
# find the two nearest images, gap coordinate from the nearer image, ramp iff kappa r0 < coordinate < D - kappa r0.
rng = np.random.default_rng(31)
for K, kappa, s in [(4, 0.5, 40.0), (16, 1.0, 40.0), (64, 0.5, 40.0), (16, 0.5, 6.0), (16, 0.5, 3.0), (64, 1.0, 4.0)]:
    n = 200_000; D = 1.0; r0 = D / s
    Y = np.eye(K + 1) * D / math.sqrt(2)
    cnt = 0; src_nearest = 0; done = 0
    while done < n:
        m = min(20000, n - done)
        X = Y[0][None, :] + r0 * rng.standard_normal((m, K + 1))
        d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(2)
        idx = np.argsort(d2, axis=1)[:, :2]
        a, b = idx[:, 0], idx[:, 1]
        e = (Y[b] - Y[a]) / D
        coord = ((X - Y[a]) * e).sum(1)           # distance from the nearer image along the gap
        cnt += int(((coord > kappa * r0) & (coord < D - kappa * r0)).sum())
        src_nearest += int((a == 0).sum()); done += m
    print(f"geometric sim K {K} kappa {kappa} D/r0 {s}: ramp share {cnt / n:.4f} +- {math.sqrt(cnt/n*(1-cnt/n)/n):.4f}; "
          f"formula R_K {R(K, kappa):.4f}; source nearest {src_nearest / n:.4f}")
