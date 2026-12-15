"""Referee: the report's Section 8.1 certificate with its anchors; smallest m per c; p0 and Lambda."""
import math
import numpy as np
from scipy.special import ndtr as Phi
al, be, bg, T, B, N = 0.30, 0.95, 0.97, 1.20, 1.00, 0.15
def Cfun(M, c):
    q = math.exp(-4 * M * M / (c * c)); return M * (2 - q) / (1 - q) ** 2 + 1 / (1 - q)
def J1(M, c, R, kap):
    D = 2 * M * (M - R - kap - 1)
    if D <= 0: return float("inf")
    return 2 * Cfun(M, c) * c * c / D * math.exp(-D / (c * c))
def dF(M, c, R): return 2 * sum(Phi(-(2 * j * M - R - 1) / c) for j in range(1, 200))
def cert(c, m):
    M = m - 1
    qL = lambda t: Phi(t + 1 - 2 / m) + Phi(t - 1) - 1
    qU = lambda t: Phi(t + 1) + Phi(t - 1 + 2 / m) - 1
    DF = 2 * dF(M, 1, be) + dF(M, c, c * T)
    J = J1(M, c, c * T + 1, 1); Jf = J1(M, 1, bg, 1)
    ch = {"m>c": m > c, "bg": bg < 1 - 2 / m, "M>cT+3": M > c * T + 3,
          "33": qL(al) > Phi(-T + 1 / c) + DF, "34": qU(al) < Phi(-B - 1 / c) - DF,
          "35": qL(be) > Phi(-N + 1 / c) + DF, "36": qU(be) < 0.5 - DF,
          "37": J < min(1, B - be, al - math.exp(0.5) * N, T - be), "38": Jf < bg - be}
    e = (T + 1 / c) ** 2 / 2 + (1 - c ** -2) / 2
    Dden = 1 + 2 * sum(math.exp(-(2 * j * M - be - 1) ** 2 / 2) for j in range(1, 50))
    Jc = J if J < 50 else 50
    return all(ch.values()), ch, (be - al) / math.sqrt(2 * math.pi) * math.exp(-e - Jc), 2 * Dden * math.exp(e + Jc)
ok, ch, p0, Lam = cert(100, 1000); print("c=100 m=1000:", ok, "p0", round(p0, 4), "Lambda", round(Lam, 3))
best = None
for c in [10, 15, 20, 25, 27, 28, 29, 30, 32, 35, 40, 50, 60, 80, 100]:
    mm = None
    for m in range(3, 3000):
        if cert(c, m)[0]: mm = m; break
    if mm is None:
        ok, ch, _, _ = cert(c, 2999); print(f"c {c}: no m < 3000; failing at m=2999: {[k for k, v in ch.items() if not v]}")
    else:
        ok, ch, p0, Lam = cert(c, mm); okp, chp, _, _ = cert(c, mm - 1)
        print(f"c {c}: smallest certified m = {mm}  (p0 {p0:.4f}, Lambda {Lam:.3f}); at m-1 failing: {[k for k, v in chp.items() if not v]}")
        if best is None or mm < best[1]: best = (c, mm)
# finer search over c for the global minimum m
bm = (None, 10 ** 9)
for c in np.arange(20, 60, 0.25):
    for m in range(40, 400):
        if cert(c, m)[0]:
            if m < bm[1]: bm = (c, m)
            break
print("global smallest certified m over c in [20,60):", bm, " smallest c with any certified m<3000:", min(c for c in np.arange(20, 40, 0.1) if any(cert(c, m)[0] for m in (500, 2999))))
