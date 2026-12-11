import math, numpy as np
from scipy.special import ndtr as Phi
al, be, bg, T, B, N = 0.30, 0.95, 0.97, 1.20, 1.00, 0.15
def cert(c, m, variant):
    M = m - 1
    def Cfun(M, c):
        q = math.exp(-4 * M * M / (c * c))
        return (M * (2 - q) if variant == "2M" else (M * M - q)) / (1 - q) ** 2 + 1 / (1 - q)
    def J1(M, c, R, kap):
        D = 2 * M * (M - R - kap - 1)
        return float("inf") if D <= 0 else 2 * Cfun(M, c) * c * c / D * math.exp(-D / (c * c))
    dF = lambda M, c, R: 2 * sum(Phi(-(2 * j * M - R - 1) / c) for j in range(1, 200))
    qL = lambda t: Phi(t + 1 - 2 / m) + Phi(t - 1) - 1
    qU = lambda t: Phi(t + 1) + Phi(t - 1 + 2 / m) - 1
    DF = 2 * dF(M, 1, be) + dF(M, c, c * T)
    J = J1(M, c, c * T + 1, 1); Jf = J1(M, 1, bg, 1)
    return all([m > c, bg < 1 - 2 / m, M > c * T + 3, qL(al) > Phi(-T + 1 / c) + DF, qU(al) < Phi(-B - 1 / c) - DF,
                qL(be) > Phi(-N + 1 / c) + DF, qU(be) < 0.5 - DF, J < min(1, B - be, al - math.exp(0.5) * N, T - be), Jf < bg - be])
for variant in ("2M", "M^2"):
    bm = (None, 10 ** 9); cmin = None
    for c in np.arange(27, 60, 0.25):
        for m in range(40, 600):
            if cert(c, m, variant):
                if cmin is None: cmin = c
                if m < bm[1]: bm = (c, m)
                break
    row = {c: next((m for m in range(40, 3000) if cert(c, m, variant)), None) for c in (29, 30, 33, 100)}
    print(variant, "global min m:", bm, "smallest c on grid with m<600:", cmin, "min m at c=29,30,33,100:", row)
