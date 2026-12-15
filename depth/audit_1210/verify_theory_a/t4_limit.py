"""Referee computation of the Theorem 4 limit objects (own code). Two atoms {-1,1}, h = 1."""
import math, time, sys
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
from common import flow2
t0 = time.time()
AL, BE, BG, RHO = 0.30, 0.95, 0.97, 0.01
one = lambda v: 1.0
G = lambda x, c: 0.5 * ndtr((x + 1) / c) + 0.5 * ndtr((x - 1) / c)
g = lambda x, c: 0.5 * (np.exp(-(x + 1) ** 2 / (2 * c * c)) + np.exp(-(x - 1) ** 2 / (2 * c * c))) / (c * math.sqrt(2 * math.pi))
F = lambda y: G(y, 1.0); f = lambda y: g(y, 1.0)
Ginv = lambda w, c: brentq(lambda x: G(x, c) - w, -1 - 40 * c, 1 + 40 * c, xtol=1e-14, rtol=1e-15)
Finv = lambda w: brentq(lambda y: F(y) - w, -40, 40, xtol=1e-15, rtol=1e-15)
B = lambda x, c: flow2(np.atleast_1d(x), c * c, 1.0, one, rtol=1e-12, atol=1e-14)[0]
Binv = lambda y, c: flow2(np.atleast_1d(y), 1.0, c * c, one, rtol=1e-12, atol=1e-14)[0]
def S(w, c): return 2 * (1 - F(B(Ginv(w, c), c)[0]))
def phi_inv(y_next, c):       # y at this level whose (reflected) next-level checkpoint is y_next
    w_next = G(Binv(y_next, c)[0], c)
    return Finv(1 - w_next / 2)

for c in (1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0):
    xa, xb = Binv(AL, c)[0], Binv(BE, c)[0]
    J = (G(xa, c), G(xb, c))
    # round trip check of the backward integration
    rt = abs(B(xa, c)[0] - AL) + abs(B(xb, c)[0] - BE)
    # final continuation from [AL, BE] at v=1 down to RHO^2: sup |z|
    y0 = np.linspace(AL, BE, 41); _, traj, _ = flow2(y0, 1.0, RHO ** 2, one, n_eval=300)
    fin_ok = bool(np.abs(traj).max() <= BE + 1e-12)
    # survival intervals in y: I_1 = [AL, BE]; I_{k+1} = [AL,BE] ∩ phi^{-1}(I_k), phi decreasing
    lo, hi = AL, BE; P = []
    for n in range(1, 9):
        P.append(G(Binv(hi, c)[0], c) - G(Binv(lo, c)[0], c))
        nlo, nhi = phi_inv(hi, c), phi_inv(lo, c)
        lo, hi = max(AL, nlo), min(BE, nhi)
        if hi <= lo: P += [0.0] * (8 - n); break
    # fixed point of S and slope
    ws = brentq(lambda w: S(w, c) - w, 0.55, 0.8, xtol=1e-14)
    e = 1e-5; slope = (S(ws + e, c) - S(ws - e, c)) / (2 * e)
    xs = Ginv(ws, c); ys = B(xs, c)[0]; dB = (B(xs + 1e-5, c)[0] - B(xs - 1e-5, c)[0]) / 2e-5
    lam_formula = 2 * f(ys) * dB / g(xs, c)
    wgrid = np.linspace(J[0], J[1], 41); Sg = np.array([S(w, c) for w in wgrid]); dS = np.abs(np.gradient(Sg, wgrid))
    SJ = (S(J[1], c), S(J[0], c))
    print(f"c {c:5.1f} | J [{J[0]:.4f},{J[1]:.4f}] S(J) [{SJ[0]:.4f},{SJ[1]:.4f}] J in S(J): {SJ[0] <= J[0] and J[1] <= SJ[1]} | fin stays: {fin_ok} | roundtrip err {rt:.1e}")
    print(f"        P1..P4 {np.round(P[:4], 5)}  P1/P2 {P[0]/P[1]:.4f} P2/P3 {P[1]/P[2]:.4f} P7/P8 {P[6]/P[7]:.5f}")
    print(f"        w* {ws:.4f} x* {xs:.4f} y* {ys:.4f} | |S'(w*)| {abs(slope):.4f} formula {lam_formula:.4f} distortion {lam_formula/2:.4f} | |S'| on J in [{dS.min():.3f},{dS.max():.3f}] | t {time.time()-t0:.0f}s")
# exact-flow analogue (binary shift): B exact => F(B(x)) = G(x)
Jx = (F(AL), F(BE)); print("exact flow: J =", np.round(Jx, 4), " S(J) =", np.round((2 * (1 - Jx[1]), 2 * (1 - Jx[0])), 4), " fixed point 2/3")
