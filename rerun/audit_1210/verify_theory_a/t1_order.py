"""Referee test of Lemma 1 / Theorem 1 (pathwise order) with box, Gaussian and two-point kernels."""
import math, time
import numpy as np
from scipy.integrate import solve_ivp
from numpy.polynomial.hermite_e import hermegauss
t0 = time.time()
H = 1.0
gx, gw = hermegauss(120); gw = gw / gw.sum()

def lc(t):  # log cosh, stable
    t = np.abs(t); return t + np.log1p(np.exp(-2 * t)) - math.log(2)

def A_box(z, v, h):   # E[H tanh(H(z+U)/v)], U ~ U[-h,h]
    if h < 1e-9: return H * np.tanh(H * z / v)
    return v * (lc(H * (z + h) / v) - lc(H * (z - h) / v)) / (2 * h)
def A_gauss(z, v, s):
    return (H * np.tanh(H * (z[..., None] + s * gx) / v) * gw).sum(-1)
def A_two(z, v, h):
    return 0.5 * H * (np.tanh(H * (z + h) / v) + np.tanh(H * (z - h) / v))
KER = {"box": A_box, "gauss": A_gauss, "two": A_two}

# --- Lemma 1 on fields: larger width => smaller field on z>=0, for each kernel family
z = np.linspace(0, 8, 801)
worst = -1
for name, A in KER.items():
    for v in (0.01, 0.1, 0.5, 1.0, 3.0, 20.0):
        ws = np.concatenate([[0.0], np.geomspace(1e-3, 10, 60)])
        vals = np.array([A(z, v, w) for w in ws])
        worst = max(worst, np.diff(vals, axis=0).max())
        worst = max(worst, (vals - H * np.tanh(H * z / v)).max())
print("Lemma 1: largest violation of monotone-in-width / <= f(x):", worst)
# cross family with |Z2| >=_st |Z1|: two-point(+-h) dominates box(h)
worst = -1
for v in (0.01, 0.1, 0.5, 1.0, 3.0):
    for h in np.geomspace(1e-2, 5, 40):
        worst = max(worst, (A_two(z, v, h) - A_box(z, v, h)).max())
print("two-point(h) vs box(h): largest excess (should be <=0):", worst)

# --- Theorem 1 pathwise: random piecewise-constant schedules w1 <= w2
rng = np.random.default_rng(12345)
def run(A, x0, V0, V1, knots, w):
    def f(u, X):
        v = math.exp(u); k = np.searchsorted(knots, u)
        return -0.5 * (A(X, v, w[k]) - X)
    X = x0.copy(); edges = [math.log(V0)] + list(knots[::-1]) + [math.log(V1)]
    for a, b in zip(edges[:-1], edges[1:]):
        if a - b < 1e-12: continue
        mid = 0.5 * (a + b); k = np.searchsorted(knots, mid)
        g = lambda u, X, k=k: -0.5 * (A(X, math.exp(u), w[k]) - X)
        sol = solve_ivp(g, (a, b), X, method="DOP853", rtol=1e-10, atol=1e-12); assert sol.success
        X = sol.y[:, -1]
    return X
tot = 0; viol = 0; worstd = -np.inf; sidefail = 0
for trial in range(150):
    kind1, kind2 = [("box", "box"), ("gauss", "gauss"), ("two", "two"), ("box", "two")][trial % 4]
    V0 = 10 ** rng.uniform(-0.5, 2.0); V1 = 10 ** rng.uniform(-4, -1)
    knots = np.sort(rng.uniform(math.log(V1), math.log(V0), 4))
    w1 = rng.uniform(0, 1.5, 5) * (rng.random(5) > 0.2)   # some zero (exact) legs
    w2 = w1 + rng.uniform(0, 1.5, 5) * (rng.random(5) > 0.2)
    x0 = rng.normal(0, math.sqrt(V0) + 1, 60)
    e1 = run(KER[kind1], x0, V0, V1, knots, w1); e2 = run(KER[kind2], x0, V0, V1, knots, w2)
    d = np.abs(e2) - np.abs(e1)
    worstd = max(worstd, d.max()); viol += int((d > 1e-7).sum()); tot += len(x0)
    sidefail += int((np.sign(e1) != np.sign(e2)).sum())
print(f"Theorem 1 pathwise: {tot} pairs, violations(>1e-7) {viol}, max(|X2|-|X1|) {worstd:.3e}, side mismatches {sidefail}")

# --- necessity illustration: kernels ordered by variance but NOT stochastically (not a counterexample to Thm 1)
print("time", round(time.time() - t0, 1))
