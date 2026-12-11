"""Proposition 11.  T(kappa) = int_{-2k}^0 e^{U(y)} int_y^inf e^{-U(w)} dw dy for
U = v^2/2 (v >= -k), U = k^2 - (v + 2k)^2/2 (v < -k).  Inner integral in closed form where possible, outer by quad.
Second, independent route: solve T'' - U' T' = -1 with T(-2k) = 0 and e^{-U} T' -> 0 at +inf by integrating
g = e^{-U} T' (g' = -e^{-U}) on a fine grid.  Third: Euler-Maruyama first-passage simulation (optional arg 'sim')."""
import math, sys
import numpy as np
from scipy import integrate
from scipy.special import ndtr, erfi

SQ2PI = math.sqrt(2 * math.pi)

def T_quad(k):
    U = lambda v: v * v / 2 if v >= -k else k * k - (v + 2 * k) ** 2 / 2
    def inner(y):
        if y >= -k:
            return SQ2PI * ndtr(-y)
        # int_y^{-k} exp(-k^2 + (w + 2k)^2/2) dw + sqrt(2pi) Phi(k);  int exp(x^2/2) dx = sqrt(pi/2) erfi(x/sqrt2)
        part = math.exp(-k * k) * math.sqrt(math.pi / 2) * (erfi(k / math.sqrt(2)) - erfi((y + 2 * k) / math.sqrt(2)))
        return part + SQ2PI * ndtr(k)
    return integrate.quad(lambda y: math.exp(U(y)) * inner(y), -2 * k, 0, points=[-k], limit=400, epsabs=1e-13, epsrel=1e-12)[0]

def T_grid(k, n=400_001, top=12.0):
    v = np.linspace(-2 * k, top, n); dv = v[1] - v[0]
    U = np.where(v >= -k, v * v / 2, k * k - (v + 2 * k) ** 2 / 2)
    e = np.exp(-U)
    # g(y) = int_y^inf e^{-U}: cumulative trapezoid from the top
    g = np.concatenate([np.cumsum(((e[1:] + e[:-1]) / 2 * dv)[::-1])[::-1], [0.0]]) + SQ2PI * ndtr(-top)
    Tp = np.exp(U) * g
    i0 = int(round(2 * k / dv))
    return float(np.trapz(Tp[: i0 + 1], v[: i0 + 1]))

I20 = {0.25: 0.372, 0.5: 0.272, 1.0: 0.116, 2.0: 0.011}
I05 = {0.25: 0.558, 0.5: 0.419, 1.0: 0.191, 2.0: 0.018}
meas = {0.25: 0.134, 0.5: 0.106, 1.0: 0.054, 2.0: 0.005}
for k in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
    T = T_quad(k); Tg = T_grid(k)
    rate = 1 / (2 * T); kr = math.exp(-k * k) / (2 * math.pi)
    line = f"kappa {k}: T {T:.6f} (grid route {Tg:.6f}); 1/(2T) {rate:.5f}; Kramers {kr:.5f}; exact/Kramers {rate / kr:.4f}; T/(pi e^k^2) {T / (math.pi * math.exp(k * k)):.4f}"
    if k in I20:
        fall20 = (1 - I20[k]) * (1 - 4 ** (-rate)) / math.log(4)
        fall05 = (1 - I05[k]) * (1 - 4 ** (-rate)) / math.log(4)
        line += (f"; predicted fall with I at 0.2a {fall20:.4f}, with I at 0.05a {fall05:.4f}; measured {meas[k]} "
                 f"[(I05 - I20)/ln4 = {(I05[k] - I20[k]) / math.log(4):.4f}]")
    print(line, flush=True)
# probability that a particle at the top goes to -inf before returning to 0 (scale function)
for k in (0.25, 0.5, 1.0, 2.0):
    right = integrate.quad(lambda y: math.exp(y * y / 2 if y >= -k else k * k - (y + 2 * k) ** 2 / 2), -2 * k, 0, points=[-k])[0]
    left = math.exp(k * k) * math.sqrt(math.pi / 2)
    print(f"kappa {k}: P(run off to -inf before returning to 0 | at the top) = {right / (right + left):.4f}")

if len(sys.argv) > 1 and sys.argv[1] == "sim":
    rng = np.random.default_rng(1234)
    for k in (0.5, 1.0):
        res = []
        for dt in (4e-3, 1e-3):
            n = 20_000
            v = np.zeros(n); t = np.zeros(n); alive = np.ones(n, dtype=bool)
            sd = math.sqrt(2 * dt)
            steps = 0
            while alive.any() and steps < 2_000_000:
                idx = np.nonzero(alive)[0]
                x = v[idx]
                drift = np.where(x >= -k, -x, x + 2 * k)
                x = x + drift * dt + sd * rng.standard_normal(len(idx))
                v[idx] = x; t[idx] += dt
                alive[idx[x <= -2 * k]] = False
                steps += 1
            res.append((dt, t.mean(), t.std() / math.sqrt(n)))
        (d1, t1, e1), (d2, t2, e2) = res
        # discrete monitoring bias is O(sqrt(dt)): Richardson in sqrt(dt)
        r = math.sqrt(d1 / d2)
        ext = (r * t2 - t1) / (r - 1)
        print(f"kappa {k}: simulated mean first-passage time dt {d1}: {t1:.4f}+-{e1:.4f}; dt {d2}: {t2:.4f}+-{e2:.4f}; "
              f"extrapolated to dt=0: {ext:.4f} +- {math.hypot(r * e2, e1) / (r - 1):.4f}; formula {T_quad(k):.4f}", flush=True)
