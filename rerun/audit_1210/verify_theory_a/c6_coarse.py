"""Referee exploration of Conjecture 6: coarse loss (3) vs onset, four atoms +-A +-1, box rule h = max(1 - lam sqrt v, 0)."""
import math, time, sys
import numpy as np
from scipy.special import ndtr
from scipy.integrate import solve_ivp
t0 = time.time()
rho = 1e-3; delta = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

def make_field(mus, lam):
    def lp(x, v):
        d = x[:, None] - mus; e = -d * d / (2 * v); mx = e.max(1)
        return mx + np.log(np.exp(e - mx[:, None]).sum(1))
    def pm(x, v):
        d = x[:, None] - mus; e = -d * d / (2 * v); e -= e.max(1)[:, None]; w = np.exp(e)
        return (w * mus).sum(1) / w.sum(1)
    def f(u, X):
        v = math.exp(u); h = max(1.0 - lam * math.sqrt(v), 0.0)
        if h < 1e-6: return -0.5 * (pm(X, v) - X)
        return -0.5 * v * (lp(X + h, v) - lp(X - h, v)) / (2 * h)
    return f
def endmap(f, xs, r):
    span = math.log(r * r) - math.log(rho * rho)
    sol = solve_ivp(f, (math.log(r * r), math.log(rho * rho)), xs, method="DOP853", rtol=1e-9, atol=1e-12, first_step=min(1e-2, 0.1 * span), max_step=0.25)
    assert sol.success; return sol.y[:, -1]
def preimage(f, r, target, lo, hi, n=48, passes=3):
    for _ in range(passes):
        xs = np.linspace(lo, hi, n); ys = endmap(f, xs, r); k = np.searchsorted(ys, target)
        if k == 0: return lo
        if k >= n: return hi
        lo, hi, ylo, yhi = xs[k - 1], xs[k], ys[k - 1], ys[k]
    return lo + (target - ylo) * (hi - lo) / (yhi - ylo)

As = [float(a) for a in sys.argv[1].split(",")]; lams = [float(a) for a in sys.argv[2].split(",")]
for A in As:
    mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
    for lam in lams:
        f = make_field(mus, lam)
        rr = np.geomspace(0.15, 20.0, 15) if lam == 0 else np.geomspace(0.15, 0.98 / lam, 13)
        rows = []
        for r in rr:
            lo = preimage(f, r, A - 1 - delta, -A - 1 - 12 * r, A + 1 + 12 * r)
            hi = preimage(f, r, A + 1 + delta, -A - 1 - 12 * r, A + 1 + 12 * r)
            Lin = 1 - (ndtr((hi - (A - 1)) / r) - ndtr((lo - (A - 1)) / r))
            Lout = 1 - (ndtr((hi - (A + 1)) / r) - ndtr((lo - (A + 1)) / r))
            rows.append((r, Lin, Lout, 0.5 * (Lin + Lout), max(Lin, Lout)))
        rows = np.array(rows)
        msg = []
        for j, name in ((1, "inner leaf"), (2, "outer leaf"), (3, "mean"), (4, "worst leaf")):
            d = np.diff(rows[:, j]); k = d.argmin()
            if d[k] < -1e-7: msg.append(f"{name}: drop {d[k]:.2e} between r={rows[k,0]:.3f} ({rows[k,j]:.5f}) and r={rows[k+1,0]:.3f} ({rows[k+1,j]:.5f})")
        print(f"A/H {A} lam {lam}: mean L over r grid: {np.array2string(rows[:, 3], precision=4, max_line_width=200)}")
        print("    ", "MONOTONE (inner, outer, mean, worst)" if not msg else "NON-MONOTONE -> " + "; ".join(msg), f"| t {time.time()-t0:.0f}s", flush=True)
