import math, sys, time, numpy as np
from scipy.integrate import solve_ivp
A, rho, delta = 1.5, 1e-3, 0.05
mus = np.array([-A - 1, -A + 1, A - 1, A + 1])
def f(u, X):
    v = math.exp(u); h = 1.0
    d1 = (X + h)[:, None] - mus; d0 = (X - h)[:, None] - mus
    e1 = -d1 * d1 / (2 * v); e0 = -d0 * d0 / (2 * v); m1 = e1.max(1); m0 = e0.max(1)
    return -0.5 * v * ((m1 + np.log(np.exp(e1 - m1[:, None]).sum(1))) - (m0 + np.log(np.exp(e0 - m0[:, None]).sum(1)))) / (2 * h)
zg = np.linspace(-5, 5, 801); w = np.exp(-zg ** 2 / 2); w /= w.sum()
t0 = time.time()
for r in (0.15, 0.857, 2.5):
    out = []
    for leaf in (A - 1, A + 1):
        sol = solve_ivp(f, (math.log(r * r), math.log(rho * rho)), leaf + r * zg, method="RK45", rtol=1e-6, atol=1e-9, first_step=1e-3)
        end = sol.y[:, -1]
        dist = np.maximum(0, np.maximum((A - 1) - end, end - (A + 1)))
        out.append(float((w * (dist > delta)).sum()))
    print(f"A/H 1.5 lam 0 r {r}: L inner {out[0]:.4f} outer {out[1]:.4f} mean {(out[0]+out[1])/2:.4f}  t {time.time()-t0:.0f}s", flush=True)
