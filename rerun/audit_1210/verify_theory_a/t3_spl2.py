"""Theorem 3, parts (2),(3): interpolation probability from ODE preimages; best onset numeric vs closed form."""
import math, time
import numpy as np
from scipy.special import ndtr
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from common import invert_monotone
t0 = time.time()
a = 1.0
def spl_end(z0, r0, kappa, tend=1e-12):
    def f(s, z):
        t = math.exp(s); b = 1 - kappa * math.sqrt(t) / a
        D = a * np.clip(z / a / b, -1, 1) if b > 0 else a * np.sign(z)
        return 0.5 * (z - D)
    sol = solve_ivp(f, (math.log(r0 * r0), math.log(tend)), np.atleast_1d(z0), method="RK45", rtol=1e-8, atol=1e-11)
    return sol.y[:, -1]
def I_formula(r0, kappa, tau):
    if kappa * r0 >= a: return 0.0
    return float(ndtr(-kappa * (1 - tau) - tau * a / r0) - ndtr(kappa * (1 - tau) - (2 - tau) * a / r0))
def I_plan(r0, kappa, tau):
    if kappa * r0 >= a: return 0.0
    return float(ndtr(-kappa - tau * (a / r0 - kappa)) - ndtr(-(2 - tau) * a / r0 + kappa * (1 - tau)))
def rstar(kappa, tau):
    q = math.log((2 - tau) / tau) / (1 - tau)
    return 2 * a / (kappa + math.sqrt(kappa ** 2 + 2 * q))
tau = 0.05
for kappa in (0.25, 0.5, 1.0, 2.0):
    for r0 in (0.3, rstar(kappa, tau), 0.9 * a / kappa if kappa >= 1 else 0.9, 1.2 * a / kappa):
        fun = lambda zs: spl_end(zs, r0, kappa)
        hi = invert_monotone(fun, (1 - tau) * a, -3, 3, 40, 4); lo = invert_monotone(fun, -(1 - tau) * a, -3, 3, 40, 4)
        num = float(ndtr((hi - a) / r0) - ndtr((lo - a) / r0))
        print(f"kappa {kappa} r0 {r0:.4f}: ODE preimage I = {num:.5f}  Thm3 {I_formula(r0, kappa, tau):.5f}  plan {I_plan(r0, kappa, tau):.5f}")
print("kappa tau | closed r0* | numeric argmax | I(r0*) | r0*/1.08")
for tau in (0.05, 0.01, 0.2, 0.5, 0.9, 0.99):
    for kappa in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        hi = a / kappa if kappa > 0 else 50.0
        rr = np.linspace(1e-4, hi, 4001); vals = np.array([I_formula(r, kappa, tau) for r in rr]); k = vals.argmax()
        res = minimize_scalar(lambda r: -I_formula(r, kappa, tau), bounds=(rr[max(k - 1, 0)], rr[min(k + 1, 4000)]), method="bounded", options={"xatol": 1e-13})
        rs = rstar(kappa, tau)
        d = np.diff(vals); d = d[np.abs(d) > 1e-15]; sc = int((np.sign(d[1:]) != np.sign(d[:-1])).sum())
        flag = "" if (abs(res.x - rs) < 1e-5 and sc == 1) else "  <-- CHECK"
        if tau == 0.05 or flag:
            print(f"{kappa} {tau} | {rs:.4f} | {res.x:.4f} | {I_formula(rs, kappa, tau):.4f} | {rs/1.08:.3f} | sign changes {sc}{flag}")
print("max |Thm3 - plan formula|:", max(abs(I_formula(r, k, t) - I_plan(r, k, t)) for r in np.linspace(0.05, 3, 60) for k in (0, 0.25, 0.5, 1, 2) for t in (0.01, 0.05, 0.3, 0.9)))
print("time", round(time.time() - t0, 1))
