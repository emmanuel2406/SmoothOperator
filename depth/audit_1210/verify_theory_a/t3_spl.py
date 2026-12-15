"""Referee test of Theorem 3: direct ODE of the report's Thm 11.1 S-PL field, onset draw a + r0 Z."""
import math, time
import numpy as np
from scipy.special import ndtr
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
t0 = time.time()
a = 1.0

def spl_end(z0, r0, kappa, tend=1e-10):
    """dx/dt = (x - D_t(x))/(2t), D = a*clip(u/b(t),-1,1), u = z/a, b(t) = 1 - kappa sqrt(t)/a. Integrate in s = ln t.
    If b(t) <= 0 the denoiser is the nearer atom (convention of RESULTS_plan T1)."""
    def f(s, z):
        t = math.exp(s); b = 1 - kappa * math.sqrt(t) / a
        if b > 0:
            D = a * np.clip(z / a / b, -1, 1)
        else:
            D = a * np.sign(z)
        return 0.5 * (z - D)        # dz/ds = t dz/dt
    sol = solve_ivp(f, (math.log(r0 * r0), math.log(tend)), np.atleast_1d(z0), method="RK45", rtol=1e-9, atol=1e-12, max_step=0.05)
    return sol.y[:, -1]

def I_formula(r0, kappa, tau):
    if kappa * r0 >= a: return 0.0
    return float(ndtr(-kappa * (1 - tau) - tau * a / r0) - ndtr(kappa * (1 - tau) - (2 - tau) * a / r0))
def I_plan(r0, kappa, tau):     # RESULTS_plan.md line 146
    if kappa * r0 >= a: return 0.0
    return float(ndtr(-kappa - tau * (a / r0 - kappa)) - ndtr(-(2 - tau) * a / r0 + kappa * (1 - tau)))
def rstar(kappa, tau):
    q = math.log((2 - tau) / tau) / (1 - tau)
    return 2 * a / (kappa + math.sqrt(kappa ** 2 + 2 * q))

# (1) end-point map of the ODE vs a z0/(a - kappa r0)
for kappa, r0 in ((0.5, 0.6), (1.0, 0.5), (2.0, 0.3), (0.25, 1.5), (0.0, 0.7), (1.0, 1.2), (2.0, 0.6)):
    z0 = np.linspace(-2.5, 2.5, 501)
    end = spl_end(z0, r0, kappa)
    w = a - kappa * r0
    pred = a * np.clip(z0 / w, -1, 1) if w > 0 else a * np.sign(z0)
    print(f"kappa {kappa} r0 {r0}: max |ODE end - predicted| = {np.abs(end - pred).max():.2e}")

# (2) interpolation probability by quadrature over the onset Gaussian using the ODE end points
tau = 0.05
zg = np.linspace(-9, 9, 36001)
for kappa in (0.25, 0.5, 1.0, 2.0):
    for r0 in (0.3, rstar(kappa, tau), 0.9):
        z0 = a + r0 * zg
        end = spl_end(z0, r0, kappa)
        interp = (np.abs(end - a) > tau * a) & (np.abs(end + a) > tau * a)
        w = np.exp(-zg ** 2 / 2); num = float((w * interp).sum() / w.sum())
        print(f"kappa {kappa} r0 {r0:.4f}: ODE quadrature I = {num:.4f}  Thm3 formula {I_formula(r0, kappa, tau):.4f}  plan formula {I_plan(r0, kappa, tau):.4f}")

# (3) best onset: numeric argmax of formula vs closed form, many (kappa, tau) incl. edge cases
print("kappa tau | closed r0* | numeric argmax | I(r0*) | r0*/1.08")
for tau in (0.05, 0.01, 0.2, 0.5, 0.9, 0.99):
    for kappa in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        hi = a / kappa if kappa > 0 else 50.0
        res = minimize_scalar(lambda r: -I_formula(r, kappa, tau), bounds=(1e-4, hi), method="bounded", options={"xatol": 1e-13})
        rs = rstar(kappa, tau)
        rr = np.linspace(1e-3, hi, 40001); vals = np.array([I_formula(r, kappa, tau) for r in rr[::40]])
        flag = "" if abs(res.x - rs) < 1e-5 else "  <-- MISMATCH"
        if tau == 0.05 or flag:
            print(f"{kappa} {tau} | {rs:.4f} | {res.x:.4f} | {I_formula(rs, kappa, tau):.4f} | {rs/1.08:.3f}{flag}")
print("max |Thm3 formula - plan formula| on a grid:", max(abs(I_formula(r, k, t) - I_plan(r, k, t)) for r in np.linspace(0.05, 3, 60) for k in (0, 0.25, 0.5, 1, 2) for t in (0.01, 0.05, 0.3, 0.9)))
print("time", round(time.time() - t0, 1))
