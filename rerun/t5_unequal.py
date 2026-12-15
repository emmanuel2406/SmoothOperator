"""T5: one onset for two gap sizes a and rho*a, from the T1 closed form (tau = 0.05).
I(r0; a, kappa) = Phi(-kappa - tau(a/r0 - kappa)) - Phi(-(2 - tau)a/r0 + kappa(1 - tau)) for kappa r0 < a, else 0.
Per-gap onset: r0* = 2a / (kappa + sqrt(kappa^2 + 2 Lambda)). Shared onset: maximise the mean of the two rates."""
import json, math, os
import numpy as np
from scipy.stats import norm

TAU = 0.05; LAM = math.log((2 - TAU) / TAU) / (1 - TAU)


def I(r0, a, k):
    r0 = np.asarray(r0, float)
    v = norm.cdf(-k - TAU * (a / r0 - k)) - norm.cdf(-(2 - TAU) * a / r0 + k * (1 - TAU))
    return np.where(k * r0 < a, v, 0.0)


rs = np.geomspace(1e-3, 50, 20000); out = []
for k in (0.25, 0.5, 1.0):
    star = 2 / (k + math.sqrt(k * k + 2 * LAM)); Imax = float(I(star, 1.0, k))
    half = rs[I(rs, 1.0, k) >= Imax / 2]
    for rho in (1, 2, 4, 8, 16):
        mean = 0.5 * (I(rs, 1.0, k) + I(rs, rho, k)); j = int(np.argmax(mean))
        out.append(dict(kappa=k, rho=rho, r_star_tight=star, r_star_wide=rho * star, I_per_gap=Imax, r_shared=float(rs[j]),
                        I_shared=float(mean[j]), I_tight=float(I(rs[j], 1.0, k)), I_wide=float(I(rs[j], rho, k)),
                        retained=float(mean[j] / Imax), half_width=float(half[-1] / half[0])))
print("kappa rho  r*_tight r*_wide  r_shared  I_per_gap  I_shared (tight, wide)  retained  half-max width")
for o in out:
    print(f"{o['kappa']:5.2f} {o['rho']:3d}  {o['r_star_tight']:6.2f} {o['r_star_wide']:7.2f}  {o['r_shared']:7.2f}  {o['I_per_gap']:8.3f}  "
          f"{o['I_shared']:6.3f} ({o['I_tight']:.3f}, {o['I_wide']:.3f})  {o['retained']:7.2f}  {o['half_width']:6.2f}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "t5_unequal.json"), "w"), indent=1)
