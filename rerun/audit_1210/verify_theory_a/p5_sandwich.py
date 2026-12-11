"""Referee test of Proposition 5 on one split {-1,1}, box rule h = 1 - lam sqrt(v), rho = 1e-3 (own code)."""
import math, time
import numpy as np
from scipy.special import ndtr
from common import flow2, vscore2, invert_monotone
t0 = time.time()
rho = 1e-3
def cumtrapz_desc(y, v):      # integral from v[k] up to v[0] (v descending), returns array P[k] = int_{v[k]}^{v[0]} y dv
    seg = 0.5 * (y[1:] + y[:-1]) * (v[:-1] - v[1:])
    return np.concatenate([[0.0], np.cumsum(seg)])
print("lam c beta | Gamma_L supPartial Gamma_ell Gamma_ell- R | lower(stated) lower(fixed) | STAY END | upper | flags")
rows = []
for lam in (0.0, 0.5):
    for c in (0.25, 0.5, 0.7, 1.0, 1.4, 1.9):
        hf = lambda v: max(1.0 - lam * math.sqrt(v), 1e-12)
        vs = np.exp(np.linspace(math.log(c * c), math.log(rho * rho), 6001))
        hs = np.array([hf(v) for v in vs])
        for beta in (0.5, 0.95):
            # sup slope on (0, R]: check concavity numerically => sup at 0+, inf at R
            Lv = (np.tanh(hs / vs) / hs - 1) / vs
            PL = cumtrapz_desc(Lv, vs); GL = PL[-1]; GLsup = PL.max()
            def gam(R):
                ell = np.array([vscore2(np.array([R]), v, h)[0] / v / R for v, h in zip(vs, hs)])
                return cumtrapz_desc(ell, vs)[-1], cumtrapz_desc(np.maximum(-ell, 0), vs)[-1]
            R = beta; ok = False
            for _ in range(80):
                Gl, Gneg = gam(R); Rn = beta * math.exp(Gneg / 2)
                if Rn <= R * (1 + 1e-10): ok = True; break
                R = Rn
                if R > 50: break
            mass = lambda q: float(ndtr((q - 1) / c) - ndtr((-q - 1) / c))
            lower = mass(beta * math.exp(-GL / 2)); lower_fix = mass(beta * math.exp(-GLsup / 2))
            upper = mass(beta * math.exp(-Gl / 2)) if ok else None
            # exact END set: [-q,q] with flow(q) = beta
            fun = lambda xs: flow2(xs, c * c, rho * rho, hf, rtol=1e-9, atol=1e-12)[0]
            q_end = invert_monotone(fun, beta, 0.0, 1 + 10 * c, 40, 4)
            # exact STAY set: largest q<=beta with sup_v |z_v| <= beta
            def supdev(xs):
                _, traj, _ = flow2(xs, c * c, rho * rho, hf, n_eval=1500, rtol=1e-9, atol=1e-12)
                return np.abs(traj).max(axis=1)
            q_stay = invert_monotone(supdev, beta * (1 + 1e-12), 0.0, beta, 40, 4)
            stay, end = mass(q_stay), mass(q_end)
            flags = []
            if lower > stay + 1e-6: flags.append("LOWER>STAY")
            if lower > end + 1e-6: flags.append("LOWER>END")
            if lower_fix > stay + 1e-6: flags.append("FIXED LOWER>STAY")
            if upper is not None and upper < end - 1e-6: flags.append("UPPER<END")
            rows.append((lam, c, beta, lower, lower_fix, stay, end, upper))
            print(f"{lam} {c} {beta} | {GL:+.4f} {GLsup:.4f} {Gl:+.4f} {Gneg:.4f} {R:.3f} | {lower:.4f} {lower_fix:.4f} | {stay:.4f} {end:.4f} | {('%.4f' % upper) if upper is not None else 'vacuous'} | {' '.join(flags)}", flush=True)
b5 = [r for r in rows if r[2] == 0.5]; b95 = [r for r in rows if r[2] == 0.95]
print("beta 0.5: max(end - lower) =", max(r[6] - r[3] for r in b5), " max(upper - end) =", max(r[7] - r[6] for r in b5 if r[7] is not None), " max(upper - lower) =", max(r[7] - r[3] for r in b5 if r[7] is not None), " cells with upper:", sum(r[7] is not None for r in b5))
print("beta 0.95: max(end - lower) =", max(r[6] - r[3] for r in b95), " cells with non-vacuous upper:", sum(r[7] is not None for r in b95))
print("time", round(time.time() - t0, 1))
