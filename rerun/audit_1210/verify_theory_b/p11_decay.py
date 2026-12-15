"""Direct simulation of the T8 diffusion: survival of the not-yet-escaped population (escaped = has gone below -2k - 5),
start at v = 0.  The slope of log survival at late times is the escape rate.  Compare with the eigenvalue and with 1/(2T)."""
import math, sys
import numpy as np
rng = np.random.default_rng(606)
for k, lam, half_inv_T in ((0.25, 0.24361, 0.64513), (0.5, 0.16377, 0.25219), (1.0, 0.06147, 0.06584)):
    n, dt = 40_000, 2.5e-3
    tmax = 16.0 if k < 1 else 30.0
    steps = int(tmax / dt); sd = math.sqrt(2 * dt)
    v = np.zeros(n); alive = np.ones(n, dtype=bool)
    rec_t, rec_s = [], []
    for i in range(steps):
        idx = np.nonzero(alive)[0]
        x = v[idx]
        x = x + np.where(x >= -k, -x, x + 2 * k) * dt + sd * rng.standard_normal(len(idx))
        v[idx] = x
        alive[idx[x < -2 * k - 5]] = False
        if (i + 1) % 200 == 0:
            rec_t.append((i + 1) * dt); rec_s.append(alive.mean())
    t = np.array(rec_t); s = np.array(rec_s)
    t1, t2 = (5.0, 13.0) if k < 1 else (8.0, 28.0)
    sel = (t >= t1) & (t <= t2)
    slope = -np.polyfit(t[sel], np.log(s[sel]), 1)[0]
    # crude error: binomial error of the two end points
    n1, n2 = s[sel][0] * n, s[sel][-1] * n
    err = math.sqrt(1 / n1 + 1 / n2) / (t[sel][-1] - t[sel][0])
    print(f"kappa {k}: simulated decay rate of the un-escaped mass {slope:.4f} +- {err:.4f} (fit on tau in [{t1}, {t2}], "
          f"survivors {int(n1)} -> {int(n2)}); eigenvalue {lam:.4f}; write-up's 1/(2T) {half_inv_T:.4f}", flush=True)
