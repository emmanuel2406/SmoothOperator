"""Direct S-PL flow in real coordinates on the simplex (referee check of the Theorem 9 model).
Vertices y_j = c e_j in R^(K+1), c = D/sqrt2, D = 2 (h = 1).  x0 = y_0 + xi z.
Denoiser target at noise sigma: two nearest images (a nearest, b second), midpoint m, unit gap e = (y_b - y_a)/D,
u = (x - m).e / h, target = m + h e clip(u / (1 - kappa sigma / h), -1, 1)  (nearest image if kappa sigma >= h).
Probability-flow step with the target frozen over the step: x <- T + (sigma'/sigma)(x - T).  Pair re-chosen every step.
Interpolant: final point farther than tau h from every image.
"""
import math, sys
import numpy as np
from t9 import top_two, I_cond

tau = 0.05; D = 2.0; h = 1.0; c = D / math.sqrt(2)
rng = np.random.default_rng(99)
for K, kappa, xi in [(63, 0.5, 0.554), (31, 1.0, 0.485), (31, 0.5, 1.0), (7, 0.5, 1.4), (3, 0.5, 1.9)]:
    n = 16_000; steps = 250
    X = np.zeros((n, K + 1)); X[:, 0] = c
    X += xi * h * rng.standard_normal((n, K + 1))
    sig = np.exp(np.linspace(math.log(xi * h), math.log(xi * h * 1e-5), steps + 1))
    rows = np.arange(n)
    pair0 = None; changes = np.zeros(n, dtype=int); prev = None
    for k in range(steps):
        s, s2 = sig[k], sig[k + 1]
        # squared distance to y_j is |x|^2 - 2 c x_j + c^2, so the nearest images are the largest coordinates
        part = np.argpartition(-X, 1, axis=1)[:, :2]
        v0 = X[rows, part[:, 0]]; v1 = X[rows, part[:, 1]]
        a = np.where(v0 >= v1, part[:, 0], part[:, 1]); b = np.where(v0 >= v1, part[:, 1], part[:, 0])
        key = np.minimum(a, b) * (K + 1) + np.maximum(a, b)
        if prev is not None: changes += (key != prev)
        prev = key
        if pair0 is None: pair0 = key.copy()
        xa = X[rows, a]; xb = X[rows, b]
        u = (xb - xa) * c / D / h              # (x - m).e / h with e = (y_b - y_a)/D, m = (y_a + y_b)/2
        delta = kappa * s / h
        v = np.clip(u / (1 - delta), -1, 1) if delta < 1 else np.sign(u) * 1.0
        T = np.zeros_like(X)
        T[rows, a] = c * (1 - v) / 2; T[rows, b] = c * (1 + v) / 2     # m + h e v
        X = T + (s2 / s) * (X - T)
    d2 = (X ** 2).sum(1)[:, None] - 2 * c * X + c * c
    dmin = np.sqrt(np.maximum(d2.min(1), 0))
    I_ode = float((dmin > tau * h).mean())
    M1, M2 = top_two(K, 400_000, rng)
    I_f = I_cond(M1, M2, kappa, tau, xi).mean()
    print(f"K {K} kappa {kappa} xi {xi}: I from the integrated S-PL flow {I_ode:.4f} +- {math.sqrt(I_ode*(1-I_ode)/n):.4f}; "
          f"model formula {I_f:.4f}; trajectories whose pair ever changed {float((changes > 0).mean()):.4f}", flush=True)
