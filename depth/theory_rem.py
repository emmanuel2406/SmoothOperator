"""Fixing the window law (theory_window.py runs 15-25% low): one random-energy law for both levels.

Symmetric simplex, K classes x n points, x = y_src + r z. Exactly (no approximation):
  log w(y) - log w(y_src) = -( |y - y_src|^2 - 2 r z.(y - y_src) ) / (2 r^2)
with z.(e_c) = u_c iid N(0,1) per class and z.(f_ci) = w_ci iid N(0,1) per point, y = alpha e_c + beta f_ci,
alpha^2 = (Db^2 - Dw^2)/2, beta^2 = Dw^2/2. So the forward posterior can be sampled exactly with K + K n normals,
for any n (no K + K n dimensional embedding needed).

Level structure. Image level: n-1 competitors at distance Dw with pairwise-correlated (1/2) noise.
Class level (for n large, by the law of large numbers inside each class): K-1 competitors at distance
Dc = sqrt(Db^2 - Dw^2), again with correlation 1/2. Both are the same one-level problem:
  N-1 competitors, log-weights  -D^2/(2r^2) - (D/r) (g0 + g_j)/sqrt(2),  g iid N(0,1),
  commit r*(N, D) = median-crossing of the source mass at 1/2.
Annealed (leading-order) answer: r* = D / (2 sqrt(ln(N-1))). Scale invariance: r* = D * c(N).
Here: (1) compute c(N) exactly by Monte Carlo for N = 3 .. 1e5; (2) check it against the full two-level sampler;
(3) re-predict theory_window.json's simplex numbers and the real-data ratios with c(n), c(K) instead of the
annealed formula; (4) fit a closed-form correction.
"""
import json
import numpy as np
from scipy.optimize import brentq, curve_fit

rng = np.random.default_rng(0)


def one_level_c(N, M=4000, chunk=200):
    """exact c(N): r* for D = 1, with N-1 competitors; median over the noise of the source mass = 1/2."""
    g0 = rng.standard_normal(M)
    m = min(M, max(50, int(2e7 // max(N - 1, 1))))      # cap memory for huge N
    g0 = g0[:m]
    E = [rng.standard_normal((min(chunk, m - i), N - 1)).astype(np.float32) for i in range(0, m, chunk)]
    def med(r):
        out = []
        for i, e in zip(range(0, m, chunk), E):
            lw = -1 / (2 * r * r) - (1 / r) * (g0[i:i + len(e), None] + e) / np.sqrt(2)
            mx = lw.max(1, keepdims=True); s = mx[:, 0] + np.log(np.exp(lw - mx).sum(1))
            out.append(s)
        return float(np.median(np.concatenate(out)))          # log(sum of competitor weights) ; source weight = 1
    return brentq(med, 0.02, 20, xtol=1e-5)


def two_level(K, n, Dw, Db, M=1500):
    """exact forward-posterior commit levels (image, class) for the full simplex, any n."""
    alpha = np.sqrt((Db ** 2 - Dw ** 2) / 2); beta = Dw / np.sqrt(2)
    m = min(M, max(100, int(3e7 // (K * n))))
    u = rng.standard_normal((m, K)).astype(np.float32); w = rng.standard_normal((m, K, n)).astype(np.float32)
    # source = class 0, point 0
    d2 = np.full((K, n), Db ** 2, np.float32); d2[0] = Dw ** 2; d2[0, 0] = 0
    proj = alpha * (u - u[:, :1])[:, :, None] + beta * (w - w[:, :1, :1])     # z.(y - y_src)
    def masses(r):
        lw = -(d2[None] - 2 * r * proj) / (2 * r * r)
        lw = lw - lw.reshape(m, -1).max(1)[:, None, None]
        P = np.exp(lw); Z = P.reshape(m, -1).sum(1)
        return P[:, 0, 0] / Z, P[:, 0].sum(1) / Z
    ri = brentq(lambda r: np.median(masses(r)[0]) - .5, 1e-3, 10 * Db, xtol=1e-5)
    rc = brentq(lambda r: np.median(masses(r)[1]) - .5, 1e-3, 10 * Db, xtol=1e-5)
    return ri, rc


out = {}
# (1) c(N)
Ns = [3, 5, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000]
cN = {}
for N in Ns:
    c = one_level_c(N); ann = 1 / (2 * np.sqrt(np.log(N - 1)))
    cN[N] = c
    print(f"N={N:6d}: exact c(N) {c:.4f}  annealed {ann:.4f}  ratio {c/ann:.3f}", flush=True)
out["c_N"] = {str(k): v for k, v in cN.items()}
logN = np.log(np.array(Ns) - 1.0); cv = np.array([cN[N] for N in Ns])
# (4) closed-form fits: c = 1/(2 sqrt(L)) * (1 + b/L^p)  and the REM-at-criticality form 1/(2 sqrt(L - k ln L + d))
f1 = lambda L, b, p: 1 / (2 * np.sqrt(L)) * (1 + b / L ** p)
f2 = lambda L, k, d: 1 / (2 * np.sqrt(np.maximum(L - k * np.log(L) + d, 1e-3)))
p1, _ = curve_fit(f1, logN, cv, p0=[0.3, 1.0]); p2, _ = curve_fit(f2, logN, cv, p0=[0.5, 0.0])
for nm, f, p in [("1+b/L^p", f1, p1), ("L - k lnL + d", f2, p2)]:
    print(f"fit {nm}: params {np.round(p, 4)}  max rel err {np.max(np.abs(f(logN, *p) / cv - 1)):.4f}", flush=True)
out["fit_power"] = dict(b=float(p1[0]), p=float(p1[1]), max_rel_err=float(np.max(np.abs(f1(logN, *p1) / cv - 1))))
out["fit_rem"] = dict(k=float(p2[0]), d=float(p2[1]), max_rel_err=float(np.max(np.abs(f2(logN, *p2) / cv - 1))))
cfun = lambda N: float(f2(np.log(N - 1.0), *p2))

# (2)+(3) against the full two-level sampler and the earlier theory_window numbers
tw = json.load(open("out/theory_window.json"))
rows = []
for row in tw["simplex"]:
    K, n, q = row["K"], row["n"], row["Db_over_Dw"]
    ri, rc = two_level(K, n, 1.0, q)
    Dc = np.sqrt(q * q - 1)
    pi, pc = cfun(n), Dc * cfun(K)
    rows.append(dict(n=n, K=K, Db_over_Dw=q, exact_fwd_img=ri, exact_fwd_cls=rc, law_img=pi, law_cls=pc,
                     prev_fwd_img=row["fwd_img"], prev_fwd_cls=row["fwd_cls"], prev_ode_img=row["ode_img"], prev_ode_cls=row["ode_cls"],
                     annealed_img=row["formula_img"]))
    print(f"n={n:3d} Db/Dw={q}: image exact {ri:.3f} (old fwd {row['fwd_img']:.3f}, ODE {row['ode_img']:.3f}) law {pi:.3f} annealed {row['formula_img']:.3f} | "
          f"class exact {rc:.3f} (old fwd {row['fwd_cls']:.3f}, ODE {row['ode_cls']:.3f}) law {pc:.3f} | ratio exact {rc/ri:.2f} law {pc/pi:.2f} ODE {row['ode_ratio']:.2f}", flush=True)
out["simplex"] = rows

real = {}
for name, r in tw["real"].items():
    n = 100 if "digits" in name else 500
    q = r["Db_over_Dw"]; law_ratio = np.sqrt(q * q - 1) * cfun(10) / cfun(n)
    real[name] = dict(Db_over_Dw=q, law_ratio=float(law_ratio), old_simplex_ratio=r["simplex_ratio"], measured_ratio=r["measured_ratio"])
    print(f"{name}: Db/Dw {q:.3f}  law ratio {law_ratio:.2f}  old simplex {r['simplex_ratio']:.2f}  measured {r['measured_ratio']:.2f}", flush=True)
try:
    lm = json.load(open("out/latent_mnist.json"))
    for nm, r in lm.items():
        q = r["Db_over_Dw"]; law_ratio = np.sqrt(q * q - 1) * cfun(10) / cfun(500)
        cm = r["commit_measured"]
        real["latent_" + nm] = dict(Db_over_Dw=q, law_ratio=float(law_ratio), old_simplex_ratio=r["commit_pred"]["cls"] / r["commit_pred"]["img"],
                                     measured_ratio=cm["cls"] / cm["img"])
        print(f"latent {nm}: Db/Dw {q:.3f}  law ratio {law_ratio:.2f}  old simplex {real['latent_'+nm]['old_simplex_ratio']:.2f}  "
              f"measured {cm['cls']/cm['img']:.2f}", flush=True)
except FileNotFoundError:
    pass
out["real"] = real
json.dump(out, open("out/theory_rem.json", "w"), indent=1)
print("DONE", flush=True)
