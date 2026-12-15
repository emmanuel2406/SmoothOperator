"""Cor 14.1 (counting), Prop 15 (mixture tail inside one low-rank mode), Cor 15.1, 'any linear tail'. numpy/scipy only."""
import numpy as np, math, signal
signal.alarm(170)
from scipy.integrate import solve_ivp
rng = np.random.default_rng(2)

# ---- Cor 14.1: finite-sample counting. n pairs, k split; gains drawn so that shares above 1 are p (split) and u (unsplit)
bad_iff, bad_half, edge = 0, 0, 0
for t in range(20000):
    n = int(rng.choice([255, 256])); k = rng.integers(1, n); ns, nu = k, n - k
    a_s = rng.integers(0, ns + 1); a_u = rng.integers(0, nu + 1)       # counts with gain > 1
    p, u, q = a_s / ns, a_u / nu, k / n
    if not u < 0.5: continue
    gains = np.concatenate([rng.uniform(1.0001, 5, a_s), rng.uniform(0.01, 0.9999, ns - a_s), rng.uniform(1.0001, 5, a_u), rng.uniform(0.01, 0.9999, nu - a_u)])
    med_above = np.median(gains) > 1; share = u + q * (p - u)
    if abs(share - 0.5) < 1e-12: edge += 1; continue                    # exactly half above 1: the median of an even sample is not decided
    pred = (p > u) and (q > (0.5 - u) / (p - u))
    bad_iff += pred != med_above
    if p > u and p + u <= 1 and med_above and not q > 0.5: bad_half += 1
    if p > u: assert ((0.5 - u) / (p - u) >= 0.5) == (p + u <= 1 + 1e-12) or abs(p + u - 1) < 1e-9
print(f"14.1: 'median > 1 iff p > u and q > q*' failures: {bad_iff}; 'p+u<=1, u<1/2, median>1 but q<=1/2' cases: {bad_half}; undecided ties skipped: {edge}")
# the conclusion fails without p + u <= 1:
p, u, q = 1.0, 0.4, 0.2; print(f"14.1: without p+u<=1: p={p}, u={u}, q={q} gives share above 1 = {u + q * (p - u):.2f} > 1/2 with q* = {(0.5 - u) / (p - u):.3f} < 1/2")

# ---- Prop 15: a mixture of low-rank components; run the probability-flow ODE of the full mixture denoiser from y + r0 z
d, q = 12, 3
def lowrank(center, rank, scale):
    V, _ = np.linalg.qr(rng.standard_normal((d, rank))); lam = scale * rng.uniform(0.5, 2.0, rank); return center, V, lam
comps = [lowrank(4 * rng.standard_normal(d), q, 1.0) for _ in range(5)]
def mix_D(x, r):
    ll, Ds = [], []
    for mu, V, lam in comps:
        v = x - mu; a = V.T @ v; rho2 = max(v @ v - a @ a, 0.0)
        ll.append(-0.5 * (a * a / (lam + r * r)).sum() - 0.5 * rho2 / r ** 2 - 0.5 * np.log(lam + r * r).sum() - 0.5 * (d - len(lam)) * math.log(r * r))
        Ds.append(mu + V @ (lam / (lam + r * r) * a))
    ll = np.array(ll); w = np.exp(ll - ll.max()); w /= w.sum(); return w @ np.array(Ds), w
mu, V, lam = comps[0]
for r0 in (0.05, 0.3):
    errs, D2, minw, form = [], [], 1, None
    for t in range(40):
        y = mu + V @ (np.sqrt(lam) * rng.standard_normal(q)); z = rng.standard_normal(d); x0 = y + r0 * z
        sol = solve_ivp(lambda s, x: x - mix_D(x, math.exp(s))[0], [math.log(r0), math.log(1e-4 * r0)], x0, rtol=1e-9, atol=1e-12, method="DOP853")
        minw = min(minw, mix_D(x0, r0)[1][0])
        b = np.sqrt(lam / (lam + r0 ** 2)); a = V.T @ (y - mu); closed = mu + V @ (b * (V.T @ (x0 - mu)))
        errs.append(np.abs(sol.y[:, -1] - closed).max()); D2.append(((sol.y[:, -1] - y) ** 2).sum())
    # E D^2 over z for a typical y, by direct sampling of the closed form
    y = mu + V @ (np.sqrt(lam) * rng.standard_normal(q)); a = V.T @ (y - mu); b = np.sqrt(lam / (lam + r0 ** 2))
    Z = rng.standard_normal((200000, d)); out = mu + ((y + r0 * Z - mu) @ V * b) @ V.T
    print(f"15: r0={r0}: mixture-ODE end vs one-component closed form, max abs diff {max(errs):.1e} (min weight of y's component at the onset {minw:.6f}); "
          f"E D^2 MC {((out - y) ** 2).sum(1).mean():.5f} vs formula {(((1 - b) ** 2) * a ** 2 + r0 ** 2 * b ** 2).sum():.5f} vs q r0^2 = {q * r0 ** 2:.5f}")
# the q r0^2 approximation when the spectrum is not wide against r0 (as for rank-765 class Gaussians): toy spectrum lam_i = i^-2
lam_w = 1.0 / np.arange(1, 401) ** 2
for r0 in (0.01, 0.05, 0.2):
    b2 = lam_w / (lam_w + r0 ** 2); print(f"15: power-law spectrum, rank 400, r0={r0}: sqrt(sum r0^2 b^2) / (r0 sqrt q) = {math.sqrt(b2.sum() / 400):.3f}  (tr J = {b2.sum():.1f} of q = 400)")

# ---- Cor 15.1: tail from y + r0 z for the Gaussian denoiser centred at y; (i) mean, (ii) pathwise inequality; ODE check
dd = 10; L = rng.standard_normal((dd, dd)); S = L @ L.T / dd; lamS, VS = np.linalg.eigh(S); y = rng.standard_normal(dd); r0 = 0.6
b2 = lamS / (lamS + r0 ** 2); T = b2.sum()
Z = rng.standard_normal((400000, dd)); U = Z @ VS; out2 = r0 ** 2 * (U ** 2 * b2).sum(1); err2 = r0 ** 2 * (U ** 2 * b2 ** 2).sum(1)
print(f"15.1: E|out-y|^2 MC {out2.mean():.5f} vs r0^2 tr J = {r0 ** 2 * T:.5f}; share of draws with |out-y| >= onset error: {(out2 >= err2).mean():.4f}; mean distance / (r0 sqrt(tr J)) = {np.sqrt(out2).mean() / (r0 * math.sqrt(T)):.4f}")
z = rng.standard_normal(dd); sol = solve_ivp(lambda s, x: x - (y + VS @ (lamS / (lamS + math.exp(2 * s)) * (VS.T @ (x - y)))), [math.log(r0), math.log(1e-6)], y + r0 * z, rtol=1e-10, atol=1e-13, method="DOP853")
print(f"15.1: ODE end vs y + S^1/2 (S + r0^2)^-1/2 r0 z: max abs diff {np.abs(sol.y[:, -1] - (y + VS @ (np.sqrt(b2) * (VS.T @ (r0 * z))))).max():.1e}")
# any linear tail: eigenvalues a_i(t) of arbitrary shape, t = sigma^2; u(0) = u(r0) exp(Gamma_i / 2), Gamma_i = int_0^{r0^2} (a_i(t) - 1) dt / t
from scipy.integrate import quad
for name, a in [("a = 1 - t/(0.3+t) + 0.4 t exp(-t)", lambda t: 1 - t / (0.3 + t) + 0.4 * t * math.exp(-t)), ("a = 1 + 0.8 sqrt(t) (gain above 1)", lambda t: 1 + 0.8 * math.sqrt(t))]:
    sol = solve_ivp(lambda s, u: (1 - a(math.exp(2 * s))) * u, [math.log(r0), math.log(1e-8)], [1.0], rtol=1e-11, atol=1e-14, method="DOP853")
    Gm = quad(lambda t: (a(t) - 1) / t, 0, r0 ** 2, epsabs=1e-13, epsrel=1e-13)[0]
    print(f"15.1 linear tail, {name}: ODE u(0)/u(r0) = {sol.y[0, -1]:.8f} vs exp(Gamma/2) = {math.exp(Gm / 2):.8f}")
