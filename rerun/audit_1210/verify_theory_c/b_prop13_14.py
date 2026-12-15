"""Prop 13 and 14 from the definitions. numpy/scipy only."""
import numpy as np, math, signal, sys
signal.alarm(170)
from scipy.integrate import solve_ivp, quad
rng = np.random.default_rng(1)

class GMM:
    def __init__(self, pis, mus, Sigs): self.pi, self.mu, self.S = np.array(pis), [np.array(m) for m in mus], [np.array(S) for S in Sigs]; self.d = len(self.mu[0])
    def parts(self, x, r):
        I = np.eye(self.d); ll, Ds, As = [], [], []
        for p, m, S in zip(self.pi, self.mu, self.S):
            C = S + r * r * I; Ci = np.linalg.inv(C); v = x - m
            ll.append(math.log(p) - 0.5 * v @ Ci @ v - 0.5 * np.linalg.slogdet(C)[1]); As.append(S @ Ci); Ds.append(m + S @ Ci @ v)
        ll = np.array(ll); w = np.exp(ll - ll.max()); w /= w.sum()
        return w, np.array(Ds), As
    def D(self, x, r):
        w, Ds, _ = self.parts(x, r); return w @ Ds
    def J_fd(self, x, r, eta=1e-6):
        J = np.empty((self.d, self.d))
        for k in range(self.d):
            e = np.zeros(self.d); e[k] = eta; J[:, k] = (self.D(x + e, r) - self.D(x - e, r)) / (2 * eta)
        return J
    def J_formula(self, x, r):
        w, Ds, As = self.parts(x, r); Db = w @ Ds
        return sum(wj * A for wj, A in zip(w, As)) + sum(wj * np.outer(Dj - Db, Dj - Db) for wj, Dj in zip(w, Ds)) / r ** 2

def rand_gmm(d, J, lowrank=True):
    mus = [2 * rng.standard_normal(d) for _ in range(J)]; Sigs = []
    for j in range(J):
        L = rng.standard_normal((d, d)) / math.sqrt(d); S = L @ L.T
        if lowrank and j == 1: S = L[:, :2] @ L[:, :2].T
        Sigs.append(S)
    p = rng.dirichlet(np.ones(J)); return GMM(p, mus, Sigs)

# (i) finite-difference Jacobian vs formula; within-part eigenvalues < 1; symmetric PSD
worst, maxwithin, maxasym = 0, 0, 0
for t in range(60):
    g = rand_gmm(8, 4); r = rng.uniform(0.2, 2.0); x = g.mu[t % 4] + r * rng.standard_normal(8) + 0.5 * rng.standard_normal(8)
    Jf, Jc = g.J_fd(x, r), g.J_formula(x, r); worst = max(worst, np.abs(Jf - Jc).max()); maxasym = max(maxasym, np.abs(Jc - Jc.T).max())
    maxwithin = max(maxwithin, max(np.linalg.eigvalsh((A + A.T) / 2).max() for A in g.parts(x, r)[2]))
print(f"13(i): max |J_fd - formula| over 60 states {worst:.1e}; largest within-component eigenvalue {maxwithin:.4f}; formula asymmetry {maxasym:.1e}")

# (i) against the standard identity J = Cov[x0 | x] / r^2, by self-normalised importance sampling in d = 3
g = rand_gmm(3, 3, lowrank=True); r = 0.8; x = g.mu[0] + 0.7 * rng.standard_normal(3); n = 1_000_000
comp = rng.choice(3, size=n, p=g.pi); X0 = np.empty((n, 3))
for j in range(3):
    idx = comp == j; lam, V = np.linalg.eigh(g.S[j]); X0[idx] = g.mu[j] + (rng.standard_normal((idx.sum(), 3)) * np.sqrt(np.clip(lam, 0, None))) @ V.T
lw = -((x - X0) ** 2).sum(1) / (2 * r * r); w = np.exp(lw - lw.max()); w /= w.sum()
mean = w @ X0; cov = (X0 - mean).T @ ((X0 - mean) * w[:, None])
print(f"13(i): Monte Carlo posterior mean vs D: {np.abs(mean - g.D(x, r)).max():.1e}; posterior covariance / r^2 vs formula: max abs diff {np.abs(cov / r ** 2 - g.J_formula(x, r)).max():.1e} (entries up to {np.abs(g.J_formula(x, r)).max():.2f}; ESS {1 / (w ** 2).sum():.0f})")

# (ii) one Gaussian: ODE dx/dr = (x - D)/r from r0 down, against the closed form; gain < 1
d = 6; L = rng.standard_normal((d, d)); S = L @ L.T / d; S = L[:, :4] @ L[:, :4].T / d     # rank 4 in 6 dims
mu = rng.standard_normal(d); one = GMM([1.0], [mu], [S]); r0 = 1.3; x0 = mu + 2 * rng.standard_normal(d)
lamS, VS = np.linalg.eigh(S); lamS = np.clip(lamS, 0, None)
def D_one(x, r): return mu + VS @ ((lamS / (lamS + r * r)) * (VS.T @ (x - mu)))
assert np.abs(D_one(x0, 0.7) - one.D(x0, 0.7)).max() < 1e-10
r_end = 1e-4
sol = solve_ivp(lambda t, x: (x - D_one(x, math.exp(t))), [math.log(r0), math.log(r_end)], x0, rtol=1e-10, atol=1e-12, method="DOP853")   # d x / d ln r = x - D
print("   ODE steps:", sol.t.size, flush=True)
lam, V = np.linalg.eigh(S); lam = np.clip(lam, 0, None)
closed_r = mu + V @ (np.sqrt((lam + r_end ** 2) / (lam + r0 ** 2)) * (V.T @ (x0 - mu)))
closed = mu + V @ (np.sqrt(lam / (lam + r0 ** 2)) * (V.T @ (x0 - mu)))
print(f"13(ii): ODE at r=1e-4 vs sqrt((lam+r^2)/(lam+r0^2)) law: max abs diff {np.abs(sol.y[:, -1] - closed_r).max():.1e}; vs the r=0 closed form mu + S^1/2 (S + r0^2)^-1/2 (x - mu): {np.abs(sol.y[:, -1] - closed).max():.1e}", flush=True)
e = rng.standard_normal(d); e /= np.linalg.norm(e)
print("13(ii): gain along a random direction at r = 0.05, 0.5, 5:", [round(float(e @ one.J_formula(x0, r) @ e), 4) for r in (0.05, 0.5, 5)],
      "formula", [round(float(((e @ V) ** 2 * lam / (lam + r * r)).sum()), 4) for r in (0.05, 0.5, 5)])
# (iii) mean squared copy distance
y = mu + V @ (np.sqrt(lam) * rng.standard_normal(d)); b = np.sqrt(lam / (lam + r0 ** 2)); a = V.T @ (y - mu)
Z = rng.standard_normal((400_000, d)); X = y + r0 * Z; out = mu + ((X - mu) @ V * b) @ V.T
print(f"13(iii): MC E|out - y|^2 = {((out - y) ** 2).sum(1).mean():.4f} vs formula {(((1 - b) ** 2) * a ** 2 + r0 ** 2 * b ** 2).sum():.4f}")
Yall = mu + (rng.standard_normal((400_000, d)) * np.sqrt(lam)) @ V.T; out = mu + ((Yall + r0 * Z - mu) @ V * b) @ V.T
print(f"13(iii): averaged over y ~ N(mu, S): MC {((out - Yall) ** 2).sum(1).mean():.4f} vs formula {(lam * (1 - b) ** 2 + r0 ** 2 * b ** 2).sum():.4f}")

# ---- Prop 14
def two_mode(d, delta, s):
    e = np.zeros(d); e[0] = 1; B = rng.standard_normal((d - 1, d - 1)) / math.sqrt(d); S = np.zeros((d, d)); S[0, 0] = s * s; S[1:, 1:] = B @ B.T
    Q, _ = np.linalg.qr(rng.standard_normal((d, d))); S = Q @ S @ Q.T; e = Q @ e; m = rng.standard_normal(d)
    return GMM([0.5, 0.5], [m + delta * e, m - delta * e], [S, S]), m, e
worst = 0; signs_ok = True
for delta, s in [(1, 0), (1, 0.5), (1, 0.9), (1, 1.0), (1, 1.5), (2, 0.7)]:
    g, m, e = two_mode(5, delta, s)
    for r in (0.05, 0.2, 0.4359, 0.5, 0.866, 1.0, 1.8, 2.0):
        for _ in range(8):
            z = rng.standard_normal(5); z -= (z @ e) * e; x = m + r * z; eta = 1e-5 * r
            gfd = ((g.D(x + eta * e, r) - g.D(x - eta * e, r)) / (2 * eta)) @ e
            form = s * s / (s * s + r * r) + delta ** 2 * r * r / (s * s + r * r) ** 2
            worst = max(worst, abs(gfd - form) / form)
            if abs(r * r - (delta ** 2 - s * s)) > 1e-3: signs_ok &= (gfd > 1) == (r * r < delta ** 2 - s * s)
            w = g.parts(x, r)[0]; assert abs(w[0] - 0.5) < 1e-9
print(f"14: finite-difference gain vs formula, max rel err {worst:.1e}; g > 1 iff r^2 < delta^2 - s^2 in every tested case: {signs_ok}")
def Gam(delta, s, rlo, rhi):
    ul, uh = rlo ** 2, rhi ** 2; return math.log((s * s + ul) / (s * s + uh)) + delta ** 2 * (1 / (s * s + ul) - 1 / (s * s + uh))
def Gam_quad(delta, s, rlo, rhi):
    f = lambda lr: 2 * ((s * s / (s * s + math.exp(2 * lr)) + delta ** 2 * math.exp(2 * lr) / (s * s + math.exp(2 * lr)) ** 2) - 1)
    return quad(f, math.log(rlo), math.log(rhi), epsabs=1e-12, epsrel=1e-12)[0]
print("14: Gamma table.  delta  s   r*    closed[0.15 delta, delta]   quad      closed[0.15, 1] (what the script computes)   doc")
for (delta, s), doc in zip([(1, 0), (1, 0.5), (1, 0.9), (1, 1.0), (1, 1.5), (2, 0.7)], [39.65, 1.35, -0.13, -0.19, -0.23, 4.05]):
    print(f"      {delta}  {s}  {math.sqrt(max(delta ** 2 - s * s, 0)):.2f}   {Gam(delta, s, 0.15 * delta, delta):+.3f}   {Gam_quad(delta, s, 0.15 * delta, delta):+.3f}   {Gam(delta, s, 0.15, 1.0):+.3f}   {doc:+.2f}")
