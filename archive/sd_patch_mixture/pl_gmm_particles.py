"""Smoothed PL-ESF (Chen, arXiv:2502.19499) extended from N points to k Gaussian modes.

Key identity: for p0 = sum_k pi_k N(mu_k, sigma^2 I) under the VE forward process
x_t = x_0 + sqrt(t) z, the noised density is the *point* mixture noised to
tau = t + sigma^2.  So every point-ESF result transfers with t -> tau, and the
reverse flow simply stops at tau = sigma^2 instead of tau = 0.

Experiments (numpy only):
  E0  identity check: GMM score at t == point ESF at tau = t + sigma^2
  E1  1D, k = 2: S-PL flow vs the closed-form terminal map (Prop. 3 of the paper, t -> tau)
  E2  1D hierarchical, k = 4 (two coarse groups x two fine modes): onset sweep,
      fine-gap vs coarse-gap bridging, vs the closed-form prediction
  E3  2D, k = 3 (triangle): S-PL = ball-average of the hard-assignment score;
      where do bridge samples land (edges vs interior)?

Run:  python3 archive/sd_patch_mixture/pl_gmm_particles.py   -> prints a summary, writes results.json
"""

import json
import math
import os

import numpy as np

rng = np.random.default_rng(0)
Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))


# ---------------------------------------------------------------- scores (1D)
def esf(x, y, tau):
    """Exact score of (1/n) sum_k N(y_k, tau). x: (N,), y: (n,)."""
    d = x[:, None] - y[None, :]
    logw = -(d**2) / (2 * tau)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(1, keepdims=True)
    return -(w * d).sum(1) / tau


def spl(x, y, tau, kappa, exact_fallback=True):
    """Smoothed PL-ESF for sorted modes y at effective time tau.

    Near a mode (within delta = kappa*sqrt(tau)) or outside the hull: exact single-mode
    score (y_k - x)/tau.  Middle of gap g (half-width h): linear ramp, i.e. the denoiser is
    D(x) = m + (x - m) * h / (h - delta)  (box average of the hard score, paper eq. 90).
    If delta >= h for a gap, that gap is not smoothed yet: use the exact score there.
    """
    s = np.empty_like(x)
    delta = kappa * math.sqrt(tau)
    left = x <= y[0]
    right = x >= y[-1]
    s[left] = (y[0] - x[left]) / tau
    s[right] = (y[-1] - x[right]) / tau
    for j in range(len(y) - 1):
        a, b = y[j], y[j + 1]
        m, h = (a + b) / 2, (b - a) / 2
        idx = (x > a) & (x < b)
        if not idx.any():
            continue
        xi = x[idx]
        if delta >= h:
            s[idx] = esf(xi, y, tau) if exact_fallback else np.where(xi < m, a - xi, b - xi) / tau
            continue
        out = np.where(xi - a <= delta, (a - xi) / tau, np.nan)
        out = np.where(b - xi <= delta, (b - xi) / tau, out)
        mid = np.isnan(out)
        out[mid] = (xi[mid] - m) * delta / ((h - delta) * tau)
        s[idx] = out
    return s


def flow(x, score, tau_hi, tau_lo, steps=1500):
    """PF-ODE dx/dtau = -1/2 s(x, tau), integrated from tau_hi down to tau_lo (Heun, sqrt-tau grid)."""
    sig = np.linspace(math.sqrt(tau_hi), math.sqrt(tau_lo), steps + 1)
    taus = sig**2
    for t1, t2 in zip(taus[:-1], taus[1:]):
        dt = t2 - t1  # negative
        k1 = -0.5 * score(x, t1)
        xp = x + dt * k1
        k2 = -0.5 * score(xp, t2)
        x = x + dt * 0.5 * (k1 + k2)
    return x


def sample_gmm(y, var, n, which=None):
    k = rng.integers(len(y), size=n) if which is None else np.full(n, which)
    return y[k] + math.sqrt(var) * rng.standard_normal(n), k


results = {}

# ---------------------------------------------------------------- E0 identity
sigma = 0.1
y2 = np.array([-1.0, 1.0])
xs = np.linspace(-2, 2, 401)
t = 0.03
# GMM score written directly with N(mu, sigma^2 + t) components (equal weights, equal var)
gmm = (np.tanh(xs / (sigma**2 + t)) - xs) / (sigma**2 + t)
err0 = np.abs(gmm - esf(xs, y2, t + sigma**2)).max()
print(f"E0  max|GMM score - point ESF at tau=t+sigma^2| = {err0:.2e}")
results["E0_err"] = float(err0)

# ---------------------------------------------------------------- E1  k=2, 1D
kappa = 1.2
N = 20000
E1 = {}
for t0 in [0.02, 0.05, 0.1, 0.2]:
    tau0 = t0 + sigma**2
    x0, _ = sample_gmm(y2, tau0, N)
    xe = flow(x0.copy(), lambda x, tau: esf(x, y2, tau), tau0, sigma**2)
    xs_ = flow(x0.copy(), lambda x, tau: spl(x, y2, tau, kappa), tau0, sigma**2)
    # closed form (paper Prop. 3 with t -> tau): s = sigma^2, t = tau0
    d0, d1 = kappa * math.sqrt(tau0), kappa * sigma
    r = math.sqrt(sigma**2 / tau0)
    mid = np.abs(x0) < 1 - d0
    xp = np.where(mid, x0 * (1 - d1) / (1 - d0), r * x0 + np.sign(x0) * (1 - r))
    bridge_sim = np.mean(np.abs(xs_) < 1 - d1)
    bridge_pred = float(Phi(2 / math.sqrt(tau0) - kappa) - Phi(kappa))
    exact_gap = np.mean(np.abs(xe) < 1 - d1)
    c = (1 - d1) / (1 - d0)
    deep_sim, deep_exact = np.mean(np.abs(xs_) < 0.5), np.mean(np.abs(xe) < 0.5)
    deep_pred = float(Phi((1 + 0.5 / c) / math.sqrt(tau0)) - Phi((1 - 0.5 / c) / math.sqrt(tau0)))
    E1[t0] = dict(
        map_err=float(np.abs(xs_ - xp).max()),
        bridge_sim=float(bridge_sim),
        bridge_pred=bridge_pred,
        exact_same_region=float(exact_gap),
        exact_mode_std=float(np.std(np.abs(xe) - 1)),
        deep_sim=float(deep_sim), deep_pred=deep_pred, deep_exact=float(deep_exact),
    )
    print(
        f"E1  t0={t0:<5} S-PL vs closed form max err={E1[t0]['map_err']:.1e} | "
        f"bridge mass sim={bridge_sim:.4f} pred={bridge_pred:.4f} | exact flow in same region={exact_gap:.4f} "
        f"| exact per-mode std={E1[t0]['exact_mode_std']:.3f} (sigma={sigma})"
        f"\n    deep (|x|<1/2): S-PL sim={deep_sim:.4f} pred={deep_pred:.4f} exact={deep_exact:.5f}"
    )
    if t0 == 0.05:
        bins = np.linspace(-1.6, 1.6, 129)
        results["E1_hist"] = dict(
            bins=bins.tolist(),
            exact=np.histogram(xe, bins, density=True)[0].tolist(),
            spl=np.histogram(xs_, bins, density=True)[0].tolist(),
            pred=np.histogram(xp, bins, density=True)[0].tolist(),
            t0=t0,
            kappa=kappa,
            sigma=sigma,
        )
results["E1"] = {str(k): v for k, v in E1.items()}

# ---------------------------------------------------------------- E2  hierarchical 1D
# coarse groups at +-A, fine modes at +-a inside each group: h_fine = a, h_coarse = A - a
A, a = 4.0, 1.0
y4 = np.array([-A - a, -A + a, A - a, A + a])
hf, hc = a, A - a
start = 1  # mode at -A+a: fine neighbour on the left, coarse neighbour on the right
N2 = 20000
E2 = []
for kap in [0.5, 1.2]:
    for tau0 in np.geomspace(0.012, 12.0, 12):
        x0, _ = sample_gmm(y4, tau0, N2, which=start)
        xf = flow(x0, lambda x, tau: spl(x, y4, tau, kap), tau0, sigma**2, steps=1200)
        d1 = kap * sigma
        fine = np.mean((xf > y4[0] + d1) & (xf < y4[1] - d1))
        coarse = np.mean((xf > y4[1] + d1) & (xf < y4[2] - d1))
        other_group = np.mean(xf > y4[2] - d1)
        def deep_pred(h_, m_):
            d0_ = kap * math.sqrt(tau0)
            if d0_ >= h_:
                return 0.0
            c_ = (h_ - d1) / (h_ - d0_)
            dist = abs(m_ - y4[start])
            return float(Phi((dist + h_ / (2 * c_)) / math.sqrt(tau0)) - Phi((dist - h_ / (2 * c_)) / math.sqrt(tau0)))
        mf, mc = (y4[0] + y4[1]) / 2, (y4[1] + y4[2]) / 2
        fine_deep = np.mean(np.abs(xf - mf) < hf / 2)
        coarse_deep = np.mean(np.abs(xf - mc) < hc / 2)
        pfd, pcd = deep_pred(hf, mf), deep_pred(hc, mc)
        pf = float(Phi(2 * hf / math.sqrt(tau0) - kap) - Phi(kap)) if kap * math.sqrt(tau0) < hf else 0.0
        pc = float(Phi(2 * hc / math.sqrt(tau0) - kap) - Phi(kap)) if kap * math.sqrt(tau0) < hc else 0.0
        E2.append(dict(kappa=kap, tau0=float(tau0), fine=float(fine), coarse=float(coarse),
                       other_group=float(other_group), fine_pred=pf, coarse_pred=pc,
                       fine_deep=float(fine_deep), coarse_deep=float(coarse_deep),
                       fine_deep_pred=pfd, coarse_deep_pred=pcd))
        print(f"E2  kappa={kap:<4} tau0={tau0:7.3f}  fine bridge {fine:.3f} (pred {pf:.3f})  "
              f"coarse bridge {coarse:.3f} (pred {pc:.3f})  other group {other_group:.3f}"
              f"\n      deep: fine {fine_deep:.4f} (pred {pfd:.4f})  coarse {coarse_deep:.4f} (pred {pcd:.4f})")
results["E2"] = E2
results["E2_setup"] = dict(A=A, a=a, sigma=sigma, start=float(y4[start]))

# ---------------------------------------------------------------- E3  2D triangle, k=3
RUN_E3 = os.environ.get("RUN_E3", "0") == "1"
mu = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, math.sqrt(3)]])  # side 2, so h = 1 on every edge
h = 1.0
M = 2048
u = rng.standard_normal((M, 2))
u /= np.linalg.norm(u, axis=1, keepdims=True)
u *= np.sqrt(rng.random((M, 1)))  # uniform in the unit disc


def spl2d(x, tau, kap):
    w = h - kap * math.sqrt(tau)
    if w <= 0:  # not smoothed yet: exact score
        d = x[:, None, :] - mu[None]
        lw = -(d**2).sum(-1) / (2 * tau)
        lw -= lw.max(1, keepdims=True)
        p = np.exp(lw)
        p /= p.sum(1, keepdims=True)
        return -(p[..., None] * d).sum(1) / tau
    # D(x) = E_{v ~ Ball(w)} mu_{nearest(x + v)}  (ball average of the hard-assignment denoiser)
    D = np.zeros_like(x)
    for c in range(0, M, 256):
        pts = x[:, None, :] + w * u[None, c:c + 256]
        k = np.argmin(((pts[:, :, None, :] - mu[None, None]) ** 2).sum(-1), axis=-1)
        D += mu[k].sum(1)
    D /= M
    return (D - x) / tau


def seg_dist(p, a_, b_):
    ab = b_ - a_
    tt = np.clip(((p - a_) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a_ + tt[:, None] * ab), axis=1)


N3 = 3000
E3 = {}
for tau0 in ([0.05, 0.2] if RUN_E3 else []):
    k = rng.integers(3, size=N3)
    x0 = mu[k] + math.sqrt(tau0) * rng.standard_normal((N3, 2))
    xf = flow(x0, lambda x, tau: spl2d(x, tau, 1.2), tau0, sigma**2, steps=300)
    dmode = np.min(np.linalg.norm(xf[:, None] - mu[None], axis=-1), 1)
    dedge = np.min(np.stack([seg_dist(xf, mu[i], mu[j]) for i, j in [(0, 1), (1, 2), (0, 2)]]), 0)
    at_mode = dmode < 1.2 * sigma + 3 * sigma
    on_edge = (~at_mode) & (dedge < 3 * sigma)
    interior = (~at_mode) & (~on_edge)
    E3[tau0] = dict(at_mode=float(at_mode.mean()), on_edge=float(on_edge.mean()), interior=float(interior.mean()),
                    final=xf[:1500].round(4).tolist())
    print(f"E3  tau0={tau0}: at a mode {at_mode.mean():.3f}, on an edge {on_edge.mean():.3f}, "
          f"interior {interior.mean():.3f}")
if RUN_E3:
    results["E3"] = {str(k_): v for k_, v in E3.items()}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json" if RUN_E3 else "results_1d.json")
with open(out, "w") as f:
    json.dump(results, f)
print("wrote", out)
