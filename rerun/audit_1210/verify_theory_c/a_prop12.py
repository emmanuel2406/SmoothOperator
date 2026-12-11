"""Prop 12: (i) bound, equality case; (ii) simplex formula; model medians vs the doc's table. numpy only."""
import numpy as np, math
from scipy.special import logsumexp
rng = np.random.default_rng(0)

def post(x, Y, r):
    L = -((x[None, :] - Y) ** 2).sum(1) / (2 * r * r); L -= L.max(); w = np.exp(L); return w / w.sum()
def denoise(x, Y, r):
    return post(x, Y, r) @ Y

# ---- (i) random clouds
worst_fd, minslack, maxdw, viol, n = 0, np.inf, 0, 0, 0
for trial in range(400):
    d = rng.integers(3, 9); N = rng.integers(5, 60); Y = rng.standard_normal((N, d)) * rng.uniform(0.5, 2)
    i0 = rng.integers(N); dist = np.linalg.norm(Y - Y[i0], axis=1); dist[i0] = np.inf; i1 = dist.argmin()
    m = (Y[i0] + Y[i1]) / 2; e = (Y[i1] - Y[i0]); h = np.linalg.norm(e) / 2; e = e / (2 * h)
    for r in h * np.array([0.1, 0.3, 0.7, 1.0, 1.5, 3.0]):
        z = rng.standard_normal(d); z -= (z @ e) * e; x = m + r * z
        w = post(x, Y, r); a = (Y - m) @ e
        g_var = ((w * a * a).sum() - (w * a).sum() ** 2) / r ** 2
        eta = 1e-5 * r; g_fd = ((denoise(x + eta * e, Y, r) - denoise(x - eta * e, Y, r)) / (2 * eta)) @ e
        bound = (h / r) ** 2 * (w[i0] + w[i1])
        worst_fd = max(worst_fd, abs(g_fd - g_var) / max(g_var, 1e-12)); maxdw = max(maxdw, abs(w[i0] - w[i1]))
        minslack = min(minslack, (g_var - bound) / max(g_var, 1e-300)); viol += g_var < bound * (1 - 1e-10); n += 1
print(f"(i) {n} probes: max |w0-w1| {maxdw:.1e}; finite-difference gain vs posterior variance/r^2 max rel err {worst_fd:.1e}; "
      f"violations of g >= u^2 (w0+w1): {viol}; min relative slack {minslack:.2e}")

# ---- (i) equality + (ii): simplex in explicit coordinates, K competitors (points 0..K)
def simplex_check(K, u, nz=2000):
    h = 1.0; r = h / u; Y = math.sqrt(2) * h * np.eye(K + 1); m = (Y[0] + Y[1]) / 2; e = (Y[1] - Y[0]) / (2 * h)
    worst = 0; gains = np.empty(nz)
    for t in range(nz):
        z = rng.standard_normal(K + 1); z -= (z @ e) * e; x = m + r * z
        w = post(x, Y, r); a = (Y - m) @ e
        g = ((w * a * a).sum() - (w * a).sum() ** 2) / r ** 2
        G0 = (z[0] + z[1]) / math.sqrt(2); Zk = z[2:]
        form = u * u * 2 / (2 + np.exp(-u * u + math.sqrt(2) * u * Zk - u * G0).sum())
        eq = u * u * (w[0] + w[1])
        worst = max(worst, abs(g - form) / form, abs(g - eq) / eq); gains[t] = g
        if t == 0:
            assert abs(np.linalg.norm(Y[0] - Y[2]) - 2 * h) < 1e-12 and abs(((m - Y[2]) ** 2).sum() - 3 * h * h) < 1e-12 and np.abs(a[2:]).max() < 1e-12
    return worst, np.median(gains)
for K, u in [(2, 1.0), (5, 0.8), (16, 1.5), (29, 2.0), (29, 1.0)]:
    w_, med = simplex_check(K, u)
    print(f"(ii) K={K} u={u}: max rel err explicit posterior variance vs formula and vs equality u^2(w0+w1): {w_:.1e}; median gain {med:.3f}")
# is G0 standard normal and independent of Z_k: G0 = (z0+z1)/sqrt2 with z projected orthogonal to e=(e1-e0)/sqrt2 -> unchanged, N(0,1). fine.

# ---- model medians: fine window of the simplex model (E w0 = 1/2), then the probe gain at the doc's levels
def mean_share(s, K, n=200_000, seed=1):
    g = np.random.default_rng(seed); tot = 0; done = 0
    while done < n:
        mm = min(n - done, 20000); G0 = g.standard_normal(mm)
        L = -s * s / 2 + s * (G0[:, None] + g.standard_normal((mm, K))) / math.sqrt(2)
        tot += np.exp(-np.logaddexp(0, logsumexp(L, axis=1))).sum(); done += mm
    return tot / n
def crossing(K):
    lo, hi = 0.01, 14.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if mean_share(mid, K) < 0.5: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def probe_med(u, K, n=40000, seed=11):
    g = np.random.default_rng(seed); G0 = g.standard_normal(n); Z = g.standard_normal((n, K - 1))
    return np.median(u * u * 2 / (2 + np.exp(-u * u + math.sqrt(2) * u * Z - u * G0[:, None]).sum(1)))
for K, levels, doc in [(29, [0.168, 0.329, 0.643, 0.900, 1.258, 1.760], [100, 26.2, 2.72, 0.46, 0.15, 0.07]),
                       (16, [0.1496, 0.2925, 0.572, 0.7998, 1.1185, 1.5642], [101, 26.5, 4.76, 0.97, 0.29, 0.12])]:
    st = crossing(K)   # D / r at the fine window; fine window / half-gap = 2 / st
    mine = [probe_med(st / (2 * x), K) for x in levels]
    print(f"model K={K}: fine window / half-gap = {2 / st:.3f}; my medians {[round(v, 3) for v in mine]} vs doc {doc}")
    # pair mass at 1.12 fw for K=16
    if K == 16:
        u = st / (2 * 1.1185); g = np.random.default_rng(5); G0 = g.standard_normal(40000); Z = g.standard_normal((40000, K - 1))
        print("   K=16 pair mass at 1.12 fine windows (median):", round(float(np.median(2 / (2 + np.exp(-u * u + math.sqrt(2) * u * Z - u * G0[:, None]).sum(1)))), 3))
# central difference bias at u = 10 with step 0.05 r: two images, gain = u tanh(0.05 u)/0.05 against u^2
for u in (10.0, 10.03): print(f"two-image central difference with step 0.05 r at u={u}: {u * math.tanh(0.05 * u) / 0.05:.2f} against u^2 = {u * u:.1f} ({100 * (1 - math.tanh(0.05 * u) / (0.05 * u)):.1f}% low)")
