"""Cor 15.2 (i)-(v) and Cor 15.3 (i)-(ii) from the definitions. numpy/scipy only."""
import numpy as np, math, signal
signal.alarm(170)
from scipy.optimize import brentq
rng = np.random.default_rng(3)

def spec(kind, n=1024):
    if kind == "power": return 4.0 / np.arange(1, n + 1) ** 1.5
    if kind == "flat": return np.full(n, 0.01)
    if kind == "two": return np.concatenate([np.full(30, 5.0), np.full(n - 30, 1e-5)])
for kind in ("power", "flat", "two"):
    lam = spec(kind)
    for r0 in (0.01, 0.05, 0.3):
        b2 = lam / (lam + r0 ** 2); T = b2.sum(); al = (b2 ** 2).sum() / T; m = lambda r: (lam * r * r / (lam + r * r)).sum()
        # (i) slope
        eps = 1e-5; slope = (math.log(m(r0 * math.exp(eps))) - math.log(m(r0 * math.exp(-eps)))) / (2 * eps)
        # (ii) mean, variance and Laurent-Massart tails of Q/m
        n = 40000; Qm = (rng.standard_normal((n, lam.size)) ** 2 @ b2) / T
        x = 3.0; up = 1 + 2 * math.sqrt(al * x / T) + 2 * x / T; lo = 1 - 2 * math.sqrt(al * x / T)
        # (iii) crossing onset of single draws: root of Q(r; z) = c^2 g^2 where c^2 g^2 := m(r0)
        target = m(r0); zz = rng.standard_normal((300, lam.size)) ** 2
        roots = np.array([brentq(lambda lr: (zz[i] * lam * math.exp(2 * lr) / (lam + math.exp(2 * lr))).sum() - target, math.log(r0) - 3, math.log(r0) + 3) if
                          ((zz[i] * lam * math.exp(2 * (math.log(r0) + 3)) / (lam + math.exp(2 * (math.log(r0) + 3)))).sum() > target) else np.nan for i in range(300)])
        ok = np.isfinite(roots)
        # (v) overshoot kappa: exact root of kappa^2 m(r) = m(r0), against r0 kappa^(-1/alpha)
        sh = []
        for kap in (1.06, 1.2, 0.96):
            try: sh.append((kap, math.exp(brentq(lambda lr: kap ** 2 * m(math.exp(lr)) - target, math.log(r0) - 4, math.log(r0) + 4)) / r0, kap ** (-1 / al)))
            except ValueError: sh.append((kap, float("nan"), kap ** (-1 / al)))
        print(f"15.2 {kind:5s} r0={r0}: T={T:7.1f} alpha={al:.3f} | (i) dln m/dln r0 = {slope:.4f} vs 2 alpha = {2 * al:.4f} | (ii) mean {Qm.mean():.4f} var {Qm.var():.2e} vs 2a/T {2 * al / T:.2e};"
              f" P(Q>=upper) {np.mean(Qm >= up):.4f}, P(Q<=lower) {np.mean(Qm <= lo):.4f} (bound e^-3 = {math.exp(-3):.4f}) | (iii) sd ln r_cross {np.nanstd(roots):.4f} vs 1/sqrt(2aT) {1 / math.sqrt(2 * al * T):.4f} ({ok.sum()} roots)"
              f" | (v) exact shift vs kappa^(-1/alpha): " + ", ".join(f"k={k}: {a:.4f}/{b:.4f}" for k, a, b in sh))
# monotonicity of m and limits
lam = spec("power"); rs = np.geomspace(1e-6, 1e6, 400); ms = np.array([(lam * r * r / (lam + r * r)).sum() for r in rs])
print(f"15.2 (i): m strictly increasing on the grid: {bool((np.diff(ms) > 0).all())}; m(1e-6) = {ms[0]:.2e}, m(1e6) = {ms[-1]:.6f}, tr S = {lam.sum():.6f}")
# a root of m(r) = c^2 g^2 exists only if c^2 g^2 < tr S
print(f"15.2 (iii): with c^2 g^2 = 1.01 tr S there is no root: sup m = {ms[-1]:.4f} < {1.01 * lam.sum():.4f}")
# median of 4-draw sample standard deviations over the true one
s4 = rng.standard_normal((400000, 4)).std(axis=1, ddof=1); print(f"median of 4-draw sd / true sd = {np.median(s4):.3f}")

# ---- Cor 15.3
n = 200000; lg = 0.25 * rng.standard_normal(n); c = rng.standard_normal(n)
lDa = 0.2 * lg + 0.10 * c + 0.03 * rng.standard_normal(n); lDb = 0.1 * lg + 0.05 * c + 0.05 * rng.standard_normal(n)
ua, ub = lDa - lg, lDb - lg; sa, sb = ua.std(), ub.std(); V = np.var(lDa - lDb); r = np.corrcoef(ua, ub)[0, 1]
print(f"15.3 (i): corr {r:.6f} vs identity {1 - (V - (sa - sb) ** 2) / (2 * sa * sb):.6f} >= bound {1 - V / (2 * sa * sb):.6f}")
print(f"15.3 (ii): share of images where median splits differ {np.mean((ua < np.median(ua)) != (ub < np.median(ub))):.5f} vs arccos(r)/pi {math.acos(r) / math.pi:.5f}")
# sampling noise of the disagreement share with 200 images at r = 0.996 and r = 0.975
for r in (0.996, 0.985, 0.975, 0.955):
    sh = []
    for t in range(4000):
        a = rng.standard_normal(200); b = r * a + math.sqrt(1 - r * r) * rng.standard_normal(200)
        sh.append(np.mean((a < np.median(a)) != (b < np.median(b))))
    sh = np.array(sh); print(f"15.3: r={r}: Sheppard {math.acos(r) / math.pi:.4f}; with 200 images the share has mean {sh.mean():.4f}, sd {sh.std():.4f}, 95% range {np.quantile(sh, 0.025):.3f} to {np.quantile(sh, 0.975):.3f}")
