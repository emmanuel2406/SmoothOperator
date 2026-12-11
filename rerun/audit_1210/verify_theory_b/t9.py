"""Theorem 9, referee version.  Simplex model, S-PL on the two nearest images.
Scores: source 0; competitor j: S_j = sqrt2 xi (G0 + G_j) - 2, xi = r0/h.  Only the top two competitors matter.
(M1, M2) = two largest of K standard normals, drawn exactly through upper-tail probabilities
   p1 = 1 - exp(-E1/K),  p2 = 1 - exp(-E1/K - E2/(K-1)),  E1, E2 ~ Exp(1),  M_i = isf(p_i).
G0 is integrated analytically (derivation in the report):  with a = sqrt2 xi, c = 2(1-tau)(1-kappa xi), Delta = M1 - M2,
   a Delta <  c :  P(interpolant | M) = 1 - Phi((2-c)/a - M1)
   a Delta >= c :  P(interpolant | M) = Phi((2+c)/a - M1) - Phi((2-c)/a - M1)
"""
import sys, math, time
import numpy as np
from scipy.special import ndtr, ndtri

SQ2 = math.sqrt(2.0)

def top_two(K, n, rng):
    E1 = rng.exponential(size=n); E2 = rng.exponential(size=n)
    p1 = -np.expm1(-E1 / K)
    p2 = -np.expm1(-E1 / K - E2 / (K - 1))
    return -ndtri(p1), -ndtri(p2)        # isf(p) = -ndtri(p)

def I_cond(M1, M2, kappa, tau, xi):
    """per-draw conditional interpolation probability, G0 integrated out"""
    if kappa * xi >= 1:
        return np.zeros_like(M1)
    a = SQ2 * xi; c = 2 * (1 - tau) * (1 - kappa * xi)
    lo = ndtr((2 - c) / a - M1)
    hi = np.where(a * (M1 - M2) < c, 1.0, ndtr((2 + c) / a - M1))
    return hi - lo

def brute_I(K, kappa, tau, xi, n, rng):
    """plain Monte Carlo straight from the definition, all K competitors drawn (cross-check)"""
    G0 = rng.standard_normal(n); G = rng.standard_normal((n, K))
    S = np.concatenate([np.zeros((n, 1)), SQ2 * xi * (G0[:, None] + G) - 2], axis=1)
    S.sort(axis=1)
    t = -(S[:, -1] - S[:, -2]) / 2
    end = np.clip(t / (1 - kappa * xi), -1, 1) if kappa * xi < 1 else -np.ones(n)
    return float((np.abs(end) < 1 - tau).mean())

if __name__ == "__main__":
    mode = sys.argv[1]
    tau = 0.05
    if mode == "limit":
        rng = np.random.default_rng(2026)
        th = np.array([0.02, 0.04, 0.06, 0.1, 0.5, 1.0, 2.0, 4.0])
        for K in (1e2, 1e4, 1e8, 1e16, 1e32, 1e64, 1e128, 1e250):
            M1, M2 = top_two(K, 2_000_000, rng)
            for kappa in (0.5, 1.0):
                vals = []
                for t in th:
                    v = I_cond(M1, M2, kappa, tau, t / math.sqrt(math.log(K)))
                    vals.append((v.mean(), v.std() / math.sqrt(len(v))))
                print(f"K 1e{int(round(math.log10(K)))} kappa {kappa}: " + " ".join(f"{t:g}:{m:.4f}({e:.4f})" for t, (m, e) in zip(th, vals)), flush=True)
        # another tau, to test the threshold theta = tau
        for tau2, ths in ((0.2, (0.1, 0.15, 0.25, 0.3)), (0.5, (0.3, 0.4, 0.6, 0.7))):
            for K in (1e4, 1e16, 1e64, 1e250):
                M1, M2 = top_two(K, 1_000_000, rng)
                print(f"tau {tau2} kappa 0.5 K 1e{int(round(math.log10(K)))}: " +
                      " ".join(f"theta {t}: {I_cond(M1, M2, 0.5, tau2, t / math.sqrt(math.log(K))).mean():.4f}" for t in ths), flush=True)
    elif mode == "brute":
        rng = np.random.default_rng(77)
        for K, kappa, xi in [(2, 0.5, 0.593), (7, 0.5, 0.585), (31, 0.5, 0.5854), (127, 1.0, 0.467), (100, 0.5, 4 / math.sqrt(math.log(100))),
                             (100, 0.5, 0.06 / math.sqrt(math.log(100))), (1023, 0.5, 0.519)]:
            n = 400_000 if K <= 127 else 60_000
            b = brute_I(K, kappa, tau, xi, n, rng)
            M1, M2 = top_two(K, 2_000_000, rng)
            v = I_cond(M1, M2, kappa, tau, xi)
            print(f"K {K} kappa {kappa} xi {xi:.4f}: brute {b:.4f} +- {math.sqrt(b*(1-b)/n):.4f}; top-two formula {v.mean():.4f} +- {v.std()/math.sqrt(len(v)):.4f}", flush=True)
    elif mode == "peak":
        fw = {2: 1.5094, 3: 1.1494, 7: 0.8170, 15: 0.6719, 31: 0.5854, 63: 0.5261, 127: 0.4819, 255: 0.4474, 1023: 0.3960, 5999: 0.3505}
        Ks = [int(k) for k in sys.argv[2].split(",")]
        n = 500_000; nb = 10
        for K in Ks:
            rng = np.random.default_rng(555 + K)
            M1, M2 = top_two(K, n, rng)
            for kappa in (0.5, 1.0):
                x = np.exp(np.linspace(math.log(0.30), math.log(0.80), 201))
                cur = np.zeros((nb, len(x)))
                for i, xi in enumerate(x):
                    cur[:, i] = I_cond(M1, M2, kappa, tau, xi).reshape(nb, -1).mean(1)
                tot = cur.mean(0); i = int(tot.argmax())
                # batch peaks for an error bar on the location
                pk = x[cur.argmax(1)]
                # flatness: range of onsets with I within 0.002 of the maximum
                flat = x[tot >= tot.max() - 0.002]
                a = SQ2 * x[i]
                src_near = ndtr(2 / a - M1).mean()        # P(S1 < 0): source is the nearest image
                src_pair = ndtr(2 / a - M2).mean()        # P(S2 < 0): source is one of the two nearest
                at = [I_cond(M1, M2, kappa, tau, f * fw[K]).mean() for f in (1.0, 1.25)]
                print(f"K {K:5d} kappa {kappa}: fw {fw[K]:.4f} h; peak {x[i]:.3f} h (batch sd {pk.std(ddof=1):.3f}; I within 0.002 of max on "
                      f"[{flat.min():.3f}, {flat.max():.3f}] h) = {x[i]/fw[K]:.3f} fw [{flat.min()/fw[K]:.2f}, {flat.max()/fw[K]:.2f}]; "
                      f"I peak {tot[i]:.4f}; I at 1, 1.25 fw {at[0]:.4f} {at[1]:.4f}; source nearest {src_near:.3f}; source in pair {src_pair:.3f}", flush=True)
