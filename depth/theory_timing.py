"""Closed-form timing law for Chen's S-PL score on point masses at two scales (the proposal's setting:
fine half-gap a = 1, coarse separation A in {3, 5, 50}; EXPERIMENTS.md section 2.5 lists this as a to-do).

Data: four points  -A-a, -A+a, A-a, A+a  (two 'classes' of two 'images'), equal weights.
Sampler: exact score down to onset r0, then S-PL with ramp half-width delta(sigma) = kappa*sigma in every gap
(paper's construction per gap; needs kappa*r0 < a), down to sigma_end.

Closed form (paper Prop. 3 applied gap by gap; regions do not exchange mass):
  x at onset ~ exact marginal  sum_k 1/4 N(y_k, r0^2)
  inside gap g (midpoint m, half-width h), middle region |x - m| < h - kappa*r0 maps linearly:
      x - m  ->  (x - m) * c_g,   c_g = (h - kappa*sigma_end) / (h - kappa*r0)
  near a point (|x - y| <= kappa*r0) the sample collapses onto the point.
Hence, with Phi the normal CDF,
  P(final lands in the central half of gap g) = sum_k 1/4 [Phi((m + h/(2c_g) - y_k)/r0) - Phi((m - h/(2c_g) - y_k)/r0)]
and an interpolant that left point y at onset with x0 = y + r0*z (z > kappa) ends at depth
      depth = h * r0 (z - kappa) / (h - kappa*r0)    (= r0 (z - kappa) when r0 << h):
the onset sets an absolute interpolation LENGTH ~ r0, independent of the gap. Gaps shorter than ~2 r0 fill in,
longer gaps only get a fringe of width ~r0 next to each class. That is the 'when to switch' rule.
"""
import json
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KAPPA, SEND, a = 0.5, 1e-3, 1.0
rng = np.random.default_rng(0)


def setup(A):
    y = np.array([-A - a, -A + a, A - a, A + a])
    gaps = [(-A, a), (0.0, A - a), (A, a)]          # (midpoint, half-width); fine, coarse, fine
    return y, gaps


def spl_score(x, t, y, gaps):
    d = KAPPA * np.sqrt(t)
    s = -(x - y[np.abs(x[:, None] - y[None]).argmin(1)]) / t    # nearest-point score (outside / near points)
    for m, h in gaps:
        mid = np.abs(x - m) < h - d
        s = np.where(mid, (x - m) * d / ((h - d) * t), s)
    return s


def simulate(A, r0, n=200000, steps=3000):
    y, gaps = setup(A)
    x = y[rng.integers(0, 4, n)] + r0 * rng.standard_normal(n)      # exact marginal at onset
    sg = np.exp(np.linspace(np.log(r0), np.log(SEND), steps + 1))
    for s, s2 in zip(sg[:-1], sg[1:]):
        f1 = -s * spl_score(x, s * s, y, gaps); xe = x + (s2 - s) * f1
        x = x + (s2 - s) * 0.5 * (f1 - s2 * spl_score(xe, s2 * s2, y, gaps))
    return x


def central_half(x, m, h):
    return float((np.abs(x - m) < h / 2).mean())


def predict_central(A, r0):
    y, gaps = setup(A); out = []
    for m, h in gaps:
        c = (h - KAPPA * SEND) / (h - KAPPA * r0); half = h / (2 * c)
        out.append(float(sum(0.25 * (norm.cdf((m + half - yk) / r0) - norm.cdf((m - half - yk) / r0)) for yk in y)))
    return out


R0 = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.3, 1.6, 1.9]       # all satisfy kappa*r0 < a
res = {}
for A in [3, 5, 50]:
    y, gaps = setup(A)
    res[A] = []
    for r0 in R0:
        x = simulate(A, r0)
        sim = [central_half(x, m, h) for m, h in gaps]
        pred = predict_central(A, r0)
        inside = [float((np.abs(x - m) < h - 5 * SEND).mean()) for m, h in gaps]
        row = dict(r0=r0, fine_central_sim=sim[0] + sim[2], fine_central_pred=pred[0] + pred[2],
                   coarse_central_sim=sim[1], coarse_central_pred=pred[1],
                   any_interpolant_fine=inside[0] + inside[2], any_interpolant_coarse=inside[1])
        res[A].append(row)
        print(f"A={A:2d} r0={r0:.1f}: fine-gap centre {row['fine_central_sim']:.4f} (pred {row['fine_central_pred']:.4f})  "
              f"coarse-gap centre {row['coarse_central_sim']:.5f} (pred {row['coarse_central_pred']:.5f})  "
              f"any interpolant fine {row['any_interpolant_fine']:.3f} coarse {row['any_interpolant_coarse']:.3f}", flush=True)

# depth law check: distribution of depth into the fine gap from its left point, A = 50
A = 50; y, gaps = setup(A)
depth_check = {}
for r0 in [0.2, 0.5, 1.0]:
    x = simulate(A, r0)
    left, m, h = y[0], gaps[0][0], gaps[0][1]
    dep = x[(x > left + 5 * SEND) & (x < m)] - left           # interpolants that came from the left point
    c = (h - KAPPA * SEND) / (h - KAPPA * r0)
    # predicted: exact marginal at onset (both points of this class), keep the gap's middle region,
    # stretch linearly, keep the left half; depth = distance from the left point
    x0 = rng.choice([left, left + 2 * h], 2_000_000) + r0 * rng.standard_normal(2_000_000)
    u0 = x0 - m; u0 = u0[np.abs(u0) < h - KAPPA * r0]; fin = m + u0 * c
    pred_dep = fin[(fin > left + 5 * SEND) & (fin < m)] - left
    depth_check[r0] = dict(mean_sim=float(dep.mean()), mean_pred=float(pred_dep.mean()),
                           q90_sim=float(np.quantile(dep, .9)), q90_pred=float(np.quantile(pred_dep, .9)))
    print(f"depth law r0={r0}: mean depth {dep.mean():.4f} (pred {pred_dep.mean():.4f}), 90th pct {np.quantile(dep,.9):.4f} "
          f"(pred {np.quantile(pred_dep,.9):.4f})", flush=True)

json.dump(dict(kappa=KAPPA, a=a, sigma_end=SEND, results={str(k): v for k, v in res.items()},
               depth_check={str(k): v for k, v in depth_check.items()}), open("out/theory_timing.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
cols = {3: "#c44e52", 5: "#dd8452", 50: "#4a72b0"}
rr = np.linspace(0.05, 1.95, 200)
for A in [3, 5, 50]:
    p = np.array([predict_central(A, r) for r in rr])
    ax[0].plot(rr, p[:, 0] + p[:, 2], color=cols[A], lw=1, alpha=.7)
    ax[0].plot(rr, p[:, 1], color=cols[A], lw=1, ls="--", alpha=.7)
    ax[0].plot(R0, [r["fine_central_sim"] for r in res[A]], "o", color=cols[A], label=f"A={A}: within class (solid)")
    ax[0].plot(R0, [r["coarse_central_sim"] for r in res[A]], "s", mfc="none", color=cols[A], label=f"A={A}: across classes (dashed)")
ax[0].set_xlabel("onset r0 (fine half-gap a = 1)"); ax[0].set_ylabel("share of samples in the gap's central half")
ax[0].set_title("Timing law, closed form (lines) vs simulation (markers)\nkappa = 0.5, four point masses"); ax[0].legend(fontsize=7)
for r0 in [0.2, 0.5, 1.0]:
    x = simulate(50, r0, n=100000)
    ax[1].hist(x[(x > -51.2) & (x < -48.8)], bins=240, histtype="step", density=True, label=f"r0={r0}")
ax[1].set_yscale("log"); ax[1].set_xlabel("final sample (zoom on one class: points at -51 and -49)")
ax[1].set_title("Interpolants fill a class's gap only when r0 is comparable to the gap"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig("out/theory_timing.png", dpi=150)
print("DONE")
