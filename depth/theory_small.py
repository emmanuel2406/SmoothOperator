"""Small-model theory checks (a few data points, closed forms, numpy only).

T1  Theorem: the 'temperature-floor' switched sampler (exact score above w, posterior temperature frozen at w
    below) is the exact flow down to sigma = w followed by mean-shift on the Gaussian KDE with bandwidth w.
    Its outputs are the KDE's local maxima (modes). Proof sketch: below w, dx/dlog(sigma) = x - D_w(x); near a
    fixed point x* (D_w(x*) = x*), e = x - x* obeys de/dlog(sigma) = (I - J) e with J = Cov_post(x*)/w^2, so
    e ~ sigma^(I-J) -> 0 iff J < I, i.e. iff Hess log KDE_w = (Cov_post - w^2 I)/w^4 < 0: a local maximum.
    Check: 7 points in 2D, sampler output vs mean-shift from x(sigma=w), and number of distinct outputs = modes.

T2  Two points at +-1 (any dimension): KDE_w modes solve m = tanh(m/w^2). Bimodal iff w < 1, with modes at +-m(w),
    m < 1, so outputs are 'new' by 1 - m(w), but every sample in a basin lands on the same point (no variety).
    Check: sampler vs closed form for several w.

T3  Chen's S-PL smoothing (two points, delta_t = kappa*sqrt(t)) switched on at onset r0 keeps the exact flow's
    two spikes AND stretches the mass that sits in the middle region at onset into a continuum on (-1, 1)
    (Prop. 3: x -> x (1 - kappa*s_end)/(1 - kappa*r0)). Predicted interpolant fraction = P(|x_r0| < 1 - kappa*r0)
    under the exact marginal 1/2 N(-1, r0^2) + 1/2 N(1, r0^2). Check vs simulation, and contrast with T2:
    same budget of 'smoothing', but S-PL gives diverse interpolants while the temperature floor collapses.
"""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = {}


def D(x, Y, s):
    lw = -((x[:, None, :] - Y[None]) ** 2).sum(-1) / (2 * s * s)
    p = np.exp(lw - logsumexp(lw, 1, keepdims=True))
    return p @ Y


def flow(x, Y, sig, temp):
    """Heun PF-ODE dx/dsigma = (x - D(x, temp(sigma)))/sigma along the decreasing grid sig."""
    for s, s2 in zip(sig[:-1], sig[1:]):
        f1 = (x - D(x, Y, temp(s))) / s; xe = x + (s2 - s) * f1
        x = x + (s2 - s) * 0.5 * (f1 + (xe - D(xe, Y, temp(s2))) / s2)
    return x


def grid(a, b, n):
    return np.exp(np.linspace(np.log(a), np.log(b), n + 1))


# ---------------- T1: switched sampler == mean-shift to KDE modes ----------------
rng = np.random.default_rng(0)
Y = np.array([[0, 0], [0.6, 0.1], [0.2, 0.7], [3, 0], [3.5, 0.4], [3.2, -0.6], [1.6, 3.0]], float)
N = 4000; SMAX = 20.0
x0 = SMAX * rng.standard_normal((N, 2)) + Y.mean(0)
t1 = {}
for w in [0.3, 0.5, 0.8, 1.2, 2.0]:
    xw = flow(x0.copy(), Y, grid(SMAX, w, 400), lambda s: s)                  # exact flow down to sigma = w
    xs = flow(xw.copy(), Y, grid(w, 1e-5, 1500), lambda s: max(s, w))         # switched sampler continues
    xm = xw.copy()
    for _ in range(20000):                                                    # mean-shift on KDE_w
        xn = D(xm, Y, w)
        if np.abs(xn - xm).max() < 1e-12: break
        xm = xn
    modes = np.unique(np.round(xm, 4), axis=0)
    # check every mode is a local maximum: Cov_post < w^2 I
    def is_max(m):
        lw = -((m - Y) ** 2).sum(1) / (2 * w * w); p = np.exp(lw - logsumexp(lw))
        mu = p @ Y; C = (Y - mu).T @ np.diag(p) @ (Y - mu)
        return bool(np.linalg.eigvalsh(C).max() < w * w)
    dmode = np.sqrt(((xs[:, None] - modes[None]) ** 2).sum(-1)).min(1)
    t1[w] = dict(frac_at_mode=float((dmode < 0.01).mean()),
                 frac_same_mode_as_discrete_meanshift=float((np.sqrt(((xs - xm) ** 2).sum(1)) < 0.01).mean()),
                 n_distinct_outputs=int(len(np.unique(np.round(xs, 3), axis=0))), n_modes=int(len(modes)),
                 all_modes_are_maxima=all(is_max(m) for m in modes),
                 novelty_min_dist_to_data=float(np.sqrt(((modes[:, None] - Y[None]) ** 2).sum(-1)).min(1).mean()))
    print(f"T1 w={w}: outputs at a KDE mode {t1[w]['frac_at_mode']:.3f}, same mode as discrete mean-shift {t1[w]['frac_same_mode_as_discrete_meanshift']:.3f}, distinct outputs "
          f"{t1[w]['n_distinct_outputs']}, KDE modes {t1[w]['n_modes']}, all maxima {t1[w]['all_modes_are_maxima']}, "
          f"mean mode distance to nearest data point {t1[w]['novelty_min_dist_to_data']:.3f}")
out["T1"] = {str(k): v for k, v in t1.items()}

# ---------------- T2: two points, closed-form modes ----------------
Y2 = np.array([[-1.0], [1.0]])
x0 = SMAX * rng.standard_normal((N, 1))
t2 = {}
for w in [0.3, 0.5, 0.7, 0.9, 0.95, 1.1]:
    m_pred = brentq(lambda m: m - np.tanh(m / w ** 2), 1e-9, 1) if w < 1 else 0.0
    xw = flow(x0.copy(), Y2, grid(SMAX, w, 300), lambda s: s)
    xs = flow(xw, Y2, grid(w, 1e-6, 3000), lambda s: max(s, w))
    t2[w] = dict(m_pred=m_pred, m_sim=float(np.abs(xs).mean()), spread_sim=float(np.abs(xs).std()))
    print(f"T2 w={w}: predicted modes +-{m_pred:.4f}, simulated |x| {t2[w]['m_sim']:.4f} (std {t2[w]['spread_sim']:.1e})")
out["T2"] = {str(k): v for k, v in t2.items()}

# ---------------- T3: Chen S-PL vs temperature floor, two points ----------------
def spl_score(x, t, kappa):
    d = kappa * np.sqrt(t)
    return np.where(x <= d - 1, -(x + 1) / t, np.where(x >= 1 - d, -(x - 1) / t, d / (1 - d) * x / t))


N3 = 20000
start = rng.choice([-1, 1], N3) + SMAX * rng.standard_normal(N3)       # exact marginal at SMAX
t3 = {}
KAPPA, SEND = 1.0, 1e-3
for r0 in [0.1, 0.2, 0.3, 0.5]:
    x = flow(start[:, None].copy(), Y2, grid(SMAX, r0, 400), lambda s: s)[:, 0]
    pred_mid = 2 * (norm.cdf((1 - KAPPA * r0 - 1) / r0 + 2 / r0) - norm.cdf((-(1 - KAPPA * r0) - 1) / r0 + 2 / r0)) / 2
    # P(|x| < 1 - k r0) for x ~ 1/2 N(-1, r0^2) + 1/2 N(1, r0^2)
    c = 1 - KAPPA * r0
    pred_mid = 0.5 * ((norm.cdf((c - 1) / r0) - norm.cdf((-c - 1) / r0)) + (norm.cdf((c + 1) / r0) - norm.cdf((-c + 1) / r0)))
    sg = grid(r0, SEND, 4000)
    for s, s2 in zip(sg[:-1], sg[1:]):                                    # dx/dsigma = -sigma * score(x, sigma^2), Heun
        f1 = -s * spl_score(x, s * s, KAPPA); xe = x + (s2 - s) * f1
        x = x + (s2 - s) * 0.5 * (f1 + -s2 * spl_score(xe, s2 * s2, KAPPA))
    mid = np.abs(x) < 1 - 5 * SEND                                         # strictly between the two data points
    xf = flow(start[:20000, None].copy(), Y2, grid(SMAX, r0, 300), lambda s: s)
    xf = flow(xf, Y2, grid(r0, 1e-6, 2000), lambda s: max(s, r0))[:, 0]
    t3[r0] = dict(spl_interp_frac_sim=float(mid.mean()), spl_interp_frac_pred=float(pred_mid),
                  spl_distinct_values_mid=int(len(np.unique(np.round(x[mid], 3)))),
                  floor_distinct_values=int(len(np.unique(np.round(xf, 3)))),
                  floor_values=sorted(set(np.round(xf, 3).tolist())))
    print(f"T3 r0={r0}: S-PL interpolants {mid.mean():.4f} (pred {pred_mid:.4f}), {t3[r0]['spl_distinct_values_mid']} distinct "
          f"middle values; temperature floor w=r0 gives only {t3[r0]['floor_values']}")
    if r0 == 0.3: x_spl_show, x_floor_show = x, xf
out["T3"] = {str(k): v for k, v in t3.items()}
json.dump(out, open("out/theory_small.json", "w"), indent=1)

# ---------------- figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
# T1 panel: KDE_w contours and modes for w = 0.5 and 1.2
g = np.linspace(-1.5, 5, 300); G = np.stack(np.meshgrid(g, np.linspace(-1.8, 4.2, 300)), -1).reshape(-1, 2)
for w, col in [(0.5, "#4a72b0"), (1.2, "#c44e52")]:
    lk = logsumexp(-((G[:, None] - Y[None]) ** 2).sum(-1) / (2 * w * w), 1).reshape(300, 300)
    ax[0].contour(g, np.linspace(-1.8, 4.2, 300), lk, 8, colors=col, linewidths=.6, alpha=.6)
    xm = flow(flow(x0[:1].repeat(1, 0) * 0 + SMAX * rng.standard_normal((3000, 2)) + Y.mean(0), Y, grid(SMAX, w, 300), lambda s: s),
              Y, grid(w, 1e-5, 1000), lambda s: max(s, w))
    u, cnt = np.unique(np.round(xm, 3), axis=0, return_counts=True)
    ax[0].scatter(u[:, 0], u[:, 1], s=20 + cnt / 10, color=col, label=f"outputs, w={w} ({len(u)} distinct)", zorder=3, alpha=.8)
ax[0].scatter(Y[:, 0], Y[:, 1], marker="x", color="k", s=60, label="training points", zorder=4)
ax[0].set_title("T1: temperature-floor sampler outputs = KDE modes\n(marker size = share of samples)"); ax[0].legend(fontsize=7); ax[0].set_aspect("equal")
ws = np.linspace(0.2, 1.2, 200)
ax[1].plot(ws, [brentq(lambda m: m - np.tanh(m / w ** 2), 1e-9, 1) if w < 1 else 0 for w in ws], color="k", label="closed form: m = tanh(m/w^2)")
ax[1].plot(list(t2), [v["m_sim"] for v in t2.values()], "o", color="#c44e52", label="sampler")
ax[1].set_xlabel("floor width w (half-gap = 1)"); ax[1].set_ylabel("output location |x|")
ax[1].set_title("T2: two data points at +-1: outputs move inward,\nthen merge at w = 1 (every sample identical)"); ax[1].legend(fontsize=8)
ax[2].hist(x_spl_show, bins=200, range=(-1.05, 1.05), color="#55a868", alpha=.7, density=True, label="Chen S-PL, onset r0=0.3, kappa=1")
for v in sorted(set(np.round(x_floor_show, 3))):
    ax[2].axvline(v, color="#c44e52", lw=2, label="temperature floor w=0.3 (all mass here)" if v == sorted(set(np.round(x_floor_show, 3)))[0] else None)
ax[2].set_yscale("log"); ax[2].set_xlabel("final sample x"); ax[2].legend(fontsize=8)
ax[2].set_title("T3: S-PL makes a continuum of interpolants;\nthe temperature floor makes two new points")
fig.tight_layout(); fig.savefig("out/theory_small.png", dpi=150)
print("DONE")
