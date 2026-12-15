"""Independent re-simulation of the four-point toy. numpy/scipy only."""
import json, math, time, numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
a, TAU = 1.0, 0.05
t0 = time.time()

def closed_I(r0, kp, tau=TAU):
    r0 = np.asarray(r0, float)
    v = ndtr(-kp - tau * (a / r0 - kp)) - ndtr(-(2 - tau) * a / r0 + kp * (1 - tau))
    return np.where(kp * r0 < a, v, 0.0)
def r_star(kp, tau=TAU):
    lam = math.log((2 - tau) / tau) / (1 - tau); return 2 * a / (kp + math.sqrt(kp * kp + 2 * lam))

# --- (0) formula table values
print("== T1 formula: r0* and I(r0*), and numerical argmax of the closed form")
for kp in (0.25, 0.5, 1.0, 2.0):
    rs = r_star(kp)
    num = minimize_scalar(lambda r: -float(closed_I(r, kp)), bounds=(0.05, min(3.0, 0.999 * a / kp)), method="bounded", options=dict(xatol=1e-10))
    print(f"  kappa {kp}: formula r0* {rs:.4f}  I(r0*) {float(closed_I(rs, kp)):.4f} | numeric argmax {num.x:.4f} I {-num.fun:.4f} | r0*/1.0841 = {rs/1.084114345553715:.4f}")

# --- (1) Monte Carlo with the pair map, exactly as specified in T1
def mc_pairmap(A, r0, kp, n, rng):
    y = np.array([-A - a, -A + a, A - a, A + a])
    x = y[rng.integers(0, 4, n)] + r0 * rng.standard_normal(n)
    c = np.sign(x) * A                       # pair the state belongs to (pair of the exact completion in 1D)
    z = np.abs(x) - A                        # position relative to that pair's centre, > 0 outward
    if kp * r0 < a:
        zo = np.where(np.abs(z) <= a, a * np.clip(z / (a - kp * r0), -1, 1), np.where(z > a, a, -a))   # outside the pair: copies the nearer point
    else:
        zo = np.where(z >= 0, a, -a)
    return float(np.mean(np.abs(zo) < a - TAU * a)), x, zo

# --- (2) my own ODE integration of the switched sampler below the onset.
# Denoiser form (not score form): D(x, s). Gap-aware S-PL: inside a pair's gap and kappa s < a -> m + a clip(u / (1 - kappa s / a)); else exact ESF.
def D_exact(x, s, y):
    lw = -(x[:, None] - y[None]) ** 2 / (2 * s * s); lw -= lw.max(1, keepdims=True); P = np.exp(lw); P /= P.sum(1, keepdims=True)
    return P @ y
def D_aware(x, s, y, A, kp):
    D = D_exact(x, s, y)
    for m in (-A, A):
        u = (x - m) / a; ing = (np.abs(u) < 1) & (kp * s < a)
        D = np.where(ing, m + a * np.clip(u / max(1 - kp * s / a, 1e-12), -1, 1), D)
    return D
def D_nn2(x, s, y, kp):                      # the team's rule (esf.spl_denoise) in 1D, re-implemented from its docstring
    d = np.abs(x[:, None] - y[None]); o = np.argsort(d, 1); y1, y2 = y[o[:, 0]], y[o[:, 1]]
    m, e = (y1 + y2) / 2, (y1 - y2) / 2; h = np.abs(e); u = (x - m) * e / h ** 2; delta = kp * s / h
    D = m + e * np.clip(u / np.maximum(1 - delta, 1e-6), -1, 1)
    return np.where(delta >= 1, D_exact(x, s, y), D)
def integrate(Dfn, x, r0, steps=3000, smin=1e-4):
    """dx/ds = (x - D)/s. Exponential-Euler in log s (exact for constant D on each step): x <- D + (s2/s1)(x - D)."""
    sg = np.geomspace(r0, smin, steps + 1)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        D = Dfn(x, s1); x = D + (s2 / s1) * (x - D)
    return x

P = json.load(open(OUT + "plan_toy.json"))
cells = {(c["ratio"], c["kappa"], c["kind"]): c for c in P["cells"]}
rng = np.random.default_rng(20261210)
print("\n== I at several onsets: closed form | my MC with the pair map (n=400k, se<=0.0008) | my ODE of gap-aware S-PL (n=20k) | my ODE of the nn2 rule (n=20k) | project's simulated (plan_toy.json meas, n=8000) and its 'pred'")
maxdiff = dict(mc=0, ode_aw=0, ode_nn=0, proj=0, projpred=0, map_aw=0, map_nn=0)
for A in (3.0, 10.0, 50.0):
    y = np.array([-A - a, -A + a, A - a, A + a])
    for kp in (0.25, 0.5, 1.0, 2.0):
        c = cells[(int(A), kp, "spl_aware")]; cn = cells[(int(A), kp, "spl_nn2")]; r0g = np.array(c["r0"])
        # choose onsets from the project's grid near these targets
        for target in (0.2, 0.4, 0.6, 0.9, 1.5, 3.0):
            j = int(np.argmin(np.abs(np.log(r0g / target)))); r0 = float(r0g[j])
            cf = float(closed_I(r0, kp))
            Imc, _, _ = mc_pairmap(A, r0, kp, 400000, rng)
            # ODE check on 20k fresh states, per-trajectory comparison with the pair map
            n = 20000; x0 = y[rng.integers(0, 4, n)] + r0 * rng.standard_normal(n)
            cpair = np.sign(x0) * A; z0 = np.abs(x0) - A
            if kp * r0 < a: zmap = np.where(np.abs(z0) <= a, a * np.clip(z0 / (a - kp * r0), -1, 1), np.where(z0 > a, a, -a))
            else: zmap = np.where(z0 >= 0, a, -a)
            xa = integrate(lambda x, s: D_aware(x, s, y, A, kp), x0.copy(), r0)
            xn = integrate(lambda x, s: D_nn2(x, s, y, kp), x0.copy(), r0)
            za = (xa - cpair) * np.sign(cpair); zn = (xn - cpair) * np.sign(cpair)
            Ia = float(np.mean(np.abs(za) < a - TAU * a)); In = float(np.mean(np.abs(zn) < a - TAU * a))
            dev_a = np.abs(za - zmap); dev_n = np.abs(zn - zmap)
            Ip = c["meas"]["I_pair_0.05"][j]; Ipn = cn["meas"]["I_pair_0.05"][j]; Ipred = c["pred"]["I_pair_0.05"][j]
            maxdiff["mc"] = max(maxdiff["mc"], abs(Imc - cf)); maxdiff["ode_aw"] = max(maxdiff["ode_aw"], abs(Ia - cf)); maxdiff["ode_nn"] = max(maxdiff["ode_nn"], abs(In - cf))
            maxdiff["proj"] = max(maxdiff["proj"], abs(Ip - cf)); maxdiff["projpred"] = max(maxdiff["projpred"], abs(Ipred - cf))
            maxdiff["map_aw"] = max(maxdiff["map_aw"], float(np.mean(dev_a > 0.02))); maxdiff["map_nn"] = max(maxdiff["map_nn"], float(np.mean(dev_n > 0.02)))
            print(f"A/a {int(A):2d} k {kp:4.2f} r0 {r0:6.3f}: closed {cf:.4f} | MC map {Imc:.4f} | ODE aware {Ia:.4f} (share of traj >0.02a from map: {np.mean(dev_a > 0.02):.4f}, max dev {dev_a.max():.3f}) | ODE nn2 {In:.4f} (share off map {np.mean(dev_n > 0.02):.4f}) | project meas aware {Ip:.4f} nn2 {Ipn:.4f} pred {Ipred:.4f}")
    print(f"   ... elapsed {time.time() - t0:.0f}s", flush=True)
print("\nmax |difference from closed form| over the cells above:", {k: round(v, 4) for k, v in maxdiff.items()})

# --- (3) full-grid comparison of the project's saved simulation with the closed form (all 5 ratios, 4 kappas, 41 onsets)
print("\n== plan_toy.json, spl_aware: max |meas I - closed form| and |pred I - closed form| over all onsets per cell; argmax onsets")
for (ratio, kp, kind), c in sorted(cells.items()):
    if kind != "spl_aware": continue
    r0g = np.array(c["r0"]); cf = closed_I(r0g, kp); Im = np.array(c["meas"]["I_pair_0.05"]); Ipd = np.array(c["pred"]["I_pair_0.05"], float)
    L = np.nan_to_num(np.array(c["meas"]["L_pair_0.05"], float), nan=1.0); j = int(np.argmax(np.where(L <= 0.1, Im, -1))); jc = int(np.argmax(cf))
    step = r0g[1] / r0g[0]
    top = np.sort(Im)[::-1]
    print(f"  A/a {ratio:2d} k {kp:4.2f}: max|meas-cf| {np.abs(Im - cf).max():.4f}  max|pred-cf| {np.nanmax(np.abs(Ipd - cf)):.4f} | sim best r0 {r0g[j]:.3f} I {Im[j]:.4f} (grid step x{step:.3f}; closed-form argmax on grid {r0g[jc]:.3f}; r0* {r_star(kp):.3f}) | top-2 gap in sim I {top[0]-top[1]:.4f} | max L {L.max():.4f}")
print("windows", P["windows"])
print(f"total {time.time() - t0:.0f}s")
