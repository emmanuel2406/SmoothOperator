"""Exp 0 + Exp 1: exact-score baseline on D = {-51, -49, 49, 51}.

Variance-exploding parametrisation: x_r = x_0 + r z, with r = sigma_t / alpha_t.
For the empirical distribution the exact score is s(x, r) = (D(x, r) - x) / r^2,
where D is the posterior mean over the four training points.

Exp 0: "analytic" curves = posterior probability that the exact reverse process
returns to the same photo / same pair, averaged over 2e4 noisings per point,
plus a reverse-SDE check at a few noise levels.
Exp 1: 4 photos x 40 noise levels (0.05..100) x 10,000 reverse-SDE runs = 1.6M
outputs, each classified as a copy of one of the four photos or "new".
"""
import json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PTS = np.array([-51.0, -49.0, 49.0, 51.0])
PAIR = np.array([0, 0, 1, 1])
rng = np.random.default_rng(0)


def posterior(x, r):
    """x: (n,), r scalar or (n,) -> (n, 4) posterior weights over training points."""
    r = np.broadcast_to(np.asarray(r, float), x.shape)[:, None]
    logw = -(x[:, None] - PTS[None, :]) ** 2 / (2 * r ** 2)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    return w / w.sum(1, keepdims=True)


def reverse_sde(x, r0, steps_per_decade=120, r_min=1e-3):
    """Euler-Maruyama on the VE reverse SDE with the exact empirical score."""
    n = max(int(np.ceil(np.log10(r0 / r_min) * steps_per_decade)), 2)
    rs = np.geomspace(r0, r_min, n + 1)
    for s_hi, s_lo in zip(rs[:-1], rs[1:]):
        dv = s_hi ** 2 - s_lo ** 2
        D = posterior(x, s_hi) @ PTS
        x = x + dv * (D - x) / s_hi ** 2 + np.sqrt(dv) * rng.standard_normal(x.shape)
    return posterior(x, r_min) @ PTS  # final Tweedie step


def classify(xf, tol=0.05):
    d = np.abs(xf[:, None] - PTS[None, :])
    j = d.argmin(1)
    copy = d.min(1) < tol
    return j, copy


# ---------------- Exp 0 ----------------
t0 = time.time()
r_grid = np.geomspace(0.05, 100, 60)
fine, coarse = [], []
for r in r_grid:
    f = c = 0.0
    for i in range(4):
        xr = PTS[i] + r * rng.standard_normal(20000)
        w = posterior(xr, r)
        f += w[:, i].mean() / 4
        c += w[:, PAIR == PAIR[i]].sum(1).mean() / 4
    fine.append(f); coarse.append(c)
fine, coarse = np.array(fine), np.array(coarse)

r_check = np.array([0.5, 2, 4, 8, 17, 40, 80])
f_chk, c_chk = [], []
for r in r_check:
    f = c = 0.0
    for i in range(4):
        xf = reverse_sde(PTS[i] + r * rng.standard_normal(4000), r)
        j, _ = classify(xf, tol=0.5)
        f += (j == i).mean() / 4
        c += (PAIR[j] == PAIR[i]).mean() / 4
    f_chk.append(f); c_chk.append(c)


def crossing(y, level):
    k = np.where(y < level)[0][0]
    # log-linear interpolation between grid points k-1, k
    lr = np.interp(level, [y[k], y[k - 1]], np.log([r_grid[k], r_grid[k - 1]]))
    return float(np.exp(lr))

r_lo, r_hi = crossing(fine, 0.75), crossing(coarse, 0.9)
plateau = fine[(r_grid > 4) & (r_grid < 20)]
exp0 = dict(r_fine_0p75=r_lo, r_coarse_0p9=r_hi,
            fine_plateau_4_20=[float(plateau.min()), float(plateau.max())],
            coarse_at_20=float(np.interp(np.log(20), np.log(r_grid), coarse)),
            coarse_at_100=float(coarse[-1]), fine_at_100=float(fine[-1]),
            sde_check={float(r): [round(a, 3), round(b, 3)] for r, a, b in zip(r_check, f_chk, c_chk)},
            analytic_at_check={float(r): [round(float(np.interp(np.log(r), np.log(r_grid), fine)), 3),
                                          round(float(np.interp(np.log(r), np.log(r_grid), coarse)), 3)] for r in r_check})
print("Exp0", json.dumps(exp0, indent=1), f"{time.time()-t0:.1f}s")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.axvspan(r_lo, r_hi, color="g", alpha=0.12, label="candidate switch window")
ax.plot(r_grid, fine, label="fine retention (same photo)")
ax.plot(r_grid, coarse, label="coarse retention (same pair)")
ax.plot(r_check, f_chk, "o", mfc="none", color="C0", label="SDE check")
ax.plot(r_check, c_chk, "s", mfc="none", color="C1")
ax.axhline(0.5, ls=":", c="grey")
ax.set_xscale("log"); ax.set_xlabel("noise resolution r = sigma_t / alpha_t"); ax.set_ylabel("fraction of outputs")
ax.set_title("Rerun Exp 0 - exact score, D = {-51, -49, 49, 51}"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("out/exp0_exact_score.png", dpi=150)

# ---------------- Exp 1 ----------------
t0 = time.time()
levels = np.geomspace(0.05, 100, 40)
N = 10000
own = np.zeros(40); other_dog = np.zeros(40); cat = np.zeros(40); new = np.zeros(40); same_grp = np.zeros(40)
total_copies = 0
for k, r in enumerate(levels):
    for i in range(4):
        xf = reverse_sde(PTS[i] + r * rng.standard_normal(N), r)
        j, copy = classify(xf)
        total_copies += copy.sum()
        own[k] += (copy & (j == i)).mean() / 4
        other_dog[k] += (copy & (j != i) & (PAIR[j] == PAIR[i])).mean() / 4
        cat[k] += (copy & (PAIR[j] != PAIR[i])).mean() / 4
        new[k] += (~copy).mean() / 4
        same_grp[k] += (PAIR[j] == PAIR[i]).mean() / 4
win = (levels >= r_lo) & (levels <= r_hi)
exp1 = dict(total_runs=int(4 * 40 * N), total_exact_copies=int(total_copies),
            frac_new_overall=float(new.mean()),
            in_window_own_photo=[float(own[win].min()), float(own[win].max())],
            in_window_same_group_min=float(same_grp[win].min()),
            plateau_4_20_own_photo=[float(own[(levels >= 4) & (levels <= 20)].min()), float(own[(levels >= 4) & (levels <= 20)].max())],
            plateau_4_20_same_group_min=float(same_grp[(levels >= 4) & (levels <= 20)].min()),
            per_level=dict(r=levels.tolist(), own=own.tolist(), other_dog=other_dog.tolist(), cat=cat.tolist(), new=new.tolist()),
            seconds=round(time.time() - t0, 1))
print("Exp1", json.dumps(exp1, indent=1))

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.stackplot(levels, own, other_dog, cat, new, labels=["copy: own photo", "copy: other dog", "copy: a cat", "new sample"],
             colors=["#1f4e9c", "#8fb3e8", "#f08a24", "#3aa655"])
ax.axvspan(r_lo, r_hi, fill=False, hatch="//", ec="k", lw=0)
ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_xlabel("noise added before clean-up (r)"); ax.set_ylabel("share of 40,000 runs")
ax.set_title("Rerun Exp 1 - no smoothing: every output is a copy"); ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig("out/exp1_no_smoothing.png", dpi=150)
json.dump(dict(exp0=exp0, exp1=exp1), open("out/exp01_results.json", "w"), indent=1)
